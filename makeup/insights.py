"""Application logic fed by the tracking results.

Turns landmarks, head pose, expressions and the occlusion map into guidance
(alerts), events (gestures, blinks, face lost), indicators (stability,
detection rate) and a trajectory of the head.
"""
from collections import Counter, deque

import cv2
import numpy as np

from .effects import face_width

# Lower two thirds of the face, inside the oval: hair rarely covers it, so
# what is not skin there is an occlusion (hand, object).
INNER_FACE = [116, 111, 117, 118, 100, 47, 6, 277, 329, 347, 346, 340, 345, 366, 376, 411, 394, 378,
              152, 149, 169, 187, 147, 137]


class Gesture:
    """True once when a condition has held long enough, then a cooldown."""

    def __init__(self, hold, cooldown):
        self.hold, self.cooldown = hold, cooldown
        self.since = None
        self.ready_at = 0.0
        self.armed = True

    def __call__(self, active, t):
        if not active:
            self.since, self.armed = None, True
            return False
        self.since = t if self.since is None else self.since
        if self.armed and t >= self.ready_at and t - self.since >= self.hold:
            self.armed, self.ready_at = False, t + self.cooldown
            return True
        return False


class Insights:
    def __init__(self):
        self.reset()

    def reset(self):
        self.frames = self.tracked_frames = 0
        self.counts = Counter()
        self.events = deque(maxlen=50)
        self.rows = []  # one per frame, for the session report
        self.smile = Gesture(hold=0.8, cooldown=4.0)
        self.wink = Gesture(hold=0.25, cooldown=1.5)
        self._eyes_closed = False
        self._had_face = False
        self._history = deque(maxlen=3)  # (raw, smoothed) points
        self.shake = {"raw": 0.0, "smooth": 0.0}

    def _event(self, t, name):
        self.counts[name] += 1
        self.events.append({"time": round(t, 1), "name": name})

    def _stability(self, face):
        """Running frame-to-frame acceleration, before and after filtering."""
        self._history.append((face.raw, face.points.copy()))
        if len(self._history) < 3:
            return
        width = max(face_width(face.points), 1.0)
        for i, key in enumerate(("raw", "smooth")):
            a, b, c = (entry[i] for entry in self._history)
            value = float(np.linalg.norm(c - 2 * b + a, axis=1).mean() / width * 100)
            self.shake[key] = 0.95 * self.shake[key] + 0.05 * value if self.shake[key] else value

    def update(self, faces, frame, paintable, t):
        """Process one frame; returns the state shown by the interface.

        ``paintable`` is the occlusion map of the first face, or None.
        """
        self.frames += 1
        state = {"face": bool(faces), "alerts": [], "gestures": [], "pose": None, "occlusion": 0.0}
        if not faces:
            if self._had_face:
                self._event(t, "face lost")
            self._had_face = False
            self._history.clear()
            state["alerts"].append("No face detected: face the camera in good light")
            self.rows.append({"time": round(t, 3), "face": 0})
            return self._summary(state)

        face = faces[0]
        if not self._had_face and self.tracked_frames:
            self._event(t, "face found")
        self._had_face = True
        self.tracked_frames += 1
        h, w = frame.shape[:2]
        points = face.points
        yaw, pitch, roll = face.pose
        state["pose"] = {"yaw": round(yaw), "pitch": round(pitch), "roll": round(roll)}

        x0, y0 = np.clip(points.min(axis=0), 0, (w - 1, h - 1)).astype(int)
        x1, y1 = np.clip(points.max(axis=0), 1, (w, h)).astype(int)
        light = float(cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).mean()) if x1 > x0 and y1 > y0 else 0.0
        size = face_width(points) / w

        if paintable is not None:
            mask = np.zeros((h, w), np.uint8)
            cv2.fillPoly(mask, [np.round(points[INNER_FACE]).astype(np.int32)], 1)
            area = paintable[mask > 0]
            state["occlusion"] = round(float((area < 0.5).mean()), 3) if area.size else 0.0

        if abs(yaw) > 30:
            state["alerts"].append("Head turned: look towards the camera for an even result")
        if size < 0.14:
            state["alerts"].append("Come closer to the camera")
        elif size > 0.62:
            state["alerts"].append("Move back a little")
        if light < 60:
            state["alerts"].append("Too dark: add some light in front of you")
        elif light > 215:
            state["alerts"].append("Too bright: reduce the light on your face")
        if state["occlusion"] > 0.18:
            state["alerts"].append("Something covers your face: makeup is kept off it")

        scores = face.expressions
        left, right = scores.get("eyeBlinkLeft", 0.0), scores.get("eyeBlinkRight", 0.0)
        closed = min(left, right) > 0.5
        if self._eyes_closed and max(left, right) < 0.3:
            self._event(t, "blink")
            self._eyes_closed = False
        elif closed:
            self._eyes_closed = True
        smiling = (scores.get("mouthSmileLeft", 0) + scores.get("mouthSmileRight", 0)) / 2
        if self.smile(smiling > 0.6, t):
            self._event(t, "smile")
            state["gestures"].append("smile")
        if self.wink(max(left, right) > 0.5 and min(left, right) < 0.25, t):
            self._event(t, "wink")
            state["gestures"].append("wink")

        self._stability(face)
        nose = points[1] / (w, h)
        self.rows.append({"time": round(t, 3), "face": 1, "yaw": round(yaw, 1), "pitch": round(pitch, 1),
                          "roll": round(roll, 1), "light": round(light), "size": round(size, 3),
                          "occlusion": state["occlusion"], "nose_x": round(float(nose[0]), 3), "nose_y": round(float(nose[1]), 3)})
        return self._summary(state)

    def _summary(self, state):
        raw, smooth = self.shake["raw"], self.shake["smooth"]
        state.update(
            detection_rate=round(self.tracked_frames / self.frames, 3) if self.frames else 0.0,
            shake_reduction=round(max(0.0, 1 - smooth / raw), 2) if raw else 0.0,
            counts={k: self.counts[k] for k in ("blink", "smile", "wink", "face lost")},
            events=list(self.events)[-6:][::-1])
        return state

    def report(self):
        """Summary of the session, for the downloadable report."""
        tracked = [r for r in self.rows if r["face"]]
        mean = lambda key: round(float(np.mean([abs(r[key]) for r in tracked])), 2) if tracked else None
        return {"frames": self.frames, "frames_with_face": self.tracked_frames,
                "detection_rate": round(self.tracked_frames / self.frames, 4) if self.frames else 0,
                "duration_s": self.rows[-1]["time"] - self.rows[0]["time"] if self.rows else 0,
                "mean_abs_yaw": mean("yaw"), "mean_abs_pitch": mean("pitch"), "mean_occlusion": mean("occlusion"),
                "counts": dict(self.counts), "frames_detail": self.rows}
