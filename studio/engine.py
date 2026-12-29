"""Video source, processing loop and session state, independent of the web layer."""
import csv
import io
import json
import platform
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from makeup.effects import EFFECTS, OPTIONS, STYLES
from makeup.insights import Insights
from makeup.looks import PRESETS
from makeup.pipeline import MakeupPipeline
from makeup.shades import analyse_skin, skin_colour
from makeup.smoothing import DEFAULT_FILTER, FILTERS
from makeup.transfer import SKIN_POINTS, adapt_to_skin, look_from_image

ROOT = Path(__file__).resolve().parent.parent
MAX_SIDE = 960  # longest side of the live preview; the video export keeps the full resolution
SAMPLE_SECONDS = 30  # a test clip stops by itself (the protocol asks for 10 to 15 s)
SCENARIOS = ["still face", "turn left and right", "tilt and nod", "move closer and farther", "talk and smile",
             "hand over face", "low light", "glasses", "two faces", "free movement"]


def to_hex(bgr):
    return "#{:02X}{:02X}{:02X}".format(bgr[2], bgr[1], bgr[0])


def from_hex(code):
    code = code.lstrip("#")
    if len(code) != 6:
        raise ValueError(f"Bad colour: {code}")
    return int(code[4:6], 16), int(code[2:4], 16), int(code[0:2], 16)


class Studio:
    """Thread-safe facade used by the web server.

    A worker thread reads the source and runs the pipeline; every other method
    takes the same lock, so settings never change in the middle of a frame.
    """

    def __init__(self, export_dir=ROOT / "results" / "exports", data_dir=ROOT / "data" / "raw",
                 occlusion=True, preset="Natural"):
        self.export_dir, self.data_dir = Path(export_dir), Path(data_dir)
        self.pipeline = MakeupPipeline(look=preset, occlusion=occlusion)
        self.insights = Insights()
        self.lock = threading.RLock()
        self.new_frame = threading.Condition()
        self.settings = {"filter": DEFAULT_FILTER, "occlusion": occlusion, "mirror": True,
                         "landmarks": False, "gestures": False}
        self.capture = None
        self.source = None  # "camera", "video" or None
        self.video_path = None
        self.paused = self.ended = False
        self.frame_id = 0
        self.original = self.output = None
        self.faces = []
        self.controls = {}
        self.preset = preset
        self.look_version = 0
        self._load_preset(preset)
        self.state = {}
        self.fps = 0.0
        self.message = ""
        self.writer = None  # recording of the made-up video
        self.sample = None  # raw recording for evaluation
        self.export = {"running": False, "progress": 0.0, "file": None, "error": None}
        self.countdown_until = None
        self._jpeg = (0, None)
        self._clock = time.monotonic()
        self._last_tick = None
        self._running = True
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    # ---------------------------------------------------------------- look
    def _load_preset(self, name):
        """Fill the controls from a preset; other effects keep usable defaults."""
        base = PRESETS["Evening"]
        for effect in EFFECTS:
            entry = PRESETS[name].get(effect, base[effect])
            self.controls[effect] = {"on": effect in PRESETS[name], "color": to_hex(entry[0]),
                                     "intensity": entry[1], "style": STYLES.get(effect, [None])[0]}
            if effect in OPTIONS:
                self.controls[effect]["options"] = dict(OPTIONS[effect])
        self._apply_controls()

    def _apply_controls(self):
        self.pipeline.look = {}
        for name, c in self.controls.items():
            if not c["on"]:
                continue
            style = c["style"]
            if name in OPTIONS:
                style = dict(c["options"])
            self.pipeline.look[name] = (from_hex(c["color"]), c["intensity"], style)
        self.look_version += 1
        if self.paused or (self.capture is None and self.original is not None):
            self._publish(self.original, self.pipeline.render(self.original, self.faces))

    def set_preset(self, name):
        if name not in PRESETS:
            raise ValueError(f"Unknown look: {name}")
        with self.lock:
            self.preset = name
            self._load_preset(name)

    def set_effect(self, name, **changes):
        if name not in self.controls:
            raise ValueError(f"Unknown effect: {name}")
        with self.lock:
            control = dict(self.controls[name])
            if "on" in changes:
                control["on"] = bool(changes["on"])
            if "color" in changes:
                control["color"] = to_hex(from_hex(changes["color"]))
            if "intensity" in changes:
                control["intensity"] = float(np.clip(changes["intensity"], 0, 1))
            if "style" in changes:
                if changes["style"] not in STYLES.get(name, []):
                    raise ValueError(f"Unknown style for {name}: {changes['style']}")
                control["style"] = changes["style"]
            if "options" in changes:
                options = dict(control.get("options", {}))
                for key, value in dict(changes["options"]).items():
                    if key not in OPTIONS.get(name, {}):
                        raise ValueError(f"Unknown setting for {name}: {key}")
                    options[key] = float(np.clip(float(value), 0, 1))
                control["options"] = options
            self.controls[name] = control
            self.preset = None
            self._apply_controls()

    def clear_look(self):
        with self.lock:
            for control in self.controls.values():
                control["on"] = False
            self.preset = None
            self._apply_controls()

    def copy_look(self, image_bytes):
        """Apply the colours found on a reference photo. Returns colours and strengths."""
        image = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("This file is not a readable image.")
        found = look_from_image(image)
        if not found:
            raise ValueError("No face found in this photo.")
        found, reference_skin = found
        with self.lock:
            if self.faces and self.original is not None:  # fit the shades to whoever wears them
                wearer = skin_colour(self.original, self.faces[0].points, SKIN_POINTS)
                if wearer is not None:
                    found = adapt_to_skin(found, reference_skin, wearer)
            for name, control in self.controls.items():
                control["on"] = name in found
                if name in found:
                    control["color"], control["intensity"] = to_hex(found[name][0]), found[name][1]
            self.preset = None
            self._apply_controls()
        return {"colours": {name: to_hex(entry[0]) for name, entry in found.items() if name != "lashes"},
                "strengths": {name: round(float(entry[1]), 2) for name, entry in found.items()}}

    def shade_match(self):
        with self.lock:
            if not self.faces:
                raise ValueError("Look at the camera first: no face is being tracked.")
            return analyse_skin(self.original, self.faces[0].points)

    def set_settings(self, **changes):
        with self.lock:
            if "filter" in changes:
                if changes["filter"] not in FILTERS:
                    raise ValueError(f"Unknown filter: {changes['filter']}")
                self.settings["filter"] = changes["filter"]
                self.pipeline.tracker.set_filter(changes["filter"])
            if "occlusion" in changes:
                self.settings["occlusion"] = bool(changes["occlusion"])
                self.pipeline.set_occlusion(self.settings["occlusion"])
            for key in ("mirror", "landmarks", "gestures"):
                if key in changes:
                    self.settings[key] = bool(changes[key])
            self.pipeline.show_landmarks = self.settings["landmarks"]
            self._apply_controls()

    # ---------------------------------------------------------------- source
    def start_camera(self, index=0):
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        capture = cv2.VideoCapture(index, backend)
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        if not capture.isOpened():
            raise ValueError("Could not open the webcam. Is another application using it?")
        self._start(capture, "camera", None)

    def open_video(self, path):
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            raise ValueError("Could not read this video.")
        self._start(capture, "video", Path(path))

    def _start(self, capture, source, path):
        with self.lock:
            self.stop()
            self.capture, self.source, self.video_path = capture, source, path
            self.paused = self.ended = False
            self.video_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
            self.video_start = time.monotonic()
            self.video_index = 0
            self.pipeline.reset()
            self.insights.reset()
            self.message = ""
            self._last_tick = None

    def stop(self):
        with self.lock:
            self._stop_writers()
            if self.capture is not None:
                self.capture.release()
            self.capture = self.source = None
            self.original = self.output = None
            self.faces, self.state = [], {}
            self.countdown_until = None
            self.fps = 0.0

    def toggle_pause(self):
        with self.lock:
            if self.capture is None:
                return
            self.paused = not self.paused
            if not self.paused and self.source == "video":  # resume pacing from here
                self.video_start = time.monotonic() - self.video_index / self.video_fps
            self._last_tick = None

    # ---------------------------------------------------------------- loop
    def _loop(self):
        while self._running:
            wait = 0.002
            with self.lock:
                if self.capture is not None and not self.paused:
                    try:
                        wait = self._step()
                    except Exception as error:  # keep the server alive and tell the user
                        self.message = f"Processing stopped: {error}"
                        self.paused = True
                else:
                    wait = 0.02
            time.sleep(wait)  # also lets request threads take the lock

    def _step(self):
        began = time.monotonic()
        ok, frame = self.capture.read()
        if not ok:
            self.ended = True
            self.message = "End of video" if self.source == "video" else "The webcam stopped sending images"
            self._stop_writers()
            self.capture.release()
            self.capture = None
            return 0.02
        if self.sample is not None:
            return self._film(frame, began)
        frame = preview_size(frame)
        if self.source == "camera" and self.settings["mirror"]:
            frame = cv2.flip(frame, 1)

        if self.source == "video":
            seconds = self.video_start + self.video_index / self.video_fps - self._clock
            self.video_index += 1
        else:
            seconds = began - self._clock
        output, faces = self.pipeline.process(frame, seconds * 1000)
        self.faces = faces
        first = self.pipeline.paintable.get(faces[0].id) if faces else None
        self.state = self.insights.update(faces, frame, first, seconds)
        self._gestures()
        self._publish(frame, output)
        if self.writer is not None:
            self.writer.write(output)

        now = time.monotonic()
        if self._last_tick is not None:
            instant = 1 / max(now - self._last_tick, 1e-3)
            self.fps = instant if not self.fps else 0.9 * self.fps + 0.1 * instant
        self._last_tick = now
        if self.source == "video":  # never faster than the file
            return max(0.002, self.video_start + self.video_index / self.video_fps - now)
        return 0.002

    def _film(self, frame, began):
        """Keep the untouched camera image for a test clip.

        Tracking and makeup are suspended meanwhile, so the clip is filmed at the
        camera's own frame rate and not at the speed of the processing."""
        self.sample["images"].append(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])[1])
        shown = preview_size(frame)
        if self.settings["mirror"]:
            shown = cv2.flip(shown, 1)
        self.faces, self.state, self._last_tick = [], {}, None
        self._publish(shown, shown)
        if began - self.sample["start"] >= SAMPLE_SECONDS:
            self.toggle_sample()
        return 0.002

    def _gestures(self):
        now = time.monotonic()
        if self.countdown_until is not None and now >= self.countdown_until:
            self.countdown_until = None
            if self.output is not None:
                self.snapshot()
        if not self.settings["gestures"]:
            return
        for gesture in self.state.get("gestures", []):
            if gesture == "smile" and self.countdown_until is None:
                self.countdown_until = now + 3
            elif gesture == "wink":
                names = list(PRESETS)
                self.set_preset(names[(names.index(self.preset) + 1) % len(names)] if self.preset in names else names[0])
                self.message = f"Look: {self.preset}"

    def _publish(self, original, output):
        with self.new_frame:
            self.original, self.output = original, output
            self.frame_id += 1
            self.new_frame.notify_all()

    def jpeg(self, after=0, timeout=1.0):
        """(id, JPEG of [original | made-up]) newer than ``after``, or None."""
        with self.new_frame:
            if not self.new_frame.wait_for(lambda: self.frame_id > after and self.output is not None, timeout):
                return None
            frame_id, original, output = self.frame_id, self.original, self.output
        if self._jpeg[0] != frame_id:
            data = cv2.imencode(".jpg", np.hstack([original, output]), [cv2.IMWRITE_JPEG_QUALITY, 85])[1]
            self._jpeg = (frame_id, data.tobytes())
        return self._jpeg

    def status(self):
        now = time.monotonic()
        with self.lock:
            return {
                "source": self.source, "paused": self.paused, "ended": self.ended, "message": self.message,
                "fps": round(self.fps, 1), "timings": {k: round(v) for k, v in self.pipeline.timings.items()},
                "settings": dict(self.settings), "preset": self.preset, "look_version": self.look_version,
                "look": {k: dict(v) for k, v in self.controls.items()},
                "recording": self.writer is not None,
                "sampling": None if self.sample is None else {
                    "scenario": self.sample["meta"]["scenario"], "seconds": int(now - self.sample["start"])},
                "countdown": None if self.countdown_until is None else max(1, int(self.countdown_until - now) + 1),
                "export": dict(self.export), "insights": self.state,
            }

    # ---------------------------------------------------------------- files
    def _new_path(self, folder, prefix, suffix):
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        path, n = folder / f"{prefix}_{stamp}{suffix}", 1
        while path.exists():
            path, n = folder / f"{prefix}_{stamp}_{n}{suffix}", n + 1
        return path

    def snapshot(self):
        with self.lock:
            if self.output is None:
                raise ValueError("Nothing to capture yet.")
            path = self._new_path(self.export_dir, "snapshot", ".jpg")
            cv2.imencode(".jpg", self.output, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(path)
            self.message = f"Photo saved: {path.name}"
            return path.name

    def _writer(self, path, frame):
        h, w = frame.shape[:2]
        fps = self.video_fps if self.source == "video" else float(np.clip(self.fps or 15, 5, 30))
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            raise ValueError("Could not create the video file.")
        return writer, fps

    def toggle_record(self):
        with self.lock:
            if self.writer is not None:
                self.writer.release()
                self.writer = None
                self.message = "Recording saved"
            elif self.output is None or self.capture is None:
                raise ValueError("Start the webcam or a video first.")
            else:
                path = self._new_path(self.export_dir, "recording", ".mp4")
                self.writer, _ = self._writer(path, self.output)
                self.message = f"Recording {path.name}"
            return self.writer is not None

    def toggle_sample(self, scenario=None, split="test", consent=False):
        """Record the untouched camera image for evaluation, with its context."""
        with self.lock:
            if self.sample is not None:
                sample, self.sample = self.sample, None
                images, duration = sample["images"], time.monotonic() - sample["start"]
                if not images:
                    self.message = "Nothing was filmed"
                    return False
                # The real rate is only known now; the file must play at that speed.
                fps = float(np.clip(round(len(images) / max(duration, 1e-3), 1), 1, 60))  # mp4v limits
                h, w = cv2.imdecode(images[0], cv2.IMREAD_COLOR).shape[:2]
                writer = cv2.VideoWriter(str(sample["path"]), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                if not writer.isOpened():
                    raise ValueError("Could not create the video file.")
                for image in images:
                    writer.write(cv2.imdecode(image, cv2.IMREAD_COLOR))
                writer.release()
                sample["meta"].update(width=w, height=h, fps=round(fps, 1), frames=len(images),
                                      duration_s=round(duration, 1))
                sample["path"].with_suffix(".json").write_text(json.dumps(sample["meta"], indent=2), encoding="utf-8")
                self.message = f"Saved {sample['path'].name}"
                return False
            if self.source != "camera" or self.original is None:
                raise ValueError("Start the webcam first.")
            if scenario not in SCENARIOS or split not in ("dev", "test"):
                raise ValueError("Choose a scenario and a set.")
            if not consent:
                raise ValueError("Every filmed person must agree first.")
            path = self._new_path(self.data_dir / split, scenario.replace(" ", "_"), ".mp4")
            meta = {"scenario": scenario, "split": split, "consent": True, "date": time.strftime("%Y-%m-%d %H:%M"),
                    "computer": platform.platform(), "source": "webcam, filmed by the project team"}
            self.sample = {"path": path, "meta": meta, "images": [], "start": time.monotonic()}
            self.message = f"Recording {scenario} ({split})"
            return True

    def _stop_writers(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        if self.sample is not None:
            self.toggle_sample()

    def start_export(self):
        """Render the whole opened video in the background at full quality."""
        with self.lock:
            if self.video_path is None:
                raise ValueError("Open a video first.")
            if self.export["running"]:
                raise ValueError("An export is already running.")
            target = self._new_path(self.export_dir, "makeup", ".mp4")
            self.export = {"running": True, "progress": 0.0, "file": None, "error": None}
            job = (self.video_path, target, dict(self.pipeline.look), self.settings["filter"],
                   self.settings["occlusion"])
        threading.Thread(target=self._export, args=job, daemon=True).start()

    def _export(self, source, target, look, filter_name, occlusion):
        try:
            frames = export_video(source, target, look, filter_name, occlusion,
                                  progress=lambda p: self.export.update(progress=round(p, 3)))
            if not frames:
                raise ValueError("The video has no readable frame.")
            self.export.update(running=False, progress=1.0, file=target.name)
        except Exception as error:
            self.export.update(running=False, error=str(error))

    def gallery(self):
        if not self.export_dir.exists():
            return []
        files = sorted(self.export_dir.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [p.name for p in files if p.suffix in (".jpg", ".mp4")][:30]

    def report(self):
        with self.lock:
            report = self.insights.report()
            report["settings"] = dict(self.settings)
            report["mean_fps"] = round(self.fps, 1)
            return report

    def report_csv(self):
        rows = self.report()["frames_detail"]
        fields = ["time", "face", "yaw", "pitch", "roll", "light", "size", "occlusion", "nose_x", "nose_y"]
        buffer = io.StringIO()
        writer = csv.DictWriter(buffer, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
        return buffer.getvalue()

    def close(self):
        self._running = False
        self._worker.join(timeout=5)
        self.stop()
        self.pipeline.close()


def preview_size(frame):
    """Shrink a large image so that the preview stays fluid, portrait or landscape."""
    scale = MAX_SIDE / max(frame.shape[:2])
    return frame if scale >= 1 else cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def export_video(source, target, look, filter_name=DEFAULT_FILTER, occlusion=True, progress=None):
    """Apply ``look`` to a video file. Returns the number of frames written."""
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"Cannot open {source}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    total = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    pipeline = MakeupPipeline(filter_name, occlusion=occlusion, background=False)
    pipeline.look = look
    writer, count = None, 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            output, _ = pipeline.process(frame, count * 1000 / fps)
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                if not writer.isOpened():
                    raise ValueError(f"Cannot write {target}")
            writer.write(output)
            count += 1
            if progress and total:
                progress(min(0.99, count / total))
    finally:
        capture.release()
        if writer:
            writer.release()
        pipeline.close()
    return count
