"""Face landmark detection and temporal tracking."""
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

from .smoothing import DEFAULT_FILTER, FILTERS

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "face_landmarker.task"


def head_pose(matrix):
    """(yaw, pitch, roll) in degrees from MediaPipe's 4x4 face transform.

    Positive yaw: the face turns towards the right of the image. Positive
    pitch: the face looks down. Positive roll: clockwise tilt in the image.
    """
    rotation = matrix[:3, :3] / np.linalg.norm(matrix[:3, :3], axis=0)
    yaw = np.degrees(np.arcsin(np.clip(-rotation[2, 0], -1, 1)))
    pitch = np.degrees(np.arctan2(rotation[2, 1], rotation[2, 2]))
    roll = -np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))
    return float(yaw), float(pitch), float(roll)


class TrackedFace:
    def __init__(self, track_id, smoother):
        self.id = track_id
        self.smoother = smoother
        self.centre = None
        self.missed = 0
        self.points = None  # smoothed (478, 2) pixel coordinates
        self.raw = None
        self.expressions = {}  # blendshape name -> score in [0, 1]
        self.pose = (0.0, 0.0, 0.0)


class FaceTracker:
    """MediaPipe Face Landmarker (video mode) with per-face filtering.

    Faces keep a stable identifier across frames by nearest-centre matching.
    A track is dropped after ``max_missed`` frames without a detection, so an
    old filter state is never applied to a face that reappears elsewhere.
    """

    def __init__(self, filter_name=DEFAULT_FILTER, max_faces=2, max_missed=5, model_path=MODEL_PATH):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found: {model_path}. Run scripts/download_models.py")
        options = vision.FaceLandmarkerOptions(
            base_options=mp_tasks.BaseOptions(model_asset_buffer=Path(model_path).read_bytes()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=max_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True)
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self.filter_name = filter_name
        self.max_missed = max_missed
        self.tracks = []
        self._next_id = 0
        self._last_ms = -1

    def set_filter(self, name):
        if name not in FILTERS:
            raise ValueError(f"Unknown filter: {name}")
        self.filter_name = name
        self.tracks = []

    def reset(self):
        """Forget every track (new video source)."""
        self.tracks = []

    def process(self, frame_bgr, timestamp_ms):
        """Return the faces visible in this frame."""
        timestamp_ms = max(int(timestamp_ms), self._last_ms + 1)  # must strictly increase
        self._last_ms = timestamp_ms
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self._landmarker.detect_for_video(
            mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), timestamp_ms)
        h, w = frame_bgr.shape[:2]
        grey = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY) if self.filter_name == "flow" else None

        visible, free = [], list(self.tracks)
        for i, face in enumerate(result.face_landmarks):
            raw = np.array([(p.x * w, p.y * h) for p in face])
            centre = raw.mean(axis=0)
            width = np.ptp(raw[:, 0])
            near = [t for t in free if np.linalg.norm(t.centre - centre) < width]
            if near:
                track = min(near, key=lambda t: np.linalg.norm(t.centre - centre))
                free.remove(track)
            else:
                track = TrackedFace(self._next_id, FILTERS[self.filter_name]())
                self._next_id += 1
                self.tracks.append(track)
            track.centre, track.missed, track.raw = centre, 0, raw
            track.points = track.smoother(raw, timestamp_ms / 1000.0, grey)
            if result.face_blendshapes:
                track.expressions = {c.category_name: c.score for c in result.face_blendshapes[i]}
            if result.facial_transformation_matrixes:
                track.pose = head_pose(np.asarray(result.facial_transformation_matrixes[i]))
            visible.append(track)
        for track in free:
            track.missed += 1
        self.tracks = [t for t in self.tracks if t.missed <= self.max_missed]
        return visible

    def close(self):
        self._landmarker.close()
