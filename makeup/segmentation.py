"""Occlusion handling: where on the face may makeup be painted?

MediaPipe's multiclass selfie segmenter separates face skin from hair, body
skin (hands), clothes and accessories (glasses). It takes about 250 ms per
image on a laptop CPU, far too slow for every frame. So it runs in a
background thread and its latest mask is moved onto the current frame with the
similarity transform estimated from the tracked landmarks.
"""
import threading
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_tasks
from mediapipe.tasks.python import vision

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "selfie_multiclass.tflite"
FACE_SKIN = 3  # classes: background, hair, body skin, face skin, clothes, others
INPUT_SIZE = 256
# Rigid points (eye corners, nose bridge, face sides) used to move the mask.
ANCHORS = [33, 133, 362, 263, 6, 168, 10, 127, 356, 1, 152]


class SkinSegmenter:
    """Face-skin probability for a square crop around a face."""

    def __init__(self, model_path=MODEL_PATH):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Model not found: {model_path}. Run scripts/download_models.py")
        self._segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=mp_tasks.BaseOptions(model_asset_buffer=Path(model_path).read_bytes()),
            output_confidence_masks=True, output_category_mask=False))

    def __call__(self, frame_bgr, points):
        """Return (mask in [0, 1], 2x3 matrix from mask to frame coordinates)."""
        low, high = points.min(axis=0), points.max(axis=0)
        side = (high - low).max() * 1.7
        origin = (low + high) / 2 - side / 2
        to_crop = np.float32([[INPUT_SIZE / side, 0, -origin[0] * INPUT_SIZE / side],
                              [0, INPUT_SIZE / side, -origin[1] * INPUT_SIZE / side]])
        crop = cv2.warpAffine(frame_bgr, to_crop, (INPUT_SIZE, INPUT_SIZE), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
        skin = self._segmenter.segment(image).confidence_masks[FACE_SKIN].numpy_view()
        skin = np.clip((np.squeeze(skin).astype(np.float32) - 0.5) / 0.4, 0, 1)
        return skin, cv2.invertAffineTransform(to_crop)

    def close(self):
        self._segmenter.close()


def move_mask(mask, to_frame, points_then, points_now, shape):
    """Warp a mask computed at ``points_then`` onto the face at ``points_now``."""
    motion, _ = cv2.estimateAffinePartial2D(points_then[ANCHORS].astype(np.float32),
                                            points_now[ANCHORS].astype(np.float32), method=cv2.LMEDS)
    if motion is None:
        motion = np.float64([[1, 0, 0], [0, 1, 0]])
    matrix = motion @ np.vstack([to_frame, [0, 0, 1]])
    return cv2.warpAffine(mask, matrix, (shape[1], shape[0]), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)


class OcclusionHandler:
    """Keep a paintable-skin map for each tracked face.

    ``background=True`` (live video): never blocks, the mask may be a few frames
    old. ``background=False`` (files and evaluation): segments every ``every``
    frames on the calling thread, so results are reproducible.
    """

    def __init__(self, segmenter=None, background=True, every=3):
        self.segmenter = segmenter or SkinSegmenter()
        self.background, self.every = background, every
        self._results = {}  # face id -> (mask, to_frame, points)
        self._age = {}
        self._job = None
        self._lock = threading.Condition()
        self._closed = False
        self._thread = None
        if background:
            self._thread = threading.Thread(target=self._work, daemon=True)
            self._thread.start()

    def _work(self):
        while True:
            with self._lock:
                while self._job is None and not self._closed:
                    self._lock.wait()
                if self._closed:
                    return
                face_id, frame, points = self._job
            mask, to_frame = self.segmenter(frame, points)
            with self._lock:
                if self._job is not None and self._job[0] == face_id:
                    self._results[face_id] = (mask, to_frame, points)
                    self._job = None

    def paintable(self, face_id, frame, points):
        """Map (frame height, width) in [0, 1], or None before the first mask."""
        if self.background:
            with self._lock:
                if self._job is None:
                    self._job = (face_id, frame.copy(), points.copy())
                    self._lock.notify()
                result = self._results.get(face_id)
        else:
            self._age[face_id] = self._age.get(face_id, self.every) + 1
            if self._age[face_id] >= self.every:
                self._age[face_id] = 0
                self._results[face_id] = (*self.segmenter(frame, points), points.copy())
            result = self._results.get(face_id)
        if result is None:
            return None
        return move_mask(*result, points, frame.shape)

    def forget(self, keep=()):
        """Drop masks of faces that are no longer tracked."""
        with self._lock:
            self._results = {k: v for k, v in self._results.items() if k in keep}
            self._age = {k: v for k, v in self._age.items() if k in keep}
            if self._job is not None and self._job[0] not in keep:
                self._job = None

    def close(self):
        with self._lock:
            self._closed = True
            self._lock.notify()
        if self._thread:
            self._thread.join(timeout=2)
        self.segmenter.close()
