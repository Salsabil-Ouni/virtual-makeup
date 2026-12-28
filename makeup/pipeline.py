"""Tracking, occlusion handling and rendering, shared by the app and scripts."""
import time

import cv2

from .landmarks import FACE_TOP
from .looks import PRESETS
from .render import apply_look
from .smoothing import DEFAULT_FILTER
from .tracker import FaceTracker

# The masks are small: OpenCV's thread pool costs more than it saves here and
# competes with the neural networks.
cv2.setNumThreads(1)


class MakeupPipeline:
    def __init__(self, filter_name=DEFAULT_FILTER, look="Natural", occlusion=True, background=True):
        """``background=False`` makes the output reproducible (files, tests)."""
        self.tracker = FaceTracker(filter_name)
        self.background = background
        self.occlusion = None
        self.look = dict(PRESETS[look])
        self.show_landmarks = False
        self.paintable = {}  # face id -> map used on the last frame
        self.memory = {}  # face id -> what the effects remember between frames
        self.timings = {"track": 0.0, "occlusion": 0.0, "render": 0.0}
        self.set_occlusion(occlusion)

    def set_occlusion(self, enabled):
        if enabled and self.occlusion is None:
            from .segmentation import OcclusionHandler
            self.occlusion = OcclusionHandler(background=self.background)
        elif not enabled and self.occlusion is not None:
            self.occlusion.close()
            self.occlusion = None
        self.paintable = {}

    def process(self, frame_bgr, timestamp_ms):
        """Return (made-up copy of the frame, visible faces)."""
        start = time.perf_counter()
        faces = self.tracker.process(frame_bgr, timestamp_ms)
        self.timings["track"] = (time.perf_counter() - start) * 1000

        tracked = [t.id for t in self.tracker.tracks]
        self.memory = {k: v for k, v in self.memory.items() if k in tracked}

        start = time.perf_counter()
        self.paintable = {}
        if self.occlusion is not None:
            self.occlusion.forget(keep=tracked)
            for face in faces:
                self.paintable[face.id] = self.occlusion.paintable(face.id, frame_bgr, face.points)
        self.timings["occlusion"] = (time.perf_counter() - start) * 1000
        return self.render(frame_bgr, faces), faces

    def render(self, frame_bgr, faces):
        """Draw the current look without tracking again (paused video)."""
        start = time.perf_counter()
        output = frame_bgr.copy()
        for face in faces:
            apply_look(output, face.points, self.look, self.paintable.get(face.id),
                       self.memory.setdefault(face.id, {}))
            if self.show_landmarks:
                for x, y in face.points.astype(int):
                    if 0 <= y < output.shape[0] - 1 and 0 <= x < output.shape[1] - 1:
                        output[y:y + 2, x:x + 2] = (0, 255, 0)
                x, y = face.points[FACE_TOP].astype(int)  # the identifier that follows this face
                cv2.putText(output, f"face {face.id}", (int(x) - 25, max(int(y) - 12, 14)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2, cv2.LINE_AA)
        self.timings["render"] = (time.perf_counter() - start) * 1000
        return output

    def reset(self):
        """Forget every face (new video source)."""
        self.tracker.reset()
        self.paintable, self.memory = {}, {}

    def close(self):
        self.set_occlusion(False)
        self.tracker.close()
