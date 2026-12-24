"""Tracking followed by rendering, shared by the interface, CLI and scripts."""
import time

import cv2

from .effects import side_visibility
from .looks import PRESETS
from .render import apply_look
from .tracker import FaceTracker


# The masks are small: OpenCV's thread pool costs more than it saves here and
# competes with the landmark model.
cv2.setNumThreads(1)


class MakeupPipeline:
    def __init__(self, filter_name="one_euro", look="Natural"):
        self.tracker = FaceTracker(filter_name)
        self.look = dict(PRESETS[look])
        self.show_landmarks = False
        self.render_ms = 0.0

    def process(self, frame_bgr, timestamp_ms):
        """Return (made-up copy of the frame, visible faces)."""
        start = time.perf_counter()
        faces = self.tracker.process(frame_bgr, timestamp_ms)
        output = frame_bgr.copy()
        for face in faces:
            apply_look(output, face.points, self.look)
            if self.show_landmarks:
                for x, y in face.points.astype(int):
                    if 0 <= y < output.shape[0] - 1 and 0 <= x < output.shape[1] - 1:
                        output[y:y + 2, x:x + 2] = (0, 255, 0)
        self.render_ms = (time.perf_counter() - start) * 1000
        return output, faces

    @staticmethod
    def status(faces):
        """User guidance derived from the tracking result."""
        if not faces:
            return "No face detected: face the camera in good light"
        if min(side_visibility(faces[0].points).values()) < 0.6:
            return "Head turned: makeup faded on the hidden side"
        return f"Tracking {len(faces)} face(s)"

    def close(self):
        self.tracker.close()
