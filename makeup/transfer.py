"""Copy the makeup colours of a reference photo ("copy a look").

The face in the reference is located, then lip, eyelid and cheek colours are
compared with that person's own bare skin. Only colours are read: the photo is
never stored.
"""
import cv2
import numpy as np

from . import landmarks as lm
from .effects import _lid_band, _polygon_mask, face_width
from .looks import PRESETS
from .shades import delta_e_2000, skin_colour
from .tracker import FaceTracker

# Bare-skin samples: centre of forehead, chin, sides of the nose.
SKIN_POINTS = (151, 199, 36, 266)


def _median_lab(image, mask):
    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    return np.median(lab[mask > 0.6], axis=0).astype(np.float64) if (mask > 0.6).any() else None


def _bgr(lab):
    pixel = cv2.cvtColor(np.float32([[lab]]), cv2.COLOR_LAB2BGR)[0, 0]
    return tuple(int(v) for v in np.clip(pixel * 255 + 0.5, 0, 255))


def look_from_face(image, points):
    """Look dictionary estimated from an image and its landmarks."""
    skin = skin_colour(image, points, SKIN_POINTS)
    if skin is None:
        return None
    look = {"lashes": PRESETS["Evening"]["lashes"]}

    lips = _polygon_mask(image.shape, [points[lm.LIPS_OUTER]], 0)
    lips *= 1 - _polygon_mask(image.shape, [points[lm.LIPS_INNER]], 0)
    colour = _median_lab(image, lips)
    if colour is not None:
        strength = float(np.clip((delta_e_2000(colour, skin) - 8) / 30 + 0.35, 0.3, 0.9))
        look["lipstick"] = (_bgr(colour), strength)

    eyes = np.zeros(image.shape[:2], np.float32)
    for side in ("left", "right"):
        lid, top = _lid_band(points, side, 0.45)
        eyes = np.maximum(eyes, _polygon_mask(image.shape, [np.vstack([lid, top[::-1]])], 0))
        eyes *= 1 - _polygon_mask(image.shape, [points[lm.EYE[side]]], max(1, face_width(points) * 0.01))
    colour = _median_lab(image, eyes)
    if colour is not None:
        difference = delta_e_2000(colour, skin)
        if difference > 10:
            look["eyeshadow"] = (_bgr(colour), float(np.clip((difference - 10) / 30 + 0.25, 0.25, 0.7)))

    cheeks = skin_colour(image, points)
    if cheeks is not None and cheeks[1] - skin[1] > 3:  # redder than the rest of the skin
        look["blush"] = (_bgr(cheeks), float(np.clip((cheeks[1] - skin[1] - 3) / 15 + 0.2, 0.2, 0.6)))
    return look


def look_from_image(image):
    """Detect the face in ``image`` and read its look. None without a face."""
    scale = min(1.0, 1024.0 / max(image.shape[:2]))
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    tracker = FaceTracker("none", max_faces=1)
    faces = tracker.process(image, 0)
    tracker.close()
    return look_from_face(image, faces[0].points) if faces else None
