"""Skin-tone measurement and shade recommendation (application logic)."""
import cv2
import numpy as np

from . import landmarks as lm
from .effects import face_width

# Individual Typology Angle classes (Chardon et al., 1991; Del Bino et al., 2006).
ITA_CLASSES = [(55, "very light"), (41, "light"), (28, "intermediate"), (10, "tan"),
               (-30, "brown"), (-90.1, "dark")]

RECOMMENDED = {
    "very light": "Soft pink", "light": "Soft pink", "intermediate": "Natural",
    "tan": "Bronze", "brown": "Bronze", "dark": "Evening",
}


def classify(ita):
    return next(name for limit, name in ITA_CLASSES if ita > limit)


def analyse_skin(frame_bgr, points):
    """Estimate the ITA from both cheeks. Depends on lighting and white balance."""
    radius = max(2, int(face_width(points) * 0.05))
    mask = np.zeros(frame_bgr.shape[:2], np.uint8)
    for index in lm.CHEEK.values():
        cv2.circle(mask, tuple(np.round(points[index]).astype(int)), radius, 255, -1)
    if not mask.any():
        return None
    lab = cv2.cvtColor(frame_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    L, _, b = np.median(lab[mask > 0], axis=0)
    ita = float(np.degrees(np.arctan2(L - 50.0, b)))
    name = classify(ita)
    return {"ita": ita, "tone": name, "look": RECOMMENDED[name]}
