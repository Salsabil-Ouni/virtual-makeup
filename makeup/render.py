"""Apply a look to one face, working only on the face region for speed."""
import numpy as np

from .effects import EFFECTS


def apply_look(frame, points, look):
    """Draw ``look`` on ``frame`` in place."""
    h, w = frame.shape[:2]
    low, high = points.min(axis=0), points.max(axis=0)
    margin = 0.2 * (high - low).max()
    x0, y0 = np.clip(low - margin, 0, (w, h)).astype(int)
    x1, y1 = np.clip(high + margin + 1, 0, (w, h)).astype(int)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return
    roi = frame[y0:y1, x0:x1]
    local = points - (x0, y0)
    for name, effect in EFFECTS.items():
        if name in look:
            colour, intensity = look[name]
            effect(roi, local, colour, intensity)
