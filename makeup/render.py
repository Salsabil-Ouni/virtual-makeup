"""Apply a look to one face, working only on the face region for speed."""
import cv2
import numpy as np

from .effects import EFFECTS, scene_light


def face_region(points, shape, margin=0.25):
    """Slices of the frame around a face, or None when it is off screen."""
    h, w = shape[:2]
    low, high = points.min(axis=0), points.max(axis=0)
    pad = margin * (high - low).max()
    x0, y0 = np.clip(low - pad, 0, (w, h)).astype(int)
    x1, y1 = np.clip(high + pad + 1, 0, (w, h)).astype(int)
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    return slice(y0, y1), slice(x0, x1)


def apply_look(frame, points, look, paintable=None, memory=None):
    """Draw ``look`` on ``frame`` in place.

    ``look`` maps an effect name to (colour, intensity) or
    (colour, intensity, style). ``paintable`` is a frame-sized map in [0, 1];
    where it is 0 (hair, hand, glasses) the original pixels are kept. Give the
    same ``memory`` dictionary on every frame of one face to keep effects steady.
    """
    box = face_region(points, frame.shape)
    if box is None:
        return
    original = frame[box]
    work = original.copy()
    local = points - (box[1].start, box[0].start)
    scene = scene_light(original, local) if "lipstick" in look else (1.0, 0.0)
    if memory is not None and "lipstick" in look:  # averaged over frames: no colour flicker
        scene = memory["scene"] = tuple(
            0.8 * old + 0.2 * new for old, new in zip(memory.get("scene", scene), scene))
    for name, effect in EFFECTS.items():
        if name in look:
            colour, intensity, *style = look[name]
            effect(work, local, colour, intensity, style=style[0] if style else None,
                   segmented=paintable is not None, memory=memory, scene=scene)
    if paintable is None:
        original[:] = work
    else:
        alpha = np.ascontiguousarray(paintable[box], np.float32)
        original[:] = cv2.blendLinear(np.ascontiguousarray(original), work, 1 - alpha, alpha)
