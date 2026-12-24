"""A synthetic face built from MediaPipe's canonical 3D face model (no real person)."""
from pathlib import Path

import cv2
import numpy as np

from makeup import landmarks as lm

OBJ = Path(__file__).parent / "assets" / "canonical_face_model.obj"


def canonical_points(width=640, height=480, face_px=260):
    """(478, 2) frontal landmarks; the 10 iris points are placed at the nose."""
    xyz = np.array([line.split()[1:4] for line in OBJ.read_text().splitlines() if line.startswith("v ")], float)
    xy = xyz[:, :2] * (1, -1)
    xy = (xy - xy.mean(axis=0)) * face_px / np.ptp(xy[:, 0]) + (width / 2, height / 2)
    return np.vstack([xy, np.repeat(xy[lm.NOSE_TIP][None], 478 - len(xy), axis=0)])


def drawn_face(points, width=640, height=480):
    frame = np.full((height, width, 3), 90, np.uint8)

    def fill(index, colour):
        cv2.fillPoly(frame, [points[index].astype(np.int32)], colour, cv2.LINE_AA)

    fill(lm.FACE_OVAL, (140, 170, 210))
    for side in ("left", "right"):
        fill(lm.EYE[side], (235, 235, 235))
        fill(lm.BROW_UPPER[side] + lm.BROW_LOWER[side][::-1], (50, 60, 80))
    fill(lm.LIPS_OUTER, (110, 115, 180))
    fill(lm.LIPS_INNER, (40, 30, 60))
    noise = np.random.default_rng(0).normal(0, 4, frame.shape)
    return np.clip(frame + noise, 0, 255).astype(np.uint8)
