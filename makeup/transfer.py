"""Copy the makeup colours of a reference photo ("copy a look").

The face in the reference is located, then lip, eyelid and cheek colours are
compared with that person's own bare skin. Only colours are read: the photo is
never stored. Eyeliner is not read: at the lash line it cannot be told apart
from lashes and hair, so the interface lets the user switch it on.
"""
import cv2
import numpy as np

from . import landmarks as lm
from .effects import _lid_band, _polygon_mask, face_width
from .looks import PRESETS
from .shades import skin_colour
from .tracker import FaceTracker

# Bare-skin samples: centre of forehead, chin, sides of the nose.
SKIN_POINTS = (151, 199, 36, 266)
# A bare eyelid is darker than this skin by very different amounts from face to
# face, but its colour (Lab a, b) stays near this offset. Makeup moves it away.
BARE_LID = np.array([-3.0, -2.0])
LID_MARGIN = 8.0  # measured on test faces: bare lids stay below, coloured shadow above
NEUTRAL_WHITE = (4.0, 3.0)  # Lab a, b of an eye white in untinted light (test faces)
LIP_STRENGTH = 0.85  # the lip colour read is the final look, so apply nearly all of it


def _median_lab(image, mask, trim=False):
    """Median colour under the mask; ``trim`` leaves out its darkest and brightest pixels."""
    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    pixels = lab[mask > 0.6]
    if not len(pixels):
        return None
    if trim:  # creases, lashes and reflections
        low, high = np.percentile(pixels[:, 0], [20, 85])
        pixels = pixels[(pixels[:, 0] >= low) & (pixels[:, 0] <= high)]
    return np.median(pixels, axis=0).astype(np.float64)


def _bgr(lab):
    pixel = cv2.cvtColor(np.float32([[lab]]), cv2.COLOR_LAB2BGR)[0, 0]
    return tuple(int(v) for v in np.clip(pixel * 255 + 0.5, 0, 255))


def neutralise_light(image, points):
    """The photo without its colour tint, judged from the whites of the eyes.

    Warm photos would otherwise turn every lip colour orange. Left unchanged when
    what is seen between the lids does not look like eye white.
    """
    eyes = np.zeros(image.shape[:2], np.float32)
    for side in ("left", "right"):
        eyes = np.maximum(eyes, _polygon_mask(image.shape, [points[lm.EYE[side]]], 0))
    lab = cv2.cvtColor(image.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    pixels = lab[eyes > 0.6]
    skin = skin_colour(image, points, SKIN_POINTS)
    if not len(pixels) or skin is None:
        return image
    low, high = np.percentile(pixels[:, 0], [65, 95])  # brighter than the iris, below the glints
    white = np.median(pixels[(pixels[:, 0] >= low) & (pixels[:, 0] <= high)], axis=0)
    if white[1] >= skin[1] or white[2] >= skin[2]:  # an eye white is less tinted than skin
        return image
    seen = np.float32(_bgr(white))
    wanted = np.float32(_bgr((white[0], *NEUTRAL_WHITE)))
    gain = np.clip(wanted / np.maximum(seen, 1.0), 0.7, 1.4)
    return np.clip(image * gain + 0.5, 0, 255).astype(np.uint8)


def look_from_face(image, points):
    """Look dictionary estimated from an image and its landmarks."""
    skin = skin_colour(image, points, SKIN_POINTS)
    if skin is None:
        return None
    look = {"lashes": PRESETS["Evening"]["lashes"]}
    width = face_width(points)

    lips = _polygon_mask(image.shape, [points[lm.LIPS_OUTER]], 0)
    lips *= 1 - _polygon_mask(image.shape, [points[lm.LIPS_INNER]], 0)
    colour = _median_lab(image, lips)
    if colour is not None:
        look["lipstick"] = (_bgr(colour), LIP_STRENGTH)

    eyes = np.zeros(image.shape[:2], np.float32)
    for side in ("left", "right"):
        lid, top = _lid_band(points, side, 0.55)
        above = lid + 0.3 * (top - lid)  # clear of the lashes and any liner
        band = _polygon_mask(image.shape, [np.vstack([above, top[::-1]])], 0)
        band *= 1 - _polygon_mask(image.shape, [points[lm.EYE[side]]], max(1, width * 0.012))
        eyes = np.maximum(eyes, band)
    colour = _median_lab(image, eyes, trim=True)
    if colour is not None:
        difference = float(np.linalg.norm(colour[1:] - skin[1:] - BARE_LID))
        if difference > LID_MARGIN:
            look["eyeshadow"] = (_bgr(colour), float(np.clip(0.45 + (difference - LID_MARGIN) / 40, 0.45, 0.8)))

    cheeks = skin_colour(image, points)
    if cheeks is not None and cheeks[1] - skin[1] > 3.5:  # redder than the rest of the skin
        look["blush"] = (_bgr(cheeks), float(np.clip((cheeks[1] - skin[1] - 2) / 8, 0.3, 0.9)))
    return look


def adapt_to_skin(look, reference_skin, wearer_skin):
    """Eyeshadow and blush as they differ from the skin, moved onto the wearer's skin.

    Without this a shade read on a dark or warmly lit face turns muddy on a light
    one. The lip colour is kept as read: it covers the lips' own colour.
    """
    adapted = dict(look)
    for name in ("eyeshadow", "blush"):
        if name in look:
            colour, strength = look[name]
            lab = cv2.cvtColor(np.float32([[colour]]) / 255.0, cv2.COLOR_BGR2LAB)[0, 0]
            moved = wearer_skin + (lab - reference_skin)
            # Lightness as a proportion: a shade darker than the skin stays visibly darker.
            moved[0] = np.clip(wearer_skin[0] * lab[0] / max(reference_skin[0], 1.0), 0, 100)
            adapted[name] = (_bgr(moved), strength)
    return adapted


def look_from_image(image):
    """Detect the face in ``image``: (its look, its skin colour), or None without a face."""
    scale = min(1.0, 1024.0 / max(image.shape[:2]))
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    tracker = FaceTracker("none", max_faces=1)
    faces = tracker.process(image, 0)
    tracker.close()
    if not faces:
        return None
    points = faces[0].points
    image = neutralise_light(image, points)
    look = look_from_face(image, points)
    return None if look is None else (look, skin_colour(image, points, SKIN_POINTS))
