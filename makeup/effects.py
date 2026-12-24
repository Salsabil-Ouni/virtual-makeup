"""Makeup rendering. Every effect is positioned from the tracked landmarks.

Colours are BGR tuples, intensities are in [0, 1].
"""
import cv2
import numpy as np

from . import landmarks as lm


def _blend(frame, mask, colour, intensity, keep_texture=True):
    """Alpha-blend ``colour`` where ``mask`` (float, full frame) is non-zero.

    With ``keep_texture`` only the chroma and part of the lightness change, so
    skin and lip texture stay visible. Work is limited to the mask's box.
    """
    ys, xs = np.nonzero(mask > 0.004)
    if len(ys) == 0 or intensity <= 0:
        return
    box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    roi = frame[box]
    alpha = (mask[box] * intensity)[..., None]
    if keep_texture:
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        target = cv2.cvtColor(np.uint8([[colour]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
        shift = target - lab[mask[box] > 0.5].mean(axis=0) if (mask[box] > 0.5).any() else target - lab.mean((0, 1))
        shift[0] *= 0.5  # keep highlights and shadows
        out = lab + alpha * shift
        frame[box] = cv2.cvtColor(np.clip(out, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    else:
        out = roi * (1 - alpha) + np.array(colour, np.float32) * alpha
        frame[box] = np.clip(out, 0, 255).astype(np.uint8)


def _polygon_mask(shape, polygons, feather):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(p).astype(np.int32) for p in polygons], 255, cv2.LINE_AA)
    if feather > 0:
        k = int(feather) * 2 + 1
        mask = cv2.GaussianBlur(mask, (k, k), 0)
    return mask.astype(np.float32) / 255.0


def _region(frame, shape, pad):
    """View of ``frame`` around ``shape`` and the view's (x, y) origin."""
    h, w = frame.shape[:2]
    x0, y0 = np.clip(shape.min(axis=0) - pad, 0, (w, h)).astype(int)
    x1, y1 = np.clip(shape.max(axis=0) + pad + 1, 0, (w, h)).astype(int)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None, None
    return frame[y0:y1, x0:x1], np.array((x0, y0))


def face_width(points):
    return float(np.linalg.norm(points[lm.FACE_SIDE["right"]] - points[lm.FACE_SIDE["left"]]))


def side_visibility(points):
    """Weight in [0, 1] per side, fading effects on the side turned away."""
    nose = points[lm.NOSE_TIP]
    dist = {s: np.linalg.norm(points[i] - nose) for s, i in lm.FACE_SIDE.items()}
    widest = max(dist.values()) or 1.0
    return {s: float(np.clip((d / widest - 0.15) / 0.35, 0, 1)) for s, d in dist.items()}


def lipstick(frame, points, colour, intensity):
    feather = face_width(points) * 0.006
    roi, origin = _region(frame, points[lm.LIPS_OUTER], 3 * feather + 2)
    if roi is None:
        return
    mask = _polygon_mask(roi.shape, [points[lm.LIPS_OUTER] - origin], feather)
    mouth = _polygon_mask(roi.shape, [points[lm.LIPS_INNER] - origin], feather * 0.5)
    _blend(roi, mask * (1 - mouth), colour, intensity)  # never paints teeth


def _lid_band(points, side, reach):
    """Upper lid and the line ``reach`` of the way from it to the brow."""
    lid = points[lm.UPPER_LID[side]]
    brow = points[lm.BROW_LOWER[side]]
    brow_at_lid = np.array([brow[int(round(i * (len(brow) - 1) / (len(lid) - 1)))] for i in range(len(lid))])
    return lid, lid + reach * (brow_at_lid - lid)


def eyeshadow(frame, points, colour, intensity):
    weight = side_visibility(points)
    feather = face_width(points) * 0.025
    for side in ("left", "right"):
        lid, top = _lid_band(points, side, 0.55)
        shape = np.vstack([lid, top[::-1]])
        roi, origin = _region(frame, shape, 2 * feather + 2)
        if roi is None:
            continue
        mask = _polygon_mask(roi.shape, [shape - origin], feather)
        eye = _polygon_mask(roi.shape, [points[lm.EYE[side]] - origin], 1)
        _blend(roi, mask * (1 - eye), colour, intensity * weight[side])


# Fixed positions on the eyelid (along the lid, towards the brow), size and
# brightness. Reusing them every frame makes the glitter stick to the skin.
_rng = np.random.default_rng(7)
GLITTER = np.column_stack([_rng.uniform(0.08, 0.92, 55), _rng.beta(1.6, 2.6, 55),
                           _rng.uniform(0, 1, 55), _rng.uniform(0.3, 1, 55)])


def glitter(frame, points, colour, intensity):
    width = face_width(points)
    weight = side_visibility(points)
    for side in ("left", "right"):
        lid, top = _lid_band(points, side, 0.6)
        roi, origin = _region(frame, np.vstack([lid, top]), width * 0.02 + 3)
        if roi is None:
            continue
        along = np.linspace(0, 1, len(lid))
        mask = np.zeros(roi.shape[:2], np.float32)
        for u, v, size, bright in GLITTER:
            low = np.array([np.interp(u, along, lid[:, 0]), np.interp(u, along, lid[:, 1])])
            high = np.array([np.interp(u, along, top[:, 0]), np.interp(u, along, top[:, 1])])
            x, y = low + (0.12 + 0.88 * v) * (high - low) - origin
            cv2.circle(mask, (int(round(x * 4)), int(round(y * 4))), int(round(width * (0.002 + 0.003 * size) * 4)),
                       float(bright), -1, cv2.LINE_AA, shift=2)
        _blend(roi, mask, colour, intensity * weight[side], keep_texture=False)


def eyeliner(frame, points, colour, intensity):
    width = face_width(points)
    weight = side_visibility(points)
    for side in ("left", "right"):
        lid = points[lm.UPPER_LID[side]]
        wing = lid[0] + (lid[0] - lid[-1]) * 0.18 + (0, -width * 0.012)
        line = np.vstack([wing, lid])
        roi, origin = _region(frame, line, width * 0.02 + 3)
        if roi is None:
            continue
        mask = np.zeros(roi.shape[:2], np.uint8)
        cv2.polylines(mask, [np.round(line - origin).astype(np.int32)], False, 255,
                      max(1, int(width * 0.009)), cv2.LINE_AA)
        mask = cv2.GaussianBlur(mask, (3, 3), 0).astype(np.float32) / 255.0
        _blend(roi, mask, colour, intensity * weight[side], keep_texture=False)


def eyebrows(frame, points, colour, intensity):
    weight = side_visibility(points)
    feather = face_width(points) * 0.012
    for side in ("left", "right"):
        shape = np.vstack([points[lm.BROW_UPPER[side]], points[lm.BROW_LOWER[side]][::-1]])
        roi, origin = _region(frame, shape, 2 * feather + 2)
        if roi is None:
            continue
        mask = _polygon_mask(roi.shape, [shape - origin], feather)
        _blend(roi, mask, colour, intensity * 0.7 * weight[side])


def blush(frame, points, colour, intensity):
    width = face_width(points)
    weight = side_visibility(points)
    for side in ("left", "right"):
        centre = points[lm.CHEEK[side]]
        roi, origin = _region(frame, centre[None], width * 0.2)
        if roi is None:
            continue
        towards_ear = points[lm.FACE_SIDE[side]] - centre
        angle = np.degrees(np.arctan2(towards_ear[1], towards_ear[0]))
        mask = np.zeros(roi.shape[:2], np.uint8)
        cv2.ellipse(mask, tuple(int(v) for v in np.round(centre - origin)), (int(width * 0.11), int(width * 0.07)),
                    angle, 0, 360, 255, -1, cv2.LINE_AA)
        k = int(width * 0.08) * 2 + 1
        soft = cv2.GaussianBlur(mask, (k, k), 0).astype(np.float32) / 255.0
        oval = _polygon_mask(roi.shape, [points[lm.FACE_OVAL] - origin], 2)
        _blend(roi, soft * oval, colour, intensity * 0.6 * weight[side])


def forehead_oval(points, lift=0.17):
    """Face oval with its upper part raised towards the hairline.

    The mesh stops below the hairline, so points above the eyes are moved up,
    more the higher they are. The amount is a fraction of the face height.
    """
    oval = points[lm.FACE_OVAL].astype(np.float64)
    axis = points[lm.FACE_TOP] - points[lm.CHIN]
    height = np.linalg.norm(axis) or 1.0
    up = axis / height
    eyes = points[[33, 263]].mean(axis=0)
    top = np.dot(points[lm.FACE_TOP] - eyes, up) or 1.0
    above = np.clip((oval - eyes) @ up / top, 0, 1)
    return oval + np.outer(above ** 1.5 * lift * height, up)


def skin_likeness(image, points):
    """Soft map of pixels whose colour matches this face's skin.

    Keeps hair and background out of the raised forehead. Hair of a colour
    close to the skin (some blond or light brown) is not told apart.
    """
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    samples = np.zeros(image.shape[:2], np.uint8)
    radius = max(2, int(face_width(points) * 0.05))
    for index in (*lm.CHEEK.values(), lm.BETWEEN_BROWS):
        cv2.circle(samples, tuple(int(v) for v in np.round(points[index])), radius, 255, -1)
    if not samples.any():
        return np.ones(image.shape[:2], np.float32)
    reference = np.median(ycc[samples > 0], axis=0)
    chroma = np.linalg.norm(ycc[..., 1:] - reference[1:], axis=2)
    like = np.clip((20 - chroma) / 8, 0, 1) * np.clip((ycc[..., 0] / max(reference[0], 1) - 0.45) / 0.2, 0, 1)
    return cv2.GaussianBlur(like.astype(np.float32), (5, 5), 0)


def skin_mask(shape, points):
    """Face and forehead without eyes, lips and brows."""
    mask = _polygon_mask(shape, [forehead_oval(points)], face_width(points) * 0.03)
    holes = [points[lm.EYE["left"]], points[lm.EYE["right"]], points[lm.LIPS_OUTER]]
    holes += [np.vstack([points[lm.BROW_UPPER[s]], points[lm.BROW_LOWER[s]][::-1]]) for s in ("left", "right")]
    return mask * (1 - _polygon_mask(shape, holes, face_width(points) * 0.012))


def _top_indices(points):
    """Oval indices above the brows, ordered from image left to image right."""
    return [lm.FACE_OVAL.index(i) for i in lm.FOREHEAD_ARC]


def foundation(frame, points, colour, intensity):
    """Skin smoothing and tint.

    This is the largest area, so the change is computed on a reduced copy and
    added to the full-resolution image, which keeps the fine skin texture.
    """
    roi, origin = _region(frame, forehead_oval(points), face_width(points) * 0.08)
    if roi is None or intensity <= 0:
        return
    scale = min(1.0, 180.0 / roi.shape[1])
    small = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    local = (points - origin) * scale
    mask = skin_mask(small.shape, local)
    # Above the brows, only paint what looks like skin (bangs, hairline).
    brows = local[lm.BROW_UPPER["left"] + lm.BROW_UPPER["right"]]
    upper = _polygon_mask(small.shape, [np.vstack([forehead_oval(local)[_top_indices(local)], brows])], 3)
    mask *= 1 - upper * (1 - skin_likeness(small, local))
    smooth = cv2.bilateralFilter(small, 7, 35, 7)
    alpha = (mask * intensity)[..., None]
    changed = np.clip(small * (1 - alpha) + smooth * alpha, 0, 255).astype(np.uint8)
    _blend(changed, mask, colour, intensity * 0.3)
    difference = changed.astype(np.float32) - small.astype(np.float32)
    size = (roi.shape[1], roi.shape[0])
    roi[:] = np.clip(roi + cv2.resize(difference, size), 0, 255).astype(np.uint8)


def acne_remover(frame, points, colour, intensity):
    """Find small red or dark spots on the skin and fill them from around them.

    It cannot tell a pimple from a mole or a freckle. ``colour`` is unused.
    """
    width = face_width(points)
    roi, origin = _region(frame, points[lm.FACE_OVAL], width * 0.05)
    if roi is None or intensity <= 0:
        return
    scale = min(1.0, 220.0 / roi.shape[1])
    small = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    local = (points - origin) * scale
    face = width * scale
    skin = skin_mask(small.shape, local)
    skin *= 1 - _polygon_mask(small.shape, [local[lm.NOSTRILS]], face * 0.02)
    inside = cv2.erode((skin > 0.9).astype(np.uint8), np.ones((5, 5), np.uint8))

    around = cv2.medianBlur(small, max(3, int(face * 0.07) | 1))
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.int16)
    base = cv2.cvtColor(around, cv2.COLOR_BGR2LAB).astype(np.int16)
    redder = lab[..., 1] - base[..., 1]
    darker = base[..., 0] - lab[..., 0]
    spots = (((redder > 5) | (darker > 14)) & (inside > 0)).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(spots)
    limit = (face * 0.05) ** 2  # larger areas are features or shadows, not spots
    keep = [i for i in range(1, count)
            if stats[i, cv2.CC_STAT_AREA] <= limit and max(stats[i, 2], stats[i, 3]) <= face * 0.07]
    if not keep:
        return
    # Grow the mask so the faint rim of each spot is replaced too.
    mask = cv2.dilate(np.isin(labels, keep).astype(np.uint8) * 255,
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    healed = cv2.inpaint(small, mask, 3, cv2.INPAINT_TELEA)
    # Replace at full resolution: upsampling only a difference would leave rings.
    size = (roi.shape[1], roi.shape[0])
    soft = cv2.GaussianBlur(cv2.resize(mask, size), (5, 5), 0).astype(np.float32)[..., None] / 255.0
    soft *= min(1.0, intensity * 1.3)
    roi[:] = np.clip(roi * (1 - soft) + cv2.resize(healed, size) * soft, 0, 255).astype(np.uint8)


def _strokes(shape, lines, thickness, feather):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.polylines(mask, [np.round(line).astype(np.int32) for line in lines], False, 255,
                  max(1, int(thickness)), cv2.LINE_AA)
    k = int(feather) * 2 + 1
    return cv2.GaussianBlur(mask, (k, k), 0).astype(np.float32) / 255.0


def contour(frame, points, colour, intensity):
    width = face_width(points)
    weight = side_visibility(points)
    for side in ("left", "right"):
        for indices, thickness, strength in [(lm.CONTOUR_CHEEK, 0.055, 1.0), (lm.CONTOUR_NOSE, 0.022, 0.6),
                                             (lm.CONTOUR_TEMPLE, 0.06, 0.6)]:
            line = points[indices[side]]
            if indices is lm.CONTOUR_TEMPLE:  # keep it off the hairline
                line = line + 0.18 * (points[lm.FOREHEAD_CENTRE] - line)
            feather = width * thickness * 0.8
            roi, origin = _region(frame, line, width * thickness + 2 * feather)
            if roi is None:
                continue
            mask = _strokes(roi.shape, [line - origin], width * thickness, feather)
            mask *= _polygon_mask(roi.shape, [points[lm.FACE_OVAL] - origin], 2)  # never off the face
            _blend(roi, mask, colour, intensity * strength * weight[side])


def _glow(frame, line, thickness, colour, intensity):
    """Screen blend: only brightens, so the skin texture stays."""
    feather = thickness * 0.9
    roi, origin = _region(frame, line, thickness + 2 * feather + 2)
    if roi is None or intensity <= 0:
        return
    mask = _strokes(roi.shape, [line - origin], thickness, feather)[..., None]
    light = np.array(colour, np.float32) / 255.0
    roi[:] = np.clip(roi + (255.0 - roi) * light * mask * intensity * 0.55, 0, 255).astype(np.uint8)


def highlight(frame, points, colour, intensity):
    width = face_width(points)
    weight = side_visibility(points)
    for side in ("left", "right"):
        _glow(frame, points[lm.HIGHLIGHT_CHEEKBONE[side]], width * 0.035, colour, intensity * weight[side])
    _glow(frame, points[lm.HIGHLIGHT_NOSE], width * 0.022, colour, intensity * 0.8)
    _glow(frame, points[lm.CUPID_BOW], width * 0.012, colour, intensity)
    for index, size in [(lm.FOREHEAD_CENTRE, 0.09), (lm.CHIN_CENTRE, 0.05)]:
        dot = points[index]
        _glow(frame, np.array([dot, dot + (1, 0)]), width * size, colour, intensity * 0.6)


def lashes(frame, points, colour, intensity):
    """Mascara: curled lashes growing from the upper lid, longer outwards."""
    width = face_width(points)
    weight = side_visibility(points)
    if intensity <= 0:
        return
    factor = 4  # draw large, then shrink, for fine smooth strokes
    for side in ("left", "right"):
        lid = points[lm.UPPER_LID[side]]  # outer corner first
        brow = points[lm.BROW_LOWER[side]]
        up = brow.mean(axis=0) - lid.mean(axis=0)
        up /= np.linalg.norm(up) or 1.0
        outwards = lid[0] - lid[-1]
        outwards /= np.linalg.norm(outwards) or 1.0
        roi, origin = _region(frame, lid, width * 0.08)
        if roi is None:
            continue
        big = np.zeros((roi.shape[0] * factor, roi.shape[1] * factor), np.uint8)
        steps = np.linspace(0, len(lid) - 1, 18)
        for n, step in enumerate(steps[:-2]):
            root = np.array([np.interp(step, range(len(lid)), lid[:, 0]), np.interp(step, range(len(lid)), lid[:, 1])])
            outer = 1 - n / len(steps)  # 1 at the outer corner
            length = width * (0.022 + 0.028 * outer) * (0.6 + 0.6 * intensity) * (1 if n % 2 else 0.8)
            direction = up * 0.8 + outwards * (0.95 * outer - 0.15)
            direction /= np.linalg.norm(direction)
            middle = root + direction * length * 0.55
            tip = middle + (direction * 0.6 + up * 0.5) * length * 0.5
            curve = np.round((np.array([root, middle, tip]) - origin) * factor).astype(np.int32)
            thick = max(2, int(width * 0.0038 * factor))
            cv2.line(big, tuple(map(int, curve[0])), tuple(map(int, curve[1])), 255, thick, cv2.LINE_AA)
            cv2.line(big, tuple(map(int, curve[1])), tuple(map(int, curve[2])), 255, max(1, thick // 2), cv2.LINE_AA)
        mask = cv2.resize(big, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        _blend(roi, np.clip(mask * 1.15, 0, 1), colour, min(1.0, 0.4 + intensity) * weight[side], keep_texture=False)


# Drawing order matters: skin first, lines last.
EFFECTS = {"acne remover": acne_remover, "foundation": foundation, "contour": contour, "blush": blush,
           "highlight": highlight, "eyebrows": eyebrows, "eyeshadow": eyeshadow, "glitter": glitter,
           "eyeliner": eyeliner, "lashes": lashes, "lipstick": lipstick}
