"""Makeup rendering. Every effect is positioned from the tracked landmarks.

Every effect is called as ``effect(frame, points, colour, intensity, style=...,
segmented=..., memory=...)``. Colours are BGR tuples, intensities are in [0, 1].
``style`` is a name, or a dictionary of settings for the effects in ``OPTIONS``.
``memory`` is a dictionary kept for one tracked face from frame to frame.
"""
import cv2
import numpy as np

from . import landmarks as lm


STYLES = {
    "eyeshadow": ["soft", "smoky", "halo"],
    "eyeliner": ["wing", "classic", "bold"],
    "lashes": ["natural", "volume", "wispy"],
    "blush": ["lifted", "apples"],
}
# Continuous settings in [0, 1].
OPTIONS = {"lipstick": {"matte": 0.0, "gloss": 0.0, "shimmer": 0.0}}


SKIN_SPOTS = (151, 199, 36, 266)  # forehead, chin, sides of the nose
SCENE_CHROMA = 24.0  # Lab colourfulness of skin and lips from which nothing is toned down


def _soften(mask, feather):
    """Feather a uint8 mask over about ``feather`` pixels.

    Wide feathering uses stack blur, whose cost does not grow with the radius.
    """
    k = int(feather) * 2 + 1
    if k < 9:
        return cv2.GaussianBlur(mask, (k, k), 0)
    k = int(k * 0.75) | 1  # a stack blur of this width matches the Gaussian
    return cv2.stackBlur(mask, (k, k))


def _blend(frame, mask, colour, intensity, keep_texture=True, scene=(1.0, 0.0)):
    """Alpha-blend ``colour`` where ``mask`` (float, full frame) is non-zero.

    With ``keep_texture`` only the chroma and part of the lightness change, so
    skin and lip texture stay visible. Work is limited to the mask's box.
    """
    ys, xs = np.nonzero(mask > 0.004)
    if len(ys) == 0 or intensity <= 0:
        return
    box = (slice(ys.min(), ys.max() + 1), slice(xs.min(), xs.max() + 1))
    roi = np.ascontiguousarray(frame[box])
    mask = mask[box]
    alpha = (mask * intensity).astype(np.float32)
    # OpenCV arithmetic: several times faster here than the same NumPy expressions.
    if keep_texture:
        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        target = cv2.cvtColor(np.uint8([[colour]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
        inside = (mask > 0.5).view(np.uint8)
        current = cv2.mean(lab, inside if cv2.hasNonZero(inside) else None)[:3]
        vivid, cool = scene  # tone the shade to the picture, see scene_light
        target[1:] = 128 + (target[1:] - 128) * vivid
        target[2] += cool
        shift = target - np.float32(current)
        if shift[0] > 0:
            shift[0] *= vivid  # nothing in a dull picture brightens much
        shift[0] *= 0.5  # keep highlights and shadows
        change = cv2.merge([alpha * float(v) for v in shift])
        frame[box] = cv2.cvtColor(cv2.add(lab, change, dtype=cv2.CV_8U), cv2.COLOR_LAB2BGR)
    else:
        flat = np.full(roi.shape, colour, np.uint8)
        frame[box] = cv2.blendLinear(roi, flat, 1 - alpha, alpha)


def _polygon_mask(shape, polygons, feather):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.round(p).astype(np.int32) for p in polygons], 255, cv2.LINE_AA)
    if feather > 0:
        mask = _soften(mask, feather)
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


def _curve(line, closed=False, steps=6):
    """Smooth curve through the landmarks (Catmull-Rom), to avoid angular outlines."""
    line = np.asarray(line, np.float64)
    if closed:
        p = np.vstack([line[-1], line, line[:2]])
    else:
        p = np.vstack([2 * line[0] - line[1], line, 2 * line[-1] - line[-2]])
    t = np.linspace(0, 1, steps, endpoint=False)[:, None]
    parts = [0.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)
             for a, b, c, d in zip(p[:-3], p[1:-2], p[2:-1], p[3:])]
    return np.vstack(parts + [line[:1] if closed else line[-1:]])


def _lip_finish(roi, mask, options, points, origin, width):
    """Change how the lips reflect light, using their own brightness."""
    inside = mask > 0.5
    if inside.sum() < 20:
        return
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    median, high = np.percentile(lab[..., 0][inside], [50, 92])
    if options["matte"] > 0:  # compress highlights
        light = lab[..., 0].astype(np.float32)
        flat = light - mask * 0.65 * options["matte"] * np.maximum(light - median, 0)
        # Highlights are whitish: once darkened they need the lips' colour, or they look grey.
        shiny = np.clip((light - median) / max(high - median, 8), 0, 1) * mask * options["matte"]
        for channel in (1, 2):
            values = lab[..., channel].astype(np.float32)
            lab[..., channel] = (values + shiny * (np.median(values[inside]) - values)).astype(np.uint8)
        lab[..., 0] = np.clip(flat, 0, 255).astype(np.uint8)
        roi[:] = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    amount = None
    if options["gloss"] > 0:
        # Blurred first: boosting single bright pixels reads as glitter, not gloss.
        smooth = cv2.GaussianBlur(lab[..., 0].astype(np.float32), (0, 0), max(1.0, width * 0.012))
        shine = np.clip((smooth - median) / max(high - median, 8), 0, 1) * 0.28
        lower = (points[[87, 14, 317]] + points[[84, 17, 314]]) / 2 - origin
        streak = _strokes(roi.shape, [lower], width * 0.012, width * 0.022)
        streak /= max(float(streak.max()), 1e-3)
        amount = (shine + streak * 0.3) * mask * options["gloss"] * 1.2
    if options["shimmer"] > 0:  # fine pearly grain
        rng = np.random.default_rng(3)
        lips = points[lm.LIPS_OUTER] - origin
        low, size = lips.min(axis=0), np.ptp(lips, axis=0)
        sparkle = np.zeros(roi.shape[:2], np.float32)
        # Positions are relative to the lips, so the grain sticks to them.
        for u, v, bright in rng.uniform((0.05, 0.05, 0.3), (0.95, 0.95, 1.0), (140, 3)):
            x, y = low + (u, v) * size
            cv2.circle(sparkle, (int(round(x * 4)), int(round(y * 4))), max(1, int(width * 0.006)),
                       float(bright), -1, cv2.LINE_AA, shift=2)
        grain = cv2.GaussianBlur(sparkle, (3, 3), 0) * mask * 0.5 * options["shimmer"]
        amount = grain if amount is None else amount + grain
    if amount is not None:
        amount = np.clip(amount, 0, 1)[..., None]
        roi[:] = np.clip(roi + (255.0 - roi) * amount, 0, 255).astype(np.uint8)


def scene_light(frame, points):
    """How dull and how cool the picture is where this face is.

    A shade painted at full strength into a dim or greyish webcam image glows
    like a sticker. Returns (share of the shade's colourfulness to keep, shift of
    its yellow-blue value), measured on skin and lips; (1, 0) in good light.
    """
    r = max(2, int(face_width(points) * 0.04))
    spots = np.maximum(np.round(points[list(SKIN_SPOTS)]).astype(int), r)
    skin = np.concatenate([frame[y - r:y + r, x - r:x + r].reshape(-1, 3) for x, y in spots])
    roi, origin = _region(frame, points[lm.LIPS_OUTER], 2)
    if roi is None or not len(skin):
        return 1.0, 0.0
    ring = _polygon_mask(roi.shape, [points[lm.LIPS_OUTER] - origin], 0)
    ring *= 1 - _polygon_mask(roi.shape, [points[lm.LIPS_INNER] - origin], 0)
    lips = roi[ring > 0.6]
    if not len(lips):
        return 1.0, 0.0
    skin, lips = (np.median(cv2.cvtColor(np.float32(px.reshape(-1, 1, 3)) / 255, cv2.COLOR_BGR2LAB), axis=0)[0]
                  for px in (skin, lips))
    colourful = (np.hypot(*skin[1:]) + np.hypot(*lips[1:])) / 2
    vivid = float(np.clip(colourful / SCENE_CHROMA, 0.62, 1.0))
    cool = float(np.clip(skin[2] - skin[1], -10, 0)) * min(1.0, 2 * (1 - vivid))
    return vivid, cool


def lipstick(frame, points, colour, intensity, style=None, scene=(1.0, 0.0), **_):
    options = {**OPTIONS["lipstick"], **(style or {})}
    width = face_width(points)
    feather = width * 0.006
    roi, origin = _region(frame, points[lm.LIPS_OUTER], int(3 * feather) + 2)
    if roi is None or intensity <= 0:
        return
    mask = _polygon_mask(roi.shape, [points[lm.LIPS_OUTER] - origin], feather)
    mouth = _polygon_mask(roi.shape, [points[lm.LIPS_INNER] - origin], width * 0.003)
    mask *= 1 - mouth  # never paints teeth
    _blend(roi, mask, colour, intensity, scene=scene)
    _lip_finish(roi, mask, options, points, origin, width)


def _lid_band(points, side, reach):
    """Upper lid and the line ``reach`` of the way from it to the brow."""
    lid = points[lm.UPPER_LID[side]]
    brow = points[lm.BROW_LOWER[side]]
    brow_at_lid = np.array([brow[int(round(i * (len(brow) - 1) / (len(lid) - 1)))] for i in range(len(lid))])
    return lid, lid + reach * (brow_at_lid - lid)


def eyeshadow(frame, points, colour, intensity, style=None, **_):
    weight = side_visibility(points)
    width = face_width(points)
    feather = width * 0.025
    reach = 0.68 if style == "smoky" else 0.55
    for side in ("left", "right"):
        lid, top = _lid_band(points, side, reach)
        shape = np.vstack([lid, top[::-1]])
        roi, origin = _region(frame, shape, 2 * feather + 2)
        if roi is None:
            continue
        mask = _polygon_mask(roi.shape, [shape - origin], feather)
        eye = _polygon_mask(roi.shape, [points[lm.EYE[side]] - origin], 1)
        mask *= 1 - eye
        _blend(roi, mask, colour, intensity * weight[side])
        if style == "smoky":  # darker outer corner and lash line
            corner = _strokes(roi.shape, [np.vstack([lid[:5], top[1:4][::-1]]) - origin], width * 0.03, width * 0.03)
            dark = tuple(int(c * 0.45) for c in colour)
            _blend(roi, corner * (1 - eye), dark, intensity * weight[side])
        elif style == "halo":  # light centre of the lid
            centre = (lid[3:6] + 0.45 * (top[3:6] - lid[3:6])) - origin
            spot = _strokes(roi.shape, [centre], width * 0.035, width * 0.025)
            light = tuple(int(c + (255 - c) * 0.55) for c in colour)
            _blend(roi, spot * (1 - eye), light, intensity * weight[side])


# Fixed positions on the eyelid (along the lid, towards the brow), size and
# brightness. Reusing them every frame makes the glitter stick to the skin.
_rng = np.random.default_rng(7)
GLITTER = np.column_stack([_rng.uniform(0.08, 0.92, 70), _rng.beta(1.6, 2.6, 70),
                           _rng.uniform(0, 1, 70), _rng.uniform(0.4, 1.0, 70)])


def glitter(frame, points, colour, intensity, **_):
    """A soft veil of the colour with a fine grain on top."""
    width = face_width(points)
    weight = side_visibility(points)
    for side in ("left", "right"):
        lid, top = _lid_band(points, side, 0.6)
        roi, origin = _region(frame, np.vstack([lid, top]), width * 0.04 + 3)
        if roi is None:
            continue
        along = np.linspace(0, 1, len(lid))
        dots = np.zeros(roi.shape[:2], np.float32)
        for u, v, size, bright in GLITTER:
            low = np.array([np.interp(u, along, lid[:, 0]), np.interp(u, along, lid[:, 1])])
            high = np.array([np.interp(u, along, top[:, 0]), np.interp(u, along, top[:, 1])])
            x, y = low + (0.12 + 0.88 * v) * (high - low) - origin
            cv2.circle(dots, (int(round(x * 4)), int(round(y * 4))), max(2, int(width * (0.0014 + 0.0016 * size) * 4)),
                       float(bright), -1, cv2.LINE_AA, shift=2)
        veil = _polygon_mask(roi.shape, [np.vstack([lid, (lid + 0.7 * (top - lid))[::-1]]) - origin], width * 0.02)
        veil *= 1 - _polygon_mask(roi.shape, [points[lm.EYE[side]] - origin], 1)
        _blend(roi, veil, colour, intensity * 0.45 * weight[side])
        _blend(roi, cv2.GaussianBlur(dots, (3, 3), 0), colour, min(1.0, intensity * 1.1) * weight[side], keep_texture=False)


# Thickness at the outer corner and flick length (fractions of the face width),
# and the angle of the flick above the eye's axis, in degrees.
LINERS = {"wing": (0.011, 0.055, 24), "classic": (0.008, 0.0, 0), "bold": (0.019, 0.075, 28)}


def eyeliner_shape(points, side, style="wing"):
    """Outline of the line: thin at the inner corner, wider outwards, with a flick."""
    thickness, flick, angle = LINERS[style]
    width = face_width(points)
    lid = _curve(points[lm.UPPER_LID[side]][::-1])  # inner corner first
    outwards = lid[-1] - lid[0]
    outwards /= np.linalg.norm(outwards) or 1.0
    up = np.array([-outwards[1], outwards[0]])
    brow = points[lm.BROW_LOWER[side]].mean(axis=0)
    if np.dot(brow - lid.mean(axis=0), up) < 0:
        up = -up
    along = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(lid, axis=0), axis=1))])
    s = np.linspace(0, 1, 40)
    path = np.column_stack([np.interp(s * along[-1], along, lid[:, i]) for i in (0, 1)])
    profile = 0.15 + 0.85 * s ** 1.5
    if not flick:  # without a flick the line tapers off at the outer corner
        profile = profile * np.clip((1 - s) / 0.15, 0.35, 1)
    upper = path + np.outer(width * thickness * profile, up)
    lower = path - up * width * 0.003  # sits on the roots of the lashes
    if not flick:
        return np.vstack([lower, upper[::-1]])
    a = np.radians(angle)
    tip = path[-1] + (outwards * np.cos(a) + up * np.sin(a)) * width * flick
    # A straight edge runs from the tip back to the line, which makes the wing.
    return np.vstack([lower, tip, upper[s <= 0.9][::-1]])


def eyeliner(frame, points, colour, intensity, style=None, **_):
    width = face_width(points)
    weight = side_visibility(points)
    factor = 4  # draw large, then shrink, for a crisp smooth edge
    if intensity <= 0:
        return
    for side in ("left", "right"):
        shape = eyeliner_shape(points, side, style or "wing")
        roi, origin = _region(frame, shape, width * 0.01 + 3)
        if roi is None:
            continue
        big = np.zeros((roi.shape[0] * factor, roi.shape[1] * factor), np.uint8)
        cv2.fillPoly(big, [np.round((shape - origin) * factor).astype(np.int32)], 255, cv2.LINE_AA)
        mask = cv2.resize(big, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        _blend(roi, mask, colour, min(0.95, 0.3 + intensity) * weight[side], keep_texture=False)


def eyebrows(frame, points, colour, intensity, **_):
    weight = side_visibility(points)
    feather = face_width(points) * 0.012
    for side in ("left", "right"):
        shape = np.vstack([points[lm.BROW_UPPER[side]], points[lm.BROW_LOWER[side]][::-1]])
        roi, origin = _region(frame, shape, 2 * feather + 2)
        if roi is None:
            continue
        mask = _polygon_mask(roi.shape, [shape - origin], feather)
        _blend(roi, mask, colour, intensity * 0.7 * weight[side])


def blush(frame, points, colour, intensity, style=None, **_):
    width = face_width(points)
    weight = side_visibility(points)
    for side in ("left", "right"):
        centre = points[lm.CHEEK[side]]
        towards_ear = points[lm.FACE_SIDE[side]] - centre
        axes = (width * 0.11, width * 0.07)
        if style == "apples":  # round, on the fullest part of the cheek
            centre = centre - 0.12 * towards_ear
            axes = (width * 0.085, width * 0.08)
        roi, origin = _region(frame, centre[None], width * 0.2)
        if roi is None:
            continue
        angle = np.degrees(np.arctan2(towards_ear[1], towards_ear[0]))
        mask = np.zeros(roi.shape[:2], np.uint8)
        cv2.ellipse(mask, tuple(int(v) for v in np.round(centre - origin)), (int(axes[0]), int(axes[1])),
                    angle, 0, 360, 255, -1, cv2.LINE_AA)
        soft = _soften(mask, width * 0.08).astype(np.float32) / 255.0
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


def skin_mask(shape, points, lift=0.17):
    """Face and forehead without eyes, lips and brows."""
    mask = _polygon_mask(shape, [forehead_oval(points, lift)], face_width(points) * 0.03)
    holes = [points[lm.EYE["left"]], points[lm.EYE["right"]], points[lm.LIPS_OUTER]]
    holes += [np.vstack([points[lm.BROW_UPPER[s]], points[lm.BROW_LOWER[s]][::-1]]) for s in ("left", "right")]
    return mask * (1 - _polygon_mask(shape, holes, face_width(points) * 0.012))


def _top_indices(points):
    """Oval indices above the brows, ordered from image left to image right."""
    return [lm.FACE_OVAL.index(i) for i in lm.FOREHEAD_ARC]


def foundation(frame, points, colour, intensity, segmented=False, **_):
    """Skin smoothing and tint.

    This is the largest area, so the change is computed on a reduced copy and
    added to the full-resolution image, which keeps the fine skin texture.
    """
    # With segmentation the hairline is known, so the region can reach higher.
    lift = 0.3 if segmented else 0.17
    roi, origin = _region(frame, forehead_oval(points, lift), face_width(points) * 0.08)
    if roi is None or intensity <= 0:
        return
    scale = min(1.0, 180.0 / roi.shape[1])
    small = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    local = (points - origin) * scale
    mask = skin_mask(small.shape, local, lift)
    if not segmented:  # colour heuristic to keep bangs and hairline clean
        brows = local[lm.BROW_UPPER["left"] + lm.BROW_UPPER["right"]]
        upper = _polygon_mask(small.shape, [np.vstack([forehead_oval(local)[_top_indices(local)], brows])], 3)
        mask *= 1 - upper * (1 - skin_likeness(small, local))
    smooth = cv2.bilateralFilter(small, 7, 35, 7)
    alpha = (mask * intensity).astype(np.float32)
    changed = cv2.blendLinear(np.ascontiguousarray(small), smooth, 1 - alpha, alpha)
    _blend(changed, mask, colour, intensity * 0.3)
    difference = cv2.subtract(changed, small, dtype=cv2.CV_16S)
    size = (roi.shape[1], roi.shape[0])
    roi[:] = cv2.add(np.ascontiguousarray(roi), cv2.resize(difference, size), dtype=cv2.CV_8U)


# Eye corners, nose bridge, face sides and chin: they move little with expressions.
_RIGID = [33, 133, 362, 263, 6, 168, 10, 127, 356, 1, 152]


def acne_remover(frame, points, colour, intensity, memory=None, **_):
    """Find small red or dark spots on the skin and fill them from around them.

    Spots are searched in a copy of the face that is always aligned the same
    way, and remembered in ``memory`` over the frames, so a spot near the
    threshold does not flash on and off. It cannot tell a pimple from a mole or
    a freckle. ``colour`` is unused.
    """
    width = face_width(points)
    roi, origin = _region(frame, points[lm.FACE_OVAL], width * 0.05)
    if roi is None or intensity <= 0:
        return
    memory = {} if memory is None else memory
    scale = min(1.0, 170.0 / roi.shape[1])
    small = cv2.resize(roi, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    local = (points - origin) * scale
    if "template" not in memory:  # the first view of this face fixes the alignment
        oval = local[lm.FACE_OVAL]
        low, high = oval.min(axis=0), oval.max(axis=0)
        zoom = 160.0 / max(high[0] - low[0], 1.0)
        memory["template"] = (local - low) * zoom + 8
        memory["size"] = tuple(int(v) for v in (high - low) * zoom + 16)
    template, size = memory["template"], memory["size"]
    matrix, _ = cv2.estimateAffine2D(local[_RIGID].astype(np.float32), template[_RIGID].astype(np.float32),
                                     method=cv2.LMEDS)
    if matrix is None:
        return
    canonical = cv2.warpAffine(small, matrix, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    current = local @ matrix[:, :2].T + matrix[:, 2]
    face = face_width(current)
    skin = skin_mask(canonical.shape, current)
    skin *= 1 - _polygon_mask(canonical.shape, [current[lm.NOSTRILS]], face * 0.02)
    inside = cv2.erode((skin > 0.9).astype(np.uint8), np.ones((5, 5), np.uint8))

    around = cv2.medianBlur(canonical, max(3, int(face * 0.07) | 1))
    lab = cv2.cvtColor(canonical, cv2.COLOR_BGR2LAB).astype(np.int16)
    base = cv2.cvtColor(around, cv2.COLOR_BGR2LAB).astype(np.int16)
    redder = lab[..., 1] - base[..., 1]
    darker = base[..., 0] - lab[..., 0]
    spots = (((redder > 5) | (darker > 14)) & (inside > 0)).astype(np.uint8)

    count, labels, stats, _ = cv2.connectedComponentsWithStats(spots)
    limit = (face * 0.05) ** 2  # larger areas are features or shadows, not spots
    keep = [i for i in range(1, count)
            if stats[i, cv2.CC_STAT_AREA] <= limit and max(stats[i, 2], stats[i, 3]) <= face * 0.07]
    found = np.isin(labels, keep).astype(np.float32)

    # A slow average over the frames, then two thresholds: a spot has to be seen
    # repeatedly to appear, and to stay unseen for a while to be dropped.
    score = found if "score" not in memory else memory["score"] * 0.85 + found * 0.15
    active = score > 0.45
    if "active" in memory:
        active |= memory["active"] & (score > 0.2)
    memory["score"], memory["active"] = score, active
    active = active & (skin > 0.5)
    if not active.any():
        return
    # Grow the mask so the faint rim of each spot is replaced too.
    mask = cv2.dilate(active.astype(np.uint8) * 255, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    healed = cv2.inpaint(canonical, mask, 3, cv2.INPAINT_TELEA)
    soft = cv2.GaussianBlur(mask, (5, 5), 0).astype(np.float32) / 255.0 * min(1.0, intensity * 1.3)

    # Back to the full-resolution frame.
    back = cv2.invertAffineTransform(matrix @ np.diag([scale, scale, 1.0]))
    size = (roi.shape[1], roi.shape[0])
    healed = cv2.warpAffine(healed, back, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    soft = cv2.warpAffine(soft, back, size, flags=cv2.INTER_LINEAR)
    roi[:] = cv2.blendLinear(np.ascontiguousarray(roi), healed, 1 - soft, soft)


def _strokes(shape, lines, thickness, feather):
    mask = np.zeros(shape[:2], np.uint8)
    cv2.polylines(mask, [np.round(line).astype(np.int32) for line in lines], False, 255,
                  max(1, int(thickness)), cv2.LINE_AA)
    return _soften(mask, feather).astype(np.float32) / 255.0


def contour(frame, points, colour, intensity, **_):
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


def _spot(frame, centre, long, short, direction, colour, strength, inside=None):
    """Brighten a soft oval: a Gaussian falloff, so it never shows an edge or a line.

    ``long`` and ``short`` are the radii, ``direction`` the vector of the long
    one. Screen blend: it only brightens, so the skin texture stays. Nothing is
    drawn outside the ``inside`` polygon, when one is given.
    """
    roi, origin = _region(frame, np.asarray(centre)[None], 1.8 * max(long, short) + 2)
    if roi is None or strength <= 0:
        return
    cos, sin = np.asarray(direction, np.float32) / (np.linalg.norm(direction) or 1.0)
    # The falloff is very smooth: compute it at half size, then enlarge.
    y, x = np.ogrid[:(roi.shape[0] + 1) // 2, :(roi.shape[1] + 1) // 2]
    dx = 2 * x.astype(np.float32) + 0.5 - float(centre[0] - origin[0])
    dy = 2 * y.astype(np.float32) + 0.5 - float(centre[1] - origin[1])
    u, v = dx * cos + dy * sin, dy * cos - dx * sin
    falloff = cv2.resize(np.exp(-2 * ((u / long) ** 2 + (v / short) ** 2)), (roi.shape[1], roi.shape[0]))
    if inside is not None:
        falloff *= _polygon_mask(roi.shape, [inside - origin], long * 0.3)
    amount = cv2.merge([falloff * (float(strength) * c / 255.0) for c in colour])
    base = np.ascontiguousarray(roi)
    roi[:] = cv2.add(base, cv2.multiply(cv2.bitwise_not(base), amount, dtype=cv2.CV_8U))


def highlight(frame, points, colour, intensity, **_):
    width = face_width(points)
    weight = side_visibility(points)
    level = 0.52 * intensity
    across = points[263] - points[33]
    for side in ("left", "right"):
        bone = points[lm.HIGHLIGHT_CHEEKBONE[side]]
        centre = bone[0] * 0.2 + bone[1] * 0.4 + bone[2] * 0.4
        _spot(frame, centre, width * 0.14, width * 0.085, bone[0] - bone[2], colour, level * weight[side],
              inside=points[lm.FACE_OVAL])
    nose = points[lm.HIGHLIGHT_NOSE]
    bridge = nose[-1] - nose[0]
    _spot(frame, (nose[0] + nose[-1]) / 2, np.linalg.norm(bridge) * 0.6, width * 0.048, bridge, colour, level * 0.6)
    _spot(frame, points[lm.NOSE_TIP], width * 0.045, width * 0.045, across, colour, level * 0.6)
    _spot(frame, points[0], width * 0.05, width * 0.03, across, colour, level * 0.6)  # cupid's bow
    _spot(frame, points[lm.FOREHEAD_CENTRE], width * 0.17, width * 0.11, across, colour, level * 0.55)
    _spot(frame, points[lm.CHIN_CENTRE], width * 0.075, width * 0.05, across, colour, level * 0.5)


_LASH_NOISE = np.random.default_rng(11).uniform(-1, 1, (40, 3))  # length, angle, root
# Lash count, length factor, stroke thickness, clumping.
LASH_STYLES = {"natural": (18, 1.0, 0.0038, False), "volume": (30, 1.05, 0.0046, False),
               "wispy": (22, 1.25, 0.0036, True)}


def lashes(frame, points, colour, intensity, style=None, **_):
    """Mascara: curled lashes growing from the upper lid, longer outwards."""
    width = face_width(points)
    weight = side_visibility(points)
    if intensity <= 0:
        return
    number, stretch, stroke, spikes = LASH_STYLES[style or "natural"]
    factor = 4  # draw large, then shrink, for fine smooth strokes
    for side in ("left", "right"):
        lid = points[lm.UPPER_LID[side]]  # outer corner first
        brow = points[lm.BROW_LOWER[side]]
        up = brow.mean(axis=0) - lid.mean(axis=0)
        up /= np.linalg.norm(up) or 1.0
        outwards = lid[0] - lid[-1]
        outwards /= np.linalg.norm(outwards) or 1.0
        roi, origin = _region(frame, lid, width * 0.1)
        if roi is None:
            continue
        big = np.zeros((roi.shape[0] * factor, roi.shape[1] * factor), np.uint8)
        steps = np.linspace(0, len(lid) - 1, number)
        for n, step in enumerate(steps[:-2]):
            jitter_length, jitter_angle, jitter_root = _LASH_NOISE[n]
            step = np.clip(step + 0.18 * jitter_root, 0, len(lid) - 1)
            root = np.array([np.interp(step, range(len(lid)), lid[:, 0]), np.interp(step, range(len(lid)), lid[:, 1])])
            outer = 1 - n / len(steps)  # 1 at the outer corner
            length = width * (0.022 + 0.028 * outer) * (0.6 + 0.6 * intensity) * stretch * (1 if n % 2 else 0.8)
            if spikes and n % 4:
                length *= 0.65
            length *= 1 + 0.22 * jitter_length
            direction = up * 0.8 + outwards * (0.95 * outer - 0.15 + 0.18 * jitter_angle)
            direction /= np.linalg.norm(direction)
            middle = root + direction * length * 0.55
            tip = middle + (direction * 0.6 + up * 0.5) * length * 0.5
            curve = np.round((np.array([root, middle, tip]) - origin) * factor).astype(np.int32)
            thick = max(2, int(width * stroke * factor))
            cv2.line(big, tuple(map(int, curve[0])), tuple(map(int, curve[1])), 255, thick, cv2.LINE_AA)
            cv2.line(big, tuple(map(int, curve[1])), tuple(map(int, curve[2])), 255, max(1, thick // 2), cv2.LINE_AA)
        mask = cv2.resize(big, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        _blend(roi, mask, colour, min(0.92, 0.35 + intensity) * weight[side], keep_texture=False)


# Drawing order matters: skin first, lines last.
EFFECTS = {"acne remover": acne_remover, "foundation": foundation, "contour": contour, "blush": blush,
           "highlight": highlight, "eyebrows": eyebrows, "eyeshadow": eyeshadow, "glitter": glitter,
           "eyeliner": eyeliner, "lashes": lashes, "lipstick": lipstick}
