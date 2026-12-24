"""Skin-tone measurement, shade finder and look recommendation."""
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

# A generic foundation range (no brand), light to deep, as RGB hex codes.
FOUNDATION_RANGE = [
    ("01 Porcelain", "F6E1D3"), ("02 Ivory", "F1D3BD"), ("03 Light Beige", "E8C3A6"),
    ("04 Vanilla", "DEB48F"), ("05 Natural", "D2A27C"), ("06 Sand", "C5906A"),
    ("07 Honey", "B67E57"), ("08 Caramel", "A46C46"), ("09 Chestnut", "8D5837"),
    ("10 Cocoa", "74452B"), ("11 Espresso", "5C3522"), ("12 Ebony", "46291B")]

SHADES_PER_LOOK = {"rosy": "cool", "golden": "warm"}


def classify(ita):
    return next(name for limit, name in ITA_CLASSES if ita > limit)


def bgr_to_lab(colour):
    """CIE Lab (D65) of one BGR colour, L in [0, 100]."""
    pixel = np.float32([[colour]]) / 255.0
    return cv2.cvtColor(pixel, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float64)


def delta_e_2000(lab1, lab2):
    """CIEDE2000 colour difference (Sharma, Wu and Dalal, 2005)."""
    L1, a1, b1 = lab1
    L2, a2, b2 = lab2
    c_bar = (np.hypot(a1, b1) + np.hypot(a2, b2)) / 2
    g = 0.5 * (1 - np.sqrt(c_bar ** 7 / (c_bar ** 7 + 25.0 ** 7)))
    a1, a2 = (1 + g) * a1, (1 + g) * a2
    c1, c2 = np.hypot(a1, b1), np.hypot(a2, b2)
    h1, h2 = np.degrees(np.arctan2(b1, a1)) % 360, np.degrees(np.arctan2(b2, a2)) % 360
    dL, dC = L2 - L1, c2 - c1
    dh = 0.0 if c1 * c2 == 0 else (h2 - h1 + 180) % 360 - 180
    dH = 2 * np.sqrt(c1 * c2) * np.sin(np.radians(dh) / 2)
    L_bar, C_bar = (L1 + L2) / 2, (c1 + c2) / 2
    if c1 * c2 == 0:
        h_bar = h1 + h2
    elif abs(h1 - h2) <= 180:
        h_bar = (h1 + h2) / 2
    else:
        h_bar = ((h1 + h2 + 360) / 2) % 360
    t = (1 - 0.17 * np.cos(np.radians(h_bar - 30)) + 0.24 * np.cos(np.radians(2 * h_bar))
         + 0.32 * np.cos(np.radians(3 * h_bar + 6)) - 0.20 * np.cos(np.radians(4 * h_bar - 63)))
    d_theta = 30 * np.exp(-(((h_bar - 275) / 25) ** 2))
    r_c = 2 * np.sqrt(C_bar ** 7 / (C_bar ** 7 + 25.0 ** 7))
    s_l = 1 + 0.015 * (L_bar - 50) ** 2 / np.sqrt(20 + (L_bar - 50) ** 2)
    s_c, s_h = 1 + 0.045 * C_bar, 1 + 0.015 * C_bar * t
    r_t = -np.sin(np.radians(2 * d_theta)) * r_c
    return float(np.sqrt((dL / s_l) ** 2 + (dC / s_c) ** 2 + (dH / s_h) ** 2 + r_t * (dC / s_c) * (dH / s_h)))


def skin_colour(frame_bgr, points, indices=(lm.CHEEK["left"], lm.CHEEK["right"])):
    """Median Lab colour of small discs centred on the given landmarks."""
    radius = max(2, int(face_width(points) * 0.05))
    mask = np.zeros(frame_bgr.shape[:2], np.uint8)
    for index in indices:
        cv2.circle(mask, tuple(np.round(points[index]).astype(int)), radius, 255, -1)
    if not mask.any():
        return None
    lab = cv2.cvtColor(frame_bgr.astype(np.float32) / 255.0, cv2.COLOR_BGR2LAB)
    return np.median(lab[mask > 0], axis=0).astype(np.float64)


def analyse_skin(frame_bgr, points):
    """Tone (ITA), undertone and closest foundation shades.

    The result depends on the lighting and the camera's white balance.
    """
    lab = skin_colour(frame_bgr, points)
    if lab is None:
        return None
    L, a, b = lab
    ita = float(np.degrees(np.arctan2(L - 50.0, b)))
    hue = float(np.degrees(np.arctan2(b, a)))  # higher = more yellow than red
    undertone = "warm" if hue > 60 else "cool" if hue < 48 else "neutral"
    ranked = sorted((delta_e_2000(lab, bgr_to_lab(_hex_to_bgr(code))), name, code)
                    for name, code in FOUNDATION_RANGE)
    tone = classify(ita)
    return {"ita": ita, "tone": tone, "undertone": undertone, "look": RECOMMENDED[tone],
            "skin_hex": _lab_to_hex(lab),
            "shades": [{"name": name, "hex": f"#{code}", "delta_e": round(d, 1)} for d, name, code in ranked[:3]]}


def _hex_to_bgr(code):
    return int(code[4:6], 16), int(code[2:4], 16), int(code[0:2], 16)


def _lab_to_hex(lab):
    b, g, r = np.clip(cv2.cvtColor(np.float32([[lab]]), cv2.COLOR_LAB2BGR)[0, 0] * 255, 0, 255).astype(int)
    return f"#{r:02X}{g:02X}{b:02X}"
