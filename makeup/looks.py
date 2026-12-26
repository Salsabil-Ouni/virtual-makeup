"""Preset looks: {effect: (BGR colour, intensity)} and shade palettes."""


def _bgr(code):
    return int(code[4:6], 16), int(code[2:4], 16), int(code[0:2], 16)


# Muted, wearable shades, grouped by family. "Reference" colours are the ones in
# the project specification's illustration.
LIPSTICK_FAMILIES = {family: {name: _bgr(code) for name, code in shades} for family, shades in [
    ("Nudes", [("Nude beige", "B98272"), ("Peach nude", "C07F68"), ("Rose nude", "B5746F"),
               ("Caramel", "A56A50")]),
    ("Pinks", [("Fig rose", "A8525C"), ("Pink beige", "B8706F"), ("Rosewood", "9E5258"),
               ("Peach coral", "D4655C"), ("Cherry tint", "B52F45")]),  # Korean-style tints
    ("Corals", [("Soft coral", "C26A5E"), ("Coral", "D0574A"), ("Terracotta", "A8503A")]),
    ("Reds", [("Classic red", "A4252F"), ("Reference red", "B00036"), ("Cherry", "9B1B30"),
              ("Tomato", "BC2E24"), ("Ruby", "861F2D")]),
    ("Berries and plums", [("Berry", "8A3450"), ("Raspberry", "A02A5A"), ("Mauve pink", "8E5866"),
                           ("Plum", "6E2C4E"), ("Wine", "6B2430")]),
    ("Browns", [("Brick", "8F4238"), ("Cinnamon", "8A4B3A"), ("Mocha", "7A4B45"), ("Chocolate", "5E342C")]),
]}
LIPSTICK_SHADES = {name: colour for shades in LIPSTICK_FAMILIES.values() for name, colour in shades.items()}

EYESHADOW_SHADES = {name: _bgr(code) for name, code in [
    ("Reference beige", "C9AD89"), ("Champagne", "CDB49A"), ("Taupe", "8A7468"), ("Reference brown", "8D4A38"),
    ("Cocoa", "5E4338"), ("Bronze", "7D5C45"), ("Soft rose", "B98087"), ("Mauve", "8E6672"),
    ("Plum", "6B4A5C"), ("Navy", "454E66"), ("Olive", "6A6A4E"), ("Smoky", "56504F")]}

_FOUNDATION = _bgr("EDBFA9")
_LINER = _bgr("2A1F1C")
_MASCARA = _bgr("140E0D")
_CONTOUR = _bgr("8C6250")
_GLOW = _bgr("FFF0DC")
_ACNE = (_bgr("FFFFFF"), 0.7)  # the colour is not used

PRESETS = {
    "Natural": {"acne remover": _ACNE, "lashes": (_MASCARA, 0.3), "highlight": (_GLOW, 0.2),
                "foundation": (_FOUNDATION, 0.3), "blush": (_bgr("C9807A"), 0.2),
                "lipstick": (LIPSTICK_SHADES["Rosewood"], 0.3)},
    "Evening": {"acne remover": _ACNE, "lashes": (_MASCARA, 0.45), "contour": (_CONTOUR, 0.3),
                "highlight": (_GLOW, 0.35), "foundation": (_FOUNDATION, 0.35), "blush": (_bgr("B8696A"), 0.25),
                "eyebrows": (_bgr("4A362C"), 0.25), "eyeshadow": (EYESHADOW_SHADES["Reference brown"], 0.4),
                "glitter": (_bgr("E8D3B4"), 0.35), "eyeliner": (_LINER, 0.6),
                "lipstick": (LIPSTICK_SHADES["Classic red"], 0.65)},
    "Soft pink": {"lashes": (_MASCARA, 0.45), "highlight": (_bgr("FFE4EC"), 0.3), "blush": (_bgr("D08A90"), 0.3), "eyeshadow": (EYESHADOW_SHADES["Soft rose"], 0.3),
                  "glitter": (_bgr("EBD9DA"), 0.3), "eyeliner": (_LINER, 0.4),
                  "lipstick": (LIPSTICK_SHADES["Soft coral"], 0.4)},
    "Bronze": {"lashes": (_MASCARA, 0.45), "contour": (_CONTOUR, 0.4), "highlight": (_bgr("F8D9A8"), 0.35),
               "foundation": (_bgr("C99A7C"), 0.25), "blush": (_bgr("A86A56"), 0.25),
               "eyeshadow": (EYESHADOW_SHADES["Bronze"], 0.35), "glitter": (_bgr("D9B98F"), 0.35),
               "eyeliner": (_LINER, 0.5), "lipstick": (LIPSTICK_SHADES["Brick"], 0.45)},
}
