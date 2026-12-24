"""Index groups of the MediaPipe 478-point face mesh.

"left"/"right" refer to the side of the image for a non-mirrored frame.
"""

LIPS_OUTER = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]
LIPS_INNER = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]

# Upper eyelid, ordered from the outer corner to the inner corner.
UPPER_LID = {"left": [33, 246, 161, 160, 159, 158, 157, 173, 133],
             "right": [263, 466, 388, 387, 386, 385, 384, 398, 362]}
EYE = {"left": [33, 246, 161, 160, 159, 158, 157, 173, 133, 155, 154, 153, 145, 144, 163, 7],
       "right": [263, 466, 388, 387, 386, 385, 384, 398, 362, 382, 381, 380, 374, 373, 390, 249]}
# Lower edge of each eyebrow, same ordering as UPPER_LID.
BROW_LOWER = {"left": [46, 53, 52, 65, 55], "right": [276, 283, 282, 295, 285]}
BROW_UPPER = {"left": [70, 63, 105, 66, 107], "right": [300, 293, 334, 296, 336]}

CHEEK = {"left": 50, "right": 280}
FACE_SIDE = {"left": 234, "right": 454}
NOSE_TIP = 1
NOSTRILS = [64, 98, 97, 2, 326, 327, 294, 4]
# Contour: hollow of the cheeks, sides of the nose, temples.
CONTOUR_CHEEK = {"left": [234, 147, 187, 207], "right": [454, 376, 411, 427]}
CONTOUR_NOSE = {"left": [193, 174, 198], "right": [417, 399, 420]}
CONTOUR_TEMPLE = {"left": [162, 21, 54], "right": [389, 251, 284]}
# Highlight: cheekbones, bridge of the nose, cupid's bow, forehead, chin.
HIGHLIGHT_CHEEKBONE = {"left": [116, 117, 118], "right": [345, 346, 347]}
HIGHLIGHT_NOSE = [6, 197, 195, 5]
CUPID_BOW = [37, 0, 267]
FOREHEAD_CENTRE = 151
CHIN_CENTRE = 199
FACE_TOP = 10
CHIN = 152
BETWEEN_BROWS = 9
# Upper part of the face oval, from image left to image right.
FOREHEAD_ARC = [127, 162, 21, 54, 103, 67, 109, 10, 338, 297, 332, 284, 251, 389, 356]

FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
             152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]

# Points used for manual annotation and model comparison:
# outer and inner corner of each eye, then the two mouth corners.
EVAL_POINTS_MEDIAPIPE = [33, 133, 362, 263, 61, 291]
EVAL_POINTS_68 = [36, 39, 42, 45, 48, 54]
EVAL_POINT_NAMES = ["left eye outer", "left eye inner", "right eye inner", "right eye outer",
                    "left mouth corner", "right mouth corner"]
