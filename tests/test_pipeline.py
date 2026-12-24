import cv2
import numpy as np

from makeup import landmarks as lm
from makeup.effects import EFFECTS
from makeup.looks import PRESETS
from makeup.render import apply_look
from makeup.shades import analyse_skin, classify
from makeup.smoothing import FILTERS, OneEuroFilter
from makeup.tracker import FaceTracker
from tests.synthetic import canonical_points, drawn_face

POINTS = canonical_points()


def changed(look, points=POINTS):
    frame = drawn_face(POINTS)
    out = frame.copy()
    apply_look(out, points, look)
    return (np.abs(out.astype(int) - frame).sum(axis=2) > 12)


def test_each_effect_changes_pixels():
    for name in EFFECTS:
        if name not in ("foundation", "acne remover"):  # tested separately
            assert changed({name: ((0, 255, 0), 0.8)}).sum() > 30, name  # contrasting colour


def test_foundation_reaches_above_the_mesh_only_on_skin():
    top = POINTS[10].astype(int)
    spot = (slice(top[1] - 20, top[1] - 8), slice(top[0] - 10, top[0] + 10))
    look = {"foundation": ((0, 200, 0), 1.0)}
    for colour, painted in [((140, 170, 210), True), ((25, 25, 30), False)]:  # skin, hair
        frame = drawn_face(POINTS)
        frame[spot] = colour
        out = frame.copy()
        apply_look(out, POINTS, look)
        difference = np.abs(out[spot].astype(int) - frame[spot]).sum(axis=2).mean()
        assert (difference > 8) == painted, (colour, difference)


def test_acne_remover_fills_a_spot_and_leaves_clean_skin():
    look = {"acne remover": ((0, 0, 0), 1.0)}
    clean = drawn_face(POINTS)
    x, y = POINTS[50].astype(int)  # cheek
    spotted = clean.copy()
    cv2.circle(spotted, (int(x), int(y)), 3, (70, 70, 190), -1)
    out = spotted.copy()
    apply_look(out, POINTS, look)
    patch = (slice(y - 2, y + 3), slice(x - 2, x + 3))
    error = lambda image: np.abs(image[patch].astype(int) - clean[patch]).mean()
    assert error(out) < 0.35 * error(spotted)
    far = (slice(y - 2, y + 3), slice(x + 25, x + 30))
    assert np.abs(out[far].astype(int) - spotted[far]).mean() < 2


def test_empty_look_and_zero_intensity_change_nothing():
    assert not changed({}).any()
    assert not changed({name: (c, 0.0) for name, (c, _) in PRESETS["Evening"].items()}).any()


def test_lipstick_does_not_paint_the_mouth_opening():
    x, y = POINTS[[13, 14]].mean(axis=0).astype(int)
    assert not changed({"lipstick": ((0, 0, 255), 1.0)})[y, x]


def test_effect_follows_the_face():
    look = {"lipstick": ((0, 0, 255), 1.0)}
    before = np.argwhere(changed(look)).mean(axis=0)
    moved = drawn_face(POINTS + (40, 25))
    out = moved.copy()
    apply_look(out, POINTS + (40, 25), look)
    after = np.argwhere(np.abs(out.astype(int) - moved).sum(axis=2) > 12).mean(axis=0)
    assert np.allclose(after - before, (25, 40), atol=2)


def test_face_partly_or_fully_outside_the_frame():
    for offset in [(-320, 0), (330, 200), (2000, 2000)]:
        apply_look(drawn_face(POINTS), POINTS + offset, PRESETS["Evening"])


def test_one_euro_reduces_jitter_and_follows_motion():
    rng = np.random.default_rng(1)
    still = [POINTS + rng.normal(0, 1, POINTS.shape) for _ in range(90)]
    smoother = OneEuroFilter(min_cutoff=1.2, beta=8.0)
    out = np.array([smoother(p, i / 30) for i, p in enumerate(still)])
    assert np.diff(out[30:], axis=0).std() < 0.6 * np.diff(still[30:], axis=0).std()
    smoother = OneEuroFilter(min_cutoff=1.2, beta=8.0)
    for i in range(60):
        last = smoother(POINTS + (i * 8, 0), i / 30)
    assert np.abs(last - (POINTS + (59 * 8, 0))).max() < 8


def test_filters_accept_first_frame():
    for factory in FILTERS.values():
        assert np.allclose(factory()(POINTS, 0.0), POINTS)


def test_tracker_returns_nothing_without_a_face():
    tracker = FaceTracker()
    assert tracker.process(np.zeros((240, 320, 3), np.uint8), 0) == []
    assert tracker.process(np.zeros((240, 320, 3), np.uint8), 0) == []  # same timestamp
    tracker.close()


def test_skin_tone():
    assert classify(60) == "very light" and classify(0) == "brown" and classify(-50) == "dark"
    result = analyse_skin(drawn_face(POINTS), POINTS)
    assert result["look"] in PRESETS
    assert len(lm.EVAL_POINTS_68) == len(lm.EVAL_POINTS_MEDIAPIPE) == len(lm.EVAL_POINT_NAMES)
