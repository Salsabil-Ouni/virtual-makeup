"""Stabilisers, head pose, occlusion, gestures and colour science."""
import cv2
import numpy as np
import pytest

from makeup import landmarks as lm
from makeup.effects import EFFECTS, OPTIONS, STYLES, eyeliner_shape, scene_light
from makeup.insights import Insights
from makeup.looks import LIPSTICK_SHADES, PRESETS
from makeup.render import apply_look
from makeup.segmentation import move_mask
from makeup.shades import analyse_skin, bgr_to_lab, delta_e_2000
from makeup.smoothing import FILTERS, EMAFilter, OneEuroFilter, RigidShapeFilter
from makeup.tracker import TrackedFace, head_pose
from makeup.transfer import adapt_to_skin, look_from_face, neutralise_light
from tests.synthetic import canonical_points, drawn_face

POINTS = canonical_points()


def rotation(points, degrees, centre=(320, 240)):
    a = np.radians(degrees)
    matrix = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return (points - centre) @ matrix.T + centre


@pytest.mark.parametrize("name", FILTERS)
def test_filter_first_output_is_the_input(name):
    grey = np.zeros((480, 640), np.uint8)
    assert np.allclose(FILTERS[name]()(POINTS, 0.0, grey), POINTS)


# Fixed parameters: this checks how each filter works, not the tuned defaults.
@pytest.mark.parametrize("smoother", [EMAFilter(0.5), OneEuroFilter(1.2, 8.0), RigidShapeFilter()],
                         ids=["ema", "one_euro", "rigid_shape"])
def test_filter_reduces_trembling_on_a_still_face(smoother):
    rng = np.random.default_rng(1)
    frames = [POINTS + rng.normal(0, 1, POINTS.shape) for _ in range(90)]
    out = np.array([smoother(p, i / 30) for i, p in enumerate(frames)])
    assert np.diff(out[30:], axis=0).std() < 0.8 * np.diff(frames[30:], axis=0).std()


def test_rigid_shape_follows_a_turning_head_across_the_angle_wrap():
    smoother = FILTERS["rigid_shape"]()
    for i in range(80):
        truth = rotation(POINTS, 150 + i)  # the eye line passes through 180 degrees
        out = smoother(truth, i / 30)
    assert np.abs(out - truth).max() < 6


def test_head_pose_signs():
    identity = np.eye(4)
    assert head_pose(identity) == pytest.approx((0, 0, 0))
    a = np.radians(20)
    about_y = np.array([[np.cos(a), 0, np.sin(a), 0], [0, 1, 0, 0], [-np.sin(a), 0, np.cos(a), 0], [0, 0, 0, 1]])
    assert head_pose(about_y) == pytest.approx((20, 0, 0))


def test_nothing_is_painted_where_the_face_is_hidden():
    frame = drawn_face(POINTS)
    hidden = np.zeros(frame.shape[:2], np.float32)
    out = frame.copy()
    apply_look(out, POINTS, PRESETS["Evening"], hidden)
    assert np.array_equal(out, frame)
    half = np.ones(frame.shape[:2], np.float32)
    half[:, :320] = 0
    apply_look(out, POINTS, PRESETS["Evening"], half)
    assert np.array_equal(out[:, :320], frame[:, :320]) and not np.array_equal(out[:, 320:], frame[:, 320:])


def test_mask_follows_the_face():
    mask = np.zeros((100, 100), np.float32)
    mask[40:60, 40:60] = 1
    to_frame = np.float32([[1, 0, 270], [0, 1, 190]])  # crop placed around (320, 240)
    moved = move_mask(mask, to_frame, POINTS, POINTS + (30, -10), (480, 640))
    ys, xs = np.nonzero(moved > 0.5)
    assert xs.mean() == pytest.approx(349.5, abs=1) and ys.mean() == pytest.approx(229.5, abs=1)


@pytest.mark.parametrize("effect, style", [(e, s) for e, styles in STYLES.items() for s in styles])
def test_every_style_renders(effect, style):
    assert effect in EFFECTS
    frame = drawn_face(POINTS)
    out = frame.copy()
    apply_look(out, POINTS, {effect: ((0, 200, 0), 0.8, style)})
    assert (np.abs(out.astype(int) - frame).sum(axis=2) > 12).sum() > 30


@pytest.mark.parametrize("setting", ["matte", "gloss", "shimmer"])
def test_each_lipstick_slider_changes_the_lips_only(setting):
    frame = drawn_face(POINTS)
    # A bright patch gives the matte setting a highlight to flatten.
    cv2.circle(frame, tuple(int(v) for v in (POINTS[17] + POINTS[14]) / 2), 6, (250, 250, 250), -1)
    plain, changed = frame.copy(), frame.copy()
    colour = (40, 30, 160)
    apply_look(plain, POINTS, {"lipstick": (colour, 0.8)})
    apply_look(changed, POINTS, {"lipstick": (colour, 0.8, {setting: 1.0})})
    difference = np.abs(changed.astype(int) - plain).sum(axis=2)
    assert (difference > 8).sum() > 10
    ys, xs = np.nonzero(difference > 8)
    low, high = POINTS[lm.LIPS_OUTER].min(axis=0), POINTS[lm.LIPS_OUTER].max(axis=0)
    assert xs.min() > low[0] - 8 and xs.max() < high[0] + 8 and ys.min() > low[1] - 8 and ys.max() < high[1] + 8


@pytest.mark.parametrize("side", ["left", "right"])
def test_winged_eyeliner_flicks_up_and_thickens_outwards(side):
    outer, inner = POINTS[lm.UPPER_LID[side][0]], POINTS[lm.UPPER_LID[side][-1]]
    shape = eyeliner_shape(POINTS, side, "wing")
    tip = shape[np.argmax((shape - inner) @ (outer - inner))]
    assert np.linalg.norm(tip - outer) > 0.04 * np.linalg.norm(POINTS[454] - POINTS[234])
    assert tip[1] < outer[1] - 4  # above the outer corner
    frame = np.full((480, 640, 3), 200, np.uint8)
    apply_look(frame, POINTS, {"eyeliner": ((0, 0, 0), 1.0, "wing")})
    dark = (frame[..., 0] < 120).sum(axis=0)  # thickness of the line, column by column
    thickness = lambda share: dark[int(inner[0] + share * (outer[0] - inner[0]))]
    assert thickness(0.85) > thickness(0.2)


def test_blemish_remover_does_not_flash():
    base = drawn_face(POINTS)
    for x, y in (POINTS[50] + (4, 2), POINTS[280] + (-6, 5), POINTS[151]):
        cv2.circle(base, (int(x), int(y)), 3, (100, 115, 190), -1)  # faint: close to the threshold

    def changes(remember):
        rng = np.random.default_rng(4)
        memory, seen = {}, []
        for _ in range(40):
            frame = np.clip(base + rng.normal(0, 5, base.shape), 0, 255).astype(np.uint8)
            out = frame.copy()
            apply_look(out, POINTS, {"acne remover": ((0, 0, 0), 0.8)}, memory=memory if remember else None)
            blurred = [cv2.GaussianBlur(image.astype(np.float32), (0, 0), 2) for image in (out, frame)]
            seen.append(np.abs(blurred[0] - blurred[1]).max(axis=2) > 5)
        return np.mean([np.count_nonzero(a ^ b) for a, b in zip(seen[15:], seen[16:])]), seen[-1].sum()

    steady, corrected = changes(True)
    flashing, _ = changes(False)
    assert corrected > 10 and steady < 0.5 * flashing


def test_highlighter_is_soft_at_full_strength():
    frame = np.full((480, 640, 3), 120, np.uint8)
    out = frame.copy()
    apply_look(out, POINTS, {"highlight": ((255, 255, 255), 1.0)})
    added = out[..., 0].astype(int) - 120
    assert added.max() > 30
    step = max(np.abs(np.diff(added, axis=0)).max(), np.abs(np.diff(added, axis=1)).max())
    assert step <= 12  # no hard edge or thin line


def make_face(**expressions):
    face = TrackedFace(0, None)
    face.points = face.raw = POINTS
    face.expressions = expressions
    return face


def run(insights, seconds, start=0.0, **expressions):
    frame = drawn_face(POINTS)
    gestures = []
    for i in range(int(seconds * 30)):
        state = insights.update([make_face(**expressions)], frame, None, start + i / 30)
        gestures += state["gestures"]
    return state, gestures


def test_blinks_smiles_and_winks_are_counted_once():
    insights = Insights()
    run(insights, 0.2)
    run(insights, 0.2, 0.2, eyeBlinkLeft=0.9, eyeBlinkRight=0.9)
    state, _ = run(insights, 0.2, 0.4)
    assert state["counts"]["blink"] == 1
    _, gestures = run(insights, 3.0, 1.0, mouthSmileLeft=0.9, mouthSmileRight=0.9)
    assert gestures == ["smile"]
    _, gestures = run(insights, 1.0, 5.0, eyeBlinkLeft=0.9, eyeBlinkRight=0.05)
    assert gestures == ["wink"]


def test_alerts_and_report():
    insights = Insights()
    frame = drawn_face(POINTS)
    covered = np.zeros(frame.shape[:2], np.float32)
    state = insights.update([make_face()], frame, covered, 0.0)
    assert state["occlusion"] == 1.0 and any("covers" in a for a in state["alerts"])
    state = insights.update([], frame, None, 0.1)
    assert state["counts"]["face lost"] == 1 and state["alerts"]
    report = insights.report()
    assert report["frames"] == 2 and report["detection_rate"] == 0.5


def test_ciede2000_matches_the_published_test_pair():
    # Sharma, Wu and Dalal (2005), table 1, pair 1.
    assert delta_e_2000((50, 2.6772, -79.7751), (50, 0, -82.7485)) == pytest.approx(2.0425, abs=1e-4)


def test_shade_finder_prefers_the_closest_shade():
    frame = np.full((480, 640, 3), (124, 162, 210), np.uint8)  # "05 Natural"
    result = analyse_skin(frame, POINTS)
    assert result["shades"][0]["name"] == "05 Natural" and result["shades"][0]["delta_e"] < 1


def test_copy_a_look_recovers_the_lipstick_colour():
    frame = drawn_face(POINTS)
    wine = LIPSTICK_SHADES["Wine"]
    apply_look(frame, POINTS, {"lipstick": (wine, 0.9)})
    found = look_from_face(frame, POINTS)["lipstick"][0]
    assert delta_e_2000(bgr_to_lab(found), bgr_to_lab(wine)) < delta_e_2000(
        bgr_to_lab(found), bgr_to_lab(LIPSTICK_SHADES["Soft coral"]))
    assert "eyeshadow" not in look_from_face(drawn_face(POINTS), POINTS)


def test_copy_a_look_reads_coloured_eyeshadow_only_when_worn():
    frame = drawn_face(POINTS)
    assert "eyeshadow" not in look_from_face(frame, POINTS)
    apply_look(frame, POINTS, {"eyeshadow": ((160, 70, 30), 0.9)})  # blue
    colour, strength = look_from_face(frame, POINTS)["eyeshadow"]
    assert colour[0] > colour[2] and strength >= 0.45


def test_copied_shades_are_fitted_to_the_wearer():
    dark, light = np.array([35.0, 15.0, 20.0]), np.array([75.0, 12.0, 18.0])
    look = {"blush": ((60, 60, 140), 0.5), "lipstick": ((40, 30, 160), 0.85)}
    fitted = adapt_to_skin(look, dark, light)
    assert bgr_to_lab(fitted["blush"][0])[0] > bgr_to_lab(look["blush"][0])[0] + 25  # lighter skin, lighter blush
    assert fitted["lipstick"] == look["lipstick"]


def test_warm_light_is_removed_before_reading_colours():
    frame = drawn_face(POINTS)
    for eye in lm.EYE.values():
        cv2.fillPoly(frame, [np.round(POINTS[eye]).astype(np.int32)], (215, 215, 220))
    warm = np.clip(frame * np.float32((0.8, 1.0, 1.08)), 0, 255).astype(np.uint8)
    lip = tuple(np.round(POINTS[14] + (POINTS[17] - POINTS[14]) * 0.6).astype(int)[::-1])
    seen = bgr_to_lab(warm[lip])[2]
    assert bgr_to_lab(neutralise_light(warm, POINTS)[lip])[2] < seen - 6  # less orange


def test_lipstick_is_toned_down_only_in_a_dull_picture():
    frame = drawn_face(POINTS)
    assert scene_light(frame, POINTS) == pytest.approx((1.0, 0.0))
    dull = cv2.cvtColor(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    assert scene_light(dull, POINTS)[0] < 0.7
    gained = []
    for picture in (frame, dull):
        made_up = picture.copy()
        apply_look(made_up, POINTS, {"lipstick": ((47, 37, 164), 0.9)})
        lip = tuple(np.round(POINTS[14] + (POINTS[17] - POINTS[14]) * 0.6).astype(int)[::-1])
        gained.append(bgr_to_lab(made_up[lip])[1] - bgr_to_lab(picture[lip])[1])
    assert gained[1] > 10 and bgr_to_lab(made_up[lip])[1] < 45  # visible, not glowing


def test_reference_points_are_consistent():
    assert len(lm.EVAL_POINTS_68) == len(lm.EVAL_POINTS_MEDIAPIPE) == len(lm.EVAL_POINT_NAMES)
