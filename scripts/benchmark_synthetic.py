"""Compare the temporal filters against exact ground truth.

    python scripts/benchmark_synthetic.py --faces "path/to/faces/*.png"
    python scripts/benchmark_synthetic.py --tune --faces "path/to/tuning/*.png"

A still face image is moved by a known similarity transform, or its mouth is
opened and closed by a known local warp ("talk"), with sensor noise and light
flicker. The true landmark positions of every frame are therefore known:
the landmarks of the still image, transformed. Without --faces the drawn test
face is used.

Metrics, in percent of the distance between the outer eye corners:
  error   mean distance to the true position (includes lag); lips only for "talk"
  jitter  mean frame-to-frame acceleration of that error (visible trembling)

Limit: no 3D head rotation and only a simplified mouth movement.

The detector runs as in the application (two faces allowed). When only one face
is allowed, MediaPipe smooths the points itself in video mode; that is reported
as the "built_in" method.
"""
import argparse
import csv
import glob
import itertools
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from makeup import landmarks as lm  # noqa: E402
from makeup.smoothing import FILTERS  # noqa: E402
from makeup.tracker import FaceTracker  # noqa: E402

FPS, FRAMES, SIZE = 30, 90, 640
MOTIONS = ("still", "slow", "fast", "shake", "zoom_tilt", "talk")


def motion(kind, rng):
    """List of 2x3 matrices, one per frame."""
    t = np.arange(FRAMES) / FPS
    dx = dy = angle = np.zeros(FRAMES)
    scale = np.ones(FRAMES)
    phase = rng.uniform(0, 2 * np.pi)
    if kind == "slow":
        dx = 45 * np.sin(2 * np.pi * 0.3 * t + phase)
        dy = 15 * np.sin(2 * np.pi * 0.2 * t)
    elif kind == "fast":
        dx = 90 * np.sin(2 * np.pi * 1.1 * t + phase)
        dy = 30 * np.sin(2 * np.pi * 0.7 * t)
    elif kind == "shake":
        dx = np.convolve(rng.normal(0, 14, FRAMES), np.ones(5) / 5, "same")
        dy = np.convolve(rng.normal(0, 9, FRAMES), np.ones(5) / 5, "same")
    elif kind == "zoom_tilt":
        scale = 1 + 0.2 * np.sin(2 * np.pi * 0.4 * t + phase)
        angle = 18 * np.sin(2 * np.pi * 0.5 * t)
    matrices = []
    for i in range(FRAMES):
        m = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), float(angle[i]), float(scale[i]))
        m[:, 2] += (dx[i], dy[i])
        matrices.append(m)
    return matrices


def open_mouth(base, reference, amount):
    """Push the lower lip and chin down by ``amount`` pixels (smooth local warp)."""
    centre = reference[17]  # bottom of the lower lip
    sigma = 0.11 * np.linalg.norm(reference[454] - reference[234])
    split = reference[[13, 14]].mean(axis=0)[1]  # only below the mouth opening

    def shift(x, y):
        below = np.clip((y - split) / (0.25 * sigma) + 0.5, 0, 1)
        return amount * below * np.exp(-((x - centre[0]) ** 2 + (y - centre[1]) ** 2) / (2 * sigma ** 2))

    y, x = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    frame = cv2.remap(base, x, (y - shift(x, y)).astype(np.float32), cv2.INTER_LINEAR)
    moved = reference.copy()
    moved[:, 1] += shift(reference[:, 0], reference[:, 1])
    return frame, moved


def sequence(base, kind, seed, max_faces=2):
    """Run the detector on a moving copy of ``base``: (raw, truth, grey frames)."""
    rng = np.random.default_rng(seed)
    reference_tracker = FaceTracker("none", max_faces=1)
    for i in range(3):
        found = reference_tracker.process(base, i * 33)
    reference_tracker.close()
    if not found:
        raise SystemExit("No face found in a benchmark image.")
    reference = found[0].raw

    tracker = FaceTracker("none", max_faces=max_faces)
    raw, truth, greys = [], [], []
    for i, m in enumerate(motion(kind, rng)):
        image, landmarks = base, reference
        if kind == "talk":
            amount = 16 * max(0.0, np.sin(2 * np.pi * 1.8 * i / FPS)) ** 2
            image, landmarks = open_mouth(base, reference, amount)
        frame = cv2.warpAffine(image, m, (SIZE, SIZE), borderMode=cv2.BORDER_REPLICATE)
        frame = frame * rng.uniform(0.95, 1.05) + rng.normal(0, 4, frame.shape)
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        faces = tracker.process(frame, i * 1000 / FPS)
        if not faces:
            continue
        raw.append(faces[0].raw)
        truth.append(landmarks @ m[:, :2].T + m[:, 2])
        greys.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    tracker.close()
    return np.array(raw), np.array(truth), greys, kind


def score(factory, data):
    """(error, jitter) of one filter on one sequence."""
    raw, truth, greys, kind = data
    smoother = factory()
    output = np.array([np.array(smoother(p, i / FPS, g)) for i, (p, g) in enumerate(zip(raw, greys))])
    eyes = np.linalg.norm(truth[:, 33] - truth[:, 263], axis=1)[:, None]
    difference = output - truth
    measured = lm.LIPS_OUTER + lm.LIPS_INNER if kind == "talk" else slice(None)
    error = (np.linalg.norm(difference, axis=2) / eyes)[5:, measured].mean() * 100
    jitter = (np.linalg.norm(np.diff(difference, n=2, axis=0), axis=2) / eyes[2:])[5:].mean() * 100
    return error, jitter


def load(paths, seed, max_faces=2):
    images = [cv2.imread(p) for p in paths]
    if not images:
        from tests.synthetic import canonical_points, drawn_face
        images = [drawn_face(canonical_points(SIZE, SIZE, 340), SIZE, SIZE)]
    data = {}
    for n, image in enumerate(images):
        image = cv2.resize(image, (SIZE, SIZE))
        for kind in MOTIONS:
            data[(n, kind)] = sequence(image, kind, seed + 17 * n + MOTIONS.index(kind), max_faces)
    return data


GRIDS = {
    "ema": {"alpha": [0.3, 0.5, 0.7, 0.85, 0.95]},
    "one_euro": {"min_cutoff": [0.3, 0.6, 1.2, 2.5, 5.0], "beta": [8.0, 25.0, 80.0, 250.0]},
    "rigid_shape": {"motion_cutoff": [1.5, 4.0, 8.0, 16.0], "motion_beta": [20.0, 100.0, 300.0, 1000.0],
                    "shape_cutoff": [0.2, 0.5, 1.0, 2.0], "shape_beta": [1.0, 5.0, 20.0, 80.0]},
    "flow": {"detection_weight": [0.2, 0.35, 0.5, 0.7, 0.85], "max_disagreement": [0.015, 0.03]},
}
TOLERANCE = 1.05


def per_motion(factory, data):
    """{motion: (error, jitter)} averaged over the faces."""
    scores = {}
    for (_, kind), sequence_data in data.items():
        scores.setdefault(kind, []).append(score(factory, sequence_data))
    return {kind: np.mean(values, axis=0) for kind, values in scores.items()}


def tune(data):
    """Least trembling on a still face, without losing accuracy in motion.

    A candidate is accepted only if, for every motion type, its error stays
    within 5 % of the unfiltered detector's. Among those, the one with the
    lowest jitter on the still face wins.
    """
    raw = per_motion(FILTERS["none"], data)
    print(f"{'none':12s} still jitter={raw['still'][1]:.3f} "
          f"mean error={np.mean([v[0] for v in raw.values()]):.3f}")
    for name, grid in GRIDS.items():
        results = []
        for values in itertools.product(*grid.values()):
            params = dict(zip(grid, values))
            scores = per_motion(lambda: FILTERS[name](**params), data)
            worst = max(scores[kind][0] / raw[kind][0] for kind in scores)
            results.append((max(worst, TOLERANCE), scores["still"][1],
                            np.mean([v[0] for v in scores.values()]), worst, params))
        limit, jitter, error, worst, params = min(results, key=lambda r: (r[0], r[1]))
        print(f"{name:12s} still jitter={jitter:.3f} mean error={error:.3f} worst error ratio={worst:.3f} {params}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--faces", default="", help="glob of face images")
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--out", default=str(ROOT / "results" / "synthetic_benchmark.csv"))
    args = parser.parse_args()
    paths = sorted(glob.glob(args.faces)) if args.faces else []
    if args.faces and not paths:
        raise SystemExit("No image matches --faces.")
    if args.tune:
        tune(load(paths, seed=100))
        return
    data = load(paths, seed=2000)
    rows = []
    methods = {name: (factory, data) for name, factory in FILTERS.items()}
    methods["built_in"] = (FILTERS["none"], load(paths, seed=2000, max_faces=1))
    for name, (factory, sequences) in methods.items():
        for kind in MOTIONS:
            scores = [score(factory, d) for (_, k), d in sequences.items() if k == kind]
            error, jitter = np.mean(scores, axis=0)
            rows.append({"filter": name, "motion": kind, "faces": len(scores), "error": error, "jitter": jitter})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'filter':12s}" + "".join(f"{k:>18s}" for k in MOTIONS) + "              mean")
    for name in methods:
        mine = [r for r in rows if r["filter"] == name]
        cells = "".join(f"{r['error']:>10.2f}/{r['jitter']:<7.2f}" for r in mine)
        print(f"{name:12s}{cells}  {np.mean([r['error'] for r in mine]):.2f}/{np.mean([r['jitter'] for r in mine]):.2f}")


if __name__ == "__main__":
    main()
