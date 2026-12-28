"""Compare the landmark models without annotations.

    python scripts/evaluate_models.py "data/eval/test/*.png"

MediaPipe Face Landmarker against OpenCV Haar + LBF, on the six points both
provide (eye and mouth corners). Both receive exactly the same images.
Each model is compared with its own answer on the clean still image, moved by
the known transform. This measures robustness and temporal consistency, not
precision: precision needs hand annotations (evaluate_accuracy.py).

  detection   share of degraded or moving images where a face is found
  deviation   distance to the expected position, % of the eye distance
  jitter      frame-to-frame acceleration of that error on moving images
"""
import argparse
import csv
import glob
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from benchmark_synthetic import FPS, MOTIONS, SIZE, motion, open_mouth  # noqa: E402
from evaluate_accuracy import lbf_model  # noqa: E402
from evaluate_robustness import CONDITIONS, detect, rotate  # noqa: E402
from makeup.landmarks import EVAL_POINTS_MEDIAPIPE  # noqa: E402
from makeup.tracker import FaceTracker  # noqa: E402

NAMES = ("MediaPipe Face Landmarker", "Haar + LBF")


def moving_frames(base, reference, seed):
    """(kind, matrices, frames, displacement of the six points) of every synthetic motion."""
    for kind in MOTIONS:
        rng = np.random.default_rng(seed)
        matrices = motion(kind, rng)
        frames, shifts = [], []
        for i, m in enumerate(matrices):
            image, shift = base, np.zeros((len(EVAL_POINTS_MEDIAPIPE), 2))
            if kind == "talk":
                amount = 16 * max(0.0, np.sin(2 * np.pi * 1.8 * i / FPS)) ** 2
                image, moved = open_mouth(base, reference, amount)
                shift = (moved - reference)[EVAL_POINTS_MEDIAPIPE]
            frame = cv2.warpAffine(image, m, (SIZE, SIZE), borderMode=cv2.BORDER_REPLICATE)
            frame = frame * rng.uniform(0.95, 1.05) + rng.normal(0, 4, frame.shape)
            frames.append(np.clip(frame, 0, 255).astype(np.uint8))
            shifts.append(shift)
        yield kind, matrices, frames, shifts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+")
    parser.add_argument("--out", default=str(ROOT / "results" / "models.csv"))
    args = parser.parse_args()
    paths = [p for pattern in args.images for p in sorted(glob.glob(pattern))]
    if not paths:
        raise SystemExit("No image matches.")

    lbf = lbf_model()
    stats = {n: {"tried": 0, "found": 0, "deviation": [], "jitter": [], "ms": []} for n in NAMES}
    per_condition = {n: {c: [0, 0] for c in CONDITIONS if c != "clean"} for n in NAMES}

    def record(name, points, expected, eyes):
        stats[name]["tried"] += 1
        if points is None:
            return None
        stats[name]["found"] += 1
        error = (points - expected) / eyes * 100
        stats[name]["deviation"].append(float(np.linalg.norm(error, axis=1).mean()))
        return error

    for path in paths:
        base = cv2.resize(cv2.imread(path), (SIZE, SIZE))
        full = detect(base)
        if full is None:
            continue
        clean = {NAMES[0]: full[EVAL_POINTS_MEDIAPIPE], NAMES[1]: lbf(base)}
        if clean[NAMES[1]] is None:
            print("skipped, Haar finds no face on the clean image:", path)
            continue
        eyes = np.linalg.norm(clean[NAMES[0]][0] - clean[NAMES[0]][3])

        for condition, degrade in CONDITIONS.items():  # degraded still images
            if condition == "clean":
                continue
            if degrade is None:
                image, matrix = rotate(base)
            else:
                image, matrix = degrade(base, full), np.float32([[1, 0, 0], [0, 1, 0]])
            for name in NAMES:
                if name == NAMES[0]:
                    found = detect(image)
                    points = None if found is None else found[EVAL_POINTS_MEDIAPIPE]
                else:
                    points = lbf(image)
                expected = clean[name] @ matrix[:, :2].T + matrix[:, 2]
                per_condition[name][condition][0] += points is not None
                per_condition[name][condition][1] += 1
                record(name, points, expected, eyes)

        for _, matrices, frames, shifts in moving_frames(base, full, seed=1):  # motion
            for name in NAMES:
                tracker = FaceTracker("none") if name == NAMES[0] else None  # video mode, as in the app
                errors = []
                for i, (m, frame) in enumerate(zip(matrices, frames)):
                    start = time.perf_counter()
                    if tracker:
                        faces = tracker.process(frame, i * 1000 / FPS)
                        points = faces[0].raw[EVAL_POINTS_MEDIAPIPE] if faces else None
                    else:
                        points = lbf(frame)
                    stats[name]["ms"].append((time.perf_counter() - start) * 1000)
                    expected = (clean[name] + shifts[i]) @ m[:, :2].T + m[:, 2]
                    errors.append(record(name, points, expected, eyes))
                if tracker:
                    tracker.close()
                for a, b, c in zip(errors, errors[1:], errors[2:]):
                    if a is not None and b is not None and c is not None:
                        stats[name]["jitter"].append(float(np.linalg.norm(a - 2 * b + c, axis=1).mean()))

    if not stats[NAMES[0]]["tried"]:
        raise SystemExit("No usable image.")
    rows = []
    for name in NAMES:
        s = stats[name]
        row = {"model": name, "images": s["tried"], "detection_rate": s["found"] / s["tried"],
               "deviation_percent": float(np.mean(s["deviation"])), "jitter_percent": float(np.mean(s["jitter"])),
               "median_ms": float(np.median(s["ms"]))}
        row.update({f"found {c}": found / total for c, (found, total) in per_condition[name].items()})
        rows.append(row)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
