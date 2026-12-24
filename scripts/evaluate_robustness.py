"""Detection under degraded conditions, on real videos or images.

    python scripts/evaluate_robustness.py "data/raw/test/*.mp4"

Each sampled frame is degraded (darker, brighter, blurred, noisy, smaller,
rotated, partly covered). For every condition the script reports how often the
face is still found and how far the landmarks move from those found on the
clean frame (percent of the distance between the outer eye corners).
"""
import argparse
import csv
import glob
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from makeup.tracker import FaceTracker  # noqa: E402

IMAGE_TYPES = {".png", ".jpg", ".jpeg"}
RNG = np.random.default_rng(5)


def rotate(frame, angle=20):
    h, w = frame.shape[:2]
    matrix = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
    return cv2.warpAffine(frame, matrix, (w, h), borderMode=cv2.BORDER_REPLICATE), matrix


def smaller(frame, factor=0.35):
    h, w = frame.shape[:2]
    small = cv2.resize(frame, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h))


def cover(frame, points):
    """Grey rectangle over the mouth and chin."""
    out = frame.copy()
    low, high = points.min(axis=0), points.max(axis=0)
    top = points[2][1]
    cv2.rectangle(out, (int(low[0]), int(top)), (int(high[0]), int(high[1])), (95, 100, 105), -1)
    return out


CONDITIONS = {
    "clean": lambda f, p: f,
    "low light": lambda f, p: (f * 0.25).astype(np.uint8),
    "very low light": lambda f, p: (f * 0.1).astype(np.uint8),
    "overexposed": lambda f, p: np.clip(f * 1.8 + 30, 0, 255).astype(np.uint8),
    "blur": lambda f, p: cv2.GaussianBlur(f, (0, 0), max(f.shape) / 250),
    "sensor noise": lambda f, p: np.clip(f + RNG.normal(0, 25, f.shape), 0, 255).astype(np.uint8),
    "low resolution": lambda f, p: smaller(f),
    "rotated 20 deg": None,  # handled below, the reference must rotate too
    "lower face covered": cover,
}


def detect(frame):
    tracker = FaceTracker("none", max_faces=1)  # fresh state: frames are independent
    faces = tracker.process(frame, 0)
    tracker.close()
    return faces[0].raw if faces else None


def frames_of(path, per_video):
    if Path(path).suffix.lower() in IMAGE_TYPES:
        yield cv2.imread(path)
        return
    capture = cv2.VideoCapture(path)
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    for index in np.linspace(0, max(total - 1, 0), per_video).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if ok:
            yield frame
    capture.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--per-video", type=int, default=10)
    parser.add_argument("--out", default=str(ROOT / "results" / "robustness.csv"))
    args = parser.parse_args()
    paths = [p for pattern in args.inputs for p in sorted(glob.glob(pattern))]
    if not paths:
        raise SystemExit("No file matches.")
    found = {name: 0 for name in CONDITIONS}
    errors = {name: [] for name in CONDITIONS}
    total = 0
    for path in paths:
        for frame in frames_of(path, args.per_video):
            reference = detect(frame)
            if reference is None:
                continue
            total += 1
            eyes = np.linalg.norm(reference[33] - reference[263])
            for name, degrade in CONDITIONS.items():
                if degrade is None:
                    image, matrix = rotate(frame)
                    expected = reference @ matrix[:, :2].T + matrix[:, 2]
                else:
                    image, expected = degrade(frame, reference), reference
                points = detect(image)
                if points is not None:
                    found[name] += 1
                    errors[name].append(np.linalg.norm(points - expected, axis=1).mean() / eyes * 100)
    if not total:
        raise SystemExit("No face found on any clean frame.")
    rows = [{"condition": name, "frames": total, "detection_rate": found[name] / total,
             "deviation_percent": float(np.mean(errors[name])) if errors[name] else float("nan")}
            for name in CONDITIONS]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['condition']:20s} found {row['detection_rate']:6.1%}   deviation {row['deviation_percent']:6.2f} %")


if __name__ == "__main__":
    main()
