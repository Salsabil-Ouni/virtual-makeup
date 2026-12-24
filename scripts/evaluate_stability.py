"""Compare temporal filters on videos.

    python scripts/evaluate_stability.py data/raw/test/*.mp4

Landmarks are detected once per video, then each filter is applied to the same
raw sequence. Distances are in percent of the distance between the outer eye
corners. Without ground truth:
  jitter_still  mean frame-to-frame acceleration on the slowest 30% of frames
  lag_moving    mean distance to the raw points on the fastest 10% of frames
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

from makeup.looks import PRESETS  # noqa: E402
from makeup.render import apply_look  # noqa: E402
from makeup.smoothing import FILTERS  # noqa: E402
from makeup.tracker import FaceTracker  # noqa: E402


def detect(path):
    capture = cv2.VideoCapture(path)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = FaceTracker("none", max_faces=1)
    sequence, detect_ms, render_ms = [], [], []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        t = time.perf_counter()
        faces = tracker.process(frame, len(sequence) * 1000 / fps)
        detect_ms.append((time.perf_counter() - t) * 1000)
        sequence.append(faces[0].raw if faces else None)
        if faces:
            t = time.perf_counter()
            apply_look(frame, faces[0].raw, PRESETS["Evening"])
            render_ms.append((time.perf_counter() - t) * 1000)
    tracker.close()
    capture.release()
    return sequence, fps, detect_ms, render_ms


def segments(sequence, minimum=10):
    """Runs of consecutive frames with a face."""
    run = []
    for points in sequence + [None]:
        if points is None:
            if len(run) >= minimum:
                yield np.array(run)
            run = []
        else:
            run.append(points)


def measure(sequence, fps, name):
    speed, jitter, lag = [], [], []
    for raw in segments(sequence):
        smoother = FILTERS[name]()
        out = np.array([smoother(p, i / fps).copy() for i, p in enumerate(raw)])
        eyes = np.linalg.norm(raw[:, 33] - raw[:, 263], axis=1, keepdims=True)
        raw_speed = (np.linalg.norm(np.diff(raw, axis=0), axis=2) / eyes[1:]).mean(axis=1) * 100
        speed.extend(raw_speed[1:])
        jitter.extend((np.linalg.norm(np.diff(out, n=2, axis=0), axis=2) / eyes[2:]).mean(axis=1) * 100)
        lag.extend((np.linalg.norm(out - raw, axis=2) / eyes).mean(axis=1)[2:] * 100)
    if not speed:
        return None
    speed, jitter, lag = map(np.array, (speed, jitter, lag))
    return {"jitter_still": jitter[speed <= np.quantile(speed, 0.3)].mean(),
            "jitter_all": jitter.mean(),
            "lag_moving": lag[speed >= np.quantile(speed, 0.9)].mean()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--out", default=str(ROOT / "results" / "stability.csv"))
    args = parser.parse_args()
    paths = [p for pattern in args.videos for p in sorted(glob.glob(pattern))]
    if not paths:
        raise SystemExit("No video matches.")
    rows = []
    for path in paths:
        sequence, fps, detect_ms, render_ms = detect(path)
        if not sequence:
            print("unreadable:", path)
            continue
        common = {"video": Path(path).name, "frames": len(sequence),
                  "detection_rate": sum(p is not None for p in sequence) / len(sequence),
                  "detect_ms": float(np.median(detect_ms)),
                  "render_ms": float(np.median(render_ms)) if render_ms else float("nan")}
        for name in FILTERS:
            metrics = measure(sequence, fps, name)
            if metrics:
                rows.append({**common, "filter": name, **metrics})
    if not rows:
        raise SystemExit("No face tracked for 10 consecutive frames.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print("  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))


if __name__ == "__main__":
    main()
