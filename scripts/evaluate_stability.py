"""Compare the temporal filters on real videos (no ground truth).

    python scripts/evaluate_stability.py "data/raw/test/*.mp4"

Each video is processed once per filter. Distances are in percent of the
distance between the outer eye corners:
  jitter_still  frame-to-frame acceleration on the slowest 30% of frames
  lag_moving    distance to the raw detection on the fastest 10% of frames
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

from makeup.smoothing import FILTERS  # noqa: E402
from makeup.tracker import FaceTracker  # noqa: E402


def run(path):
    """Segments of consecutive frames: raw points and the output of each filter."""
    capture = cv2.VideoCapture(path)
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    tracker = FaceTracker("none")  # two faces, as in the application: no built-in smoothing
    segments, current, filters = [], [], {}
    frames = found = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        faces = tracker.process(frame, frames * 1000 / fps)
        t = frames / fps
        frames += 1
        if not faces:
            if current:
                segments.append(current)
            current = []
            continue
        if not current:  # filters restart after a loss, as in the application
            filters = {name: factory() for name, factory in FILTERS.items()}
        found += 1
        raw = faces[0].raw
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        current.append((raw, {name: np.array(f(raw, t, grey)) for name, f in filters.items()}))
    if current:
        segments.append(current)
    tracker.close()
    capture.release()
    return [s for s in segments if len(s) >= 10], frames, found


def measure(segments, name):
    speed, jitter, lag = [], [], []
    for segment in segments:
        raw = np.array([r for r, _ in segment])
        out = np.array([o[name] for _, o in segment])
        eyes = np.linalg.norm(raw[:, 33] - raw[:, 263], axis=1, keepdims=True)
        speed.extend((np.linalg.norm(np.diff(raw, axis=0), axis=2) / eyes[1:]).mean(axis=1)[1:] * 100)
        jitter.extend((np.linalg.norm(np.diff(out, n=2, axis=0), axis=2) / eyes[2:]).mean(axis=1) * 100)
        lag.extend((np.linalg.norm(out - raw, axis=2) / eyes).mean(axis=1)[2:] * 100)
    speed, jitter, lag = map(np.array, (speed, jitter, lag))
    return {"jitter_still": float(jitter[speed <= np.quantile(speed, 0.3)].mean()),
            "jitter_all": float(jitter.mean()),
            "lag_moving": float(lag[speed >= np.quantile(speed, 0.9)].mean())}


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
        segments, frames, found = run(path)
        if not segments:
            print("skipped, no face for 10 consecutive frames:", path)
            continue
        for name in FILTERS:
            rows.append({"video": Path(path).name, "frames": frames, "detection_rate": found / frames,
                         "filter": name, **measure(segments, name)})
    if not rows:
        raise SystemExit("No usable video.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{'filter':12s} jitter_still  jitter_all  lag_moving   (mean over {len(rows) // len(FILTERS)} videos)")
    for name in FILTERS:
        mine = [r for r in rows if r["filter"] == name]
        print(f"{name:12s} {np.mean([r['jitter_still'] for r in mine]):12.3f} "
              f"{np.mean([r['jitter_all'] for r in mine]):11.3f} {np.mean([r['lag_moving'] for r in mine]):11.3f}")


if __name__ == "__main__":
    main()
