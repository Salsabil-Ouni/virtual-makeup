"""Time each stage of the pipeline on this computer.

    python scripts/evaluate_speed.py "data/raw/test/*.mp4"

Run it with nothing else busy, plugged into power. Frames are resized to the
width of the live preview, as in the application.
"""
import argparse
import csv
import glob
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluate_robustness import frames_of  # noqa: E402
from makeup.effects import EFFECTS  # noqa: E402
from makeup.looks import PRESETS  # noqa: E402
from makeup.render import apply_look  # noqa: E402
from makeup.segmentation import SkinSegmenter  # noqa: E402
from makeup.tracker import FaceTracker  # noqa: E402
from studio.engine import MAX_WIDTH  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--per-video", type=int, default=20)
    parser.add_argument("--out", default=str(ROOT / "results" / "speed.csv"))
    args = parser.parse_args()
    paths = [p for pattern in args.inputs for p in sorted(glob.glob(pattern))]
    if not paths:
        raise SystemExit("No file matches.")
    cv2.setNumThreads(1)
    tracker, segmenter = FaceTracker(), SkinSegmenter()
    times, widths, count = {}, [], 0

    def timed(name, function, *values):
        start = time.perf_counter()
        result = function(*values)
        times.setdefault(name, []).append((time.perf_counter() - start) * 1000)
        return result

    for path in paths:
        frames = list(frames_of(path, args.per_video))
        if len(frames) == 1:  # a still image: repeat it to get stable timings
            frames *= args.per_video
        for frame in frames:
            if frame.shape[1] > MAX_WIDTH:
                frame = cv2.resize(frame, None, fx=MAX_WIDTH / frame.shape[1], fy=MAX_WIDTH / frame.shape[1],
                                   interpolation=cv2.INTER_AREA)
            count += 1
            faces = timed("tracking", tracker.process, frame, count * 33)
            if not faces:
                continue
            points = faces[0].points
            widths.append(float(np.ptp(points[:, 0])))
            timed("segmentation (background thread)", segmenter, frame, points)
            for name in EFFECTS:
                colour, intensity = PRESETS["Evening"][name]
                timed(f"effect: {name}", apply_look, frame.copy(), points, {name: (colour, intensity)})
            for look in ("Natural", "Evening"):
                timed(f"look: {look}", apply_look, frame.copy(), points, PRESETS[look])
    tracker.close()
    rows = [{"stage": name, "median_ms": float(np.median(v)), "p90_ms": float(np.percentile(v, 90)),
             "samples": len(v), "face_width_px": round(float(np.median(widths))),
             "computer": platform.processor()} for name, v in times.items()]
    if not widths:
        raise SystemExit("No face found.")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['stage']:36s} median {row['median_ms']:7.1f} ms   p90 {row['p90_ms']:7.1f} ms")


if __name__ == "__main__":
    main()
