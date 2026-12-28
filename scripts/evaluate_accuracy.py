"""Compare MediaPipe Face Landmarker with OpenCV Haar + LBF on annotated frames.

    python scripts/evaluate_accuracy.py

NME is the mean point error divided by the distance between outer eye corners.

If a second person annotated some of the same frames (annotate.py --out
data/annotations/points_b.json), the gap between the two annotators is also
measured: an NME cannot be trusted below it.
"""
import csv
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from makeup.landmarks import EVAL_POINTS_68, EVAL_POINTS_MEDIAPIPE  # noqa: E402
from makeup.tracker import FaceTracker  # noqa: E402


def mediapipe_model():
    def predict(frame):
        tracker = FaceTracker("none", max_faces=1)  # fresh state: frames are independent
        faces = tracker.process(frame, 0)
        tracker.close()
        return faces[0].raw[EVAL_POINTS_MEDIAPIPE] if faces else None
    return predict


def lbf_model():
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    facemark = cv2.face.createFacemarkLBF()
    facemark.loadModel(str(ROOT / "models" / "lbfmodel.yaml"))

    def predict(frame):
        grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        boxes = cascade.detectMultiScale(grey, 1.1, 5, minSize=(80, 80))
        if len(boxes) == 0:
            return None
        largest = max(boxes, key=lambda b: b[2] * b[3])
        ok, shapes = facemark.fit(grey, np.array([largest]))
        return np.asarray(shapes[0]).reshape(-1, 2)[EVAL_POINTS_68] if ok else None
    return predict


def annotator_gap(first, second):
    """Mean distance between two annotators, on the frames both annotated."""
    gaps = []
    for key in sorted(set(first) & set(second)):
        a, b = np.array(first[key]), np.array(second[key])
        gaps.append(np.linalg.norm(a - b, axis=1).mean() / np.linalg.norm(a[0] - a[3]) * 100)
    return len(gaps), float(np.mean(gaps)) if gaps else float("nan")


def main():
    annotations = json.loads((ROOT / "data" / "annotations" / "points.json").read_text())
    rows = []
    for name, predict in [("MediaPipe Face Landmarker", mediapipe_model()), ("Haar + LBF", lbf_model())]:
        errors, times, missed = [], [], 0
        for key, truth in annotations.items():
            path, index = key.rsplit("#", 1)
            capture = cv2.VideoCapture(str(ROOT / path))
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            capture.release()
            if not ok:
                raise SystemExit(f"Cannot read {key}")
            start = time.perf_counter()
            found = predict(frame)
            times.append((time.perf_counter() - start) * 1000)
            if found is None:
                missed += 1
                continue
            truth = np.array(truth)
            errors.append(np.linalg.norm(found - truth, axis=1).mean() / np.linalg.norm(truth[0] - truth[3]) * 100)
        rows.append({"model": name, "frames": len(annotations), "missed": missed,
                     "nme_percent": np.mean(errors) if errors else float("nan"),
                     "nme_p90_percent": np.percentile(errors, 90) if errors else float("nan"),
                     "median_ms": np.median(times)})
    out = ROOT / "results" / "accuracy.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
    other = ROOT / "data" / "annotations" / "points_b.json"
    if other.exists():
        frames, gap = annotator_gap(annotations, json.loads(other.read_text()))
        if frames:
            (out.parent / "annotators.csv").write_text(f"frames,gap_percent\n{frames},{gap}\n", encoding="utf-8")
            print(f"gap between annotators: {gap:.2f} % over {frames} frames")


if __name__ == "__main__":
    main()
