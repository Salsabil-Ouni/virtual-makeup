"""Click reference points on frames sampled from videos.

    python scripts/annotate.py data/raw/test/*.mp4 --per-video 10

Left click: add a point (in the order shown). Right click: undo.
Enter: save the frame. s: skip it. q: quit. Already annotated frames are kept.
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from makeup.landmarks import EVAL_POINT_NAMES  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+")
    parser.add_argument("--per-video", type=int, default=10)
    parser.add_argument("--out", default=str(ROOT / "data" / "annotations" / "points.json"))
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(out.read_text()) if out.exists() else {}
    clicks = []

    def on_mouse(event, x, y, *_):
        if event == cv2.EVENT_LBUTTONDOWN and len(clicks) < len(EVAL_POINT_NAMES):
            clicks.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN and clicks:
            clicks.pop()

    cv2.namedWindow("annotate")
    cv2.setMouseCallback("annotate", on_mouse)
    for path in [p for pattern in args.videos for p in sorted(glob.glob(pattern))]:
        capture = cv2.VideoCapture(path)
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        for index in np.linspace(0, max(total - 1, 0), args.per_video).astype(int):
            key = f"{Path(path).resolve().relative_to(ROOT).as_posix()}#{index}"
            if key in data:
                continue
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = capture.read()
            if not ok:
                continue
            scale = min(1.0, 900 / frame.shape[0])
            view = cv2.resize(frame, None, fx=scale, fy=scale)
            clicks.clear()
            while True:
                shown = view.copy()
                for point in clicks:
                    cv2.circle(shown, point, 2, (0, 255, 0), -1)
                prompt = EVAL_POINT_NAMES[len(clicks)] if len(clicks) < 6 else "Enter to save"
                cv2.putText(shown, prompt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
                cv2.imshow("annotate", shown)
                pressed = cv2.waitKey(20) & 0xFF
                if pressed == 13 and len(clicks) == 6:
                    data[key] = [[x / scale, y / scale] for x, y in clicks]
                    out.write_text(json.dumps(data, indent=1))
                    break
                if pressed == ord("s"):
                    break
                if pressed == ord("q"):
                    return
        capture.release()
    print(f"{len(data)} annotated frames in {out}")


if __name__ == "__main__":
    main()
