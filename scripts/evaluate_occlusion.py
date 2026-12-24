"""How much makeup lands on an object in front of the face?

    python scripts/evaluate_occlusion.py "data/raw/test/*.mp4"
    python scripts/evaluate_occlusion.py faces/*.png --occluder hand.png

An object with a known outline is pasted over the mouth and one cheek, then the
evening look is rendered with and without occlusion handling. Because the
outline is known, the share of the object's pixels that receive makeup is
exact. A plain card is always tested; --occluder adds a second object, such as
a cut-out hand (PNG with transparency), which is harder.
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

from evaluate_robustness import detect, frames_of  # noqa: E402
from makeup.pipeline import MakeupPipeline  # noqa: E402


def card():
    """A dark blue card with rounded corners, BGRA."""
    sprite = np.zeros((220, 300, 4), np.uint8)
    cv2.rectangle(sprite, (0, 20), (299, 199), (110, 70, 40, 255), -1)
    cv2.rectangle(sprite, (20, 0), (279, 219), (110, 70, 40, 255), -1)
    for x, y in [(20, 20), (279, 20), (20, 199), (279, 199)]:
        cv2.circle(sprite, (x, y), 20, (110, 70, 40, 255), -1)
    return sprite


def paste(frame, sprite, centre, width):
    scale = width / sprite.shape[1]
    sprite = cv2.resize(sprite, None, fx=scale, fy=scale)
    h, w = sprite.shape[:2]
    matrix = np.float32([[1, 0, centre[0] - w / 2], [0, 1, centre[1] - h / 2]])
    layer = cv2.warpAffine(sprite, matrix, (frame.shape[1], frame.shape[0]))
    alpha = layer[..., 3:] / 255.0
    return (frame * (1 - alpha) + layer[..., :3] * alpha).astype(np.uint8), layer[..., 3] > 250


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--occluder", help="PNG with an alpha channel")
    parser.add_argument("--per-video", type=int, default=5)
    parser.add_argument("--out", default=str(ROOT / "results" / "occlusion.csv"))
    args = parser.parse_args()
    paths = [p for pattern in args.inputs for p in sorted(glob.glob(pattern))]
    if not paths:
        raise SystemExit("No file matches.")
    sprites = {"card": card()}
    if args.occluder:
        sprite = cv2.imread(args.occluder, cv2.IMREAD_UNCHANGED)
        if sprite is None or sprite.shape[2] != 4:
            raise SystemExit("The occluder must be a PNG with transparency.")
        sprites[Path(args.occluder).stem] = sprite

    rows = []
    for name, sprite in sprites.items():
        totals = {False: [0, 0], True: [0, 0]}  # object pixels painted, object pixels
        frames = 0
        for path in paths:
            for frame in frames_of(path, args.per_video):
                points = detect(frame)
                if points is None:
                    continue
                width = np.linalg.norm(points[454] - points[234])
                covered, mask = paste(frame, sprite, (points[61] + points[50]) / 2, width * 0.75)
                if detect(covered) is None:
                    continue  # nothing is drawn without a face
                frames += 1
                for enabled in (False, True):
                    pipeline = MakeupPipeline(look="Evening", occlusion=enabled, background=False)
                    output, _ = pipeline.process(covered, 0)
                    pipeline.close()
                    painted = np.abs(output.astype(int) - covered).sum(axis=2) > 15
                    totals[enabled][0] += int((painted & mask).sum())
                    totals[enabled][1] += int(mask.sum())
        if not frames:
            raise SystemExit("No face found with the object in place.")
        rows += [{"object": name, "occlusion_handling": "on" if enabled else "off", "frames": frames,
                  "object_pixels_painted_percent": 100 * painted / total}
                 for enabled, (painted, total) in totals.items()]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()
