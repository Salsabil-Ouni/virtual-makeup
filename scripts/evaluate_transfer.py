"""Can "copy a look" recover a lipstick shade that was really applied?

    python scripts/evaluate_transfer.py "path/to/faces/*.png"

Each palette shade is rendered on each face, the made-up image is given to the
colour extraction, and the palette shade closest (CIEDE2000) to the extracted
colour is compared with the one applied. Chance level: 1 / number of shades.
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
from makeup.looks import LIPSTICK_SHADES  # noqa: E402
from makeup.render import apply_look  # noqa: E402
from makeup.shades import bgr_to_lab, delta_e_2000  # noqa: E402
from makeup.transfer import look_from_face  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="+")
    parser.add_argument("--intensity", type=float, default=0.8)
    parser.add_argument("--out", default=str(ROOT / "results" / "transfer.csv"))
    args = parser.parse_args()
    paths = [p for pattern in args.inputs for p in sorted(glob.glob(pattern))]
    exact, near, differences = [], [], []
    names = list(LIPSTICK_SHADES)
    labs = [bgr_to_lab(LIPSTICK_SHADES[n]) for n in names]
    for path in paths:
        for frame in frames_of(path, 3):
            points = detect(frame)
            if points is None:
                continue
            for index, name in enumerate(names):
                made_up = frame.copy()
                apply_look(made_up, points, {"lipstick": (LIPSTICK_SHADES[name], args.intensity)})
                found = look_from_face(made_up, points)["lipstick"][0]
                distances = [delta_e_2000(bgr_to_lab(found), lab) for lab in labs]
                order = np.argsort(distances)
                exact.append(order[0] == index)
                near.append(index in order[:3])
                differences.append(distances[index])
    if not exact:
        raise SystemExit("No face found.")
    row = {"trials": len(exact), "shades": len(names), "intensity": args.intensity,
           "top1_accuracy": float(np.mean(exact)), "top3_accuracy": float(np.mean(near)),
           "mean_delta_e": float(np.mean(differences))}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    print(row)


if __name__ == "__main__":
    main()
