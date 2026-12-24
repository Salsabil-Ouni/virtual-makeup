"""Apply a look to a video file. Example: python process_video.py in.mp4 out.mp4 --look Evening"""
import argparse

import cv2

from makeup.looks import PRESETS
from makeup.pipeline import MakeupPipeline
from makeup.smoothing import FILTERS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--look", choices=PRESETS, default="Evening")
    parser.add_argument("--filter", choices=FILTERS, default="one_euro")
    args = parser.parse_args()

    capture = cv2.VideoCapture(args.input)
    if not capture.isOpened():
        raise SystemExit(f"Cannot open {args.input}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    pipeline = MakeupPipeline(args.filter, args.look)
    writer, count, tracked = None, 0, 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        output, faces = pipeline.process(frame, count * 1000 / fps)
        if writer is None:
            h, w = frame.shape[:2]
            writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            if not writer.isOpened():
                raise SystemExit(f"Cannot write {args.output}")
        writer.write(output)
        count += 1
        tracked += bool(faces)
    capture.release()
    if writer:
        writer.release()
    pipeline.close()
    print(f"{count} frames, face tracked in {tracked}")


if __name__ == "__main__":
    main()
