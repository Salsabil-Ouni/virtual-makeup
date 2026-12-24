"""Apply a look to a video file. Example: python process_video.py in.mp4 out.mp4 --look Evening"""
import argparse

from makeup.looks import PRESETS
from makeup.smoothing import DEFAULT_FILTER, FILTERS
from studio.engine import export_video


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--look", choices=PRESETS, default="Evening")
    parser.add_argument("--filter", choices=FILTERS, default=DEFAULT_FILTER)
    parser.add_argument("--no-occlusion", action="store_true")
    args = parser.parse_args()
    try:
        frames = export_video(args.input, args.output, dict(PRESETS[args.look]), args.filter, not args.no_occlusion)
    except ValueError as error:
        raise SystemExit(str(error))
    print(f"{frames} frames written to {args.output}")


if __name__ == "__main__":
    main()
