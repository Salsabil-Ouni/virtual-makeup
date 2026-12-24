"""Start the studio and open it in the browser. Run: python app.py"""
import argparse
import logging
import threading
import webbrowser

from studio.engine import Studio
from studio.server import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    studio = Studio()
    app = create_app(studio)
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    address = f"http://127.0.0.1:{args.port}"
    print(f"Glow Studio is running at {address}  (Ctrl+C to quit)")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, [address]).start()
    try:
        app.run(host="127.0.0.1", port=args.port, threaded=True, use_reloader=False)
    finally:
        studio.close()


if __name__ == "__main__":
    main()
