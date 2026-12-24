"""Local web server. Binds to 127.0.0.1 only: camera images never leave the PC."""
import uuid
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_from_directory
from werkzeug.exceptions import HTTPException

from makeup.effects import EFFECTS, OPTIONS, STYLES
from makeup.looks import EYESHADOW_SHADES, LIPSTICK_FAMILIES, PRESETS

from .engine import ROOT, SCENARIOS, to_hex

STATIC = Path(__file__).resolve().parent / "static"
UPLOADS = ROOT / "results" / "uploads"
VIDEO_TYPES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
LOCAL_HOSTS = {"127.0.0.1", "localhost"}


def create_app(studio, uploads=UPLOADS):
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = 600 * 1024 * 1024
    uploads = Path(uploads)
    app.json.sort_keys = False  # keep looks and styles in their declared order

    @app.before_request
    def only_local_page():
        # Refuse other host names (DNS rebinding) and cross-site requests: a
        # custom header cannot be added by a foreign page without permission.
        if request.host.rsplit(":", 1)[0] not in LOCAL_HOSTS:
            abort(403)
        if request.method == "POST" and request.headers.get("X-Studio") != "1":
            abort(403)

    @app.errorhandler(ValueError)
    def user_error(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(HTTPException)
    def http_error(error):
        return jsonify(error=error.description), error.code

    def body():
        return request.get_json(silent=True) or {}

    def done(**extra):
        return jsonify(ok=True, **extra)

    @app.get("/")
    def index():
        return send_from_directory(STATIC, "index.html")

    @app.get("/static/<path:name>")
    def static_files(name):
        return send_from_directory(STATIC, name)

    @app.get("/api/config")
    def config():
        palette = lambda shades: [{"name": n, "color": to_hex(c)} for n, c in shades.items()]
        return jsonify(effects=list(EFFECTS), styles=STYLES, options=OPTIONS, scenarios=SCENARIOS,
                       presets={n: [to_hex(e[0]) for k, e in look.items() if k != "acne remover"]
                                for n, look in PRESETS.items()},
                       palettes={"lipstick": [dict(shade, family=family) for family, shades in LIPSTICK_FAMILIES.items()
                                              for shade in palette(shades)],
                                 "eyeshadow": palette(EYESHADOW_SHADES)})

    @app.get("/api/state")
    def state():
        return jsonify(studio.status())

    @app.get("/api/frame")
    def frame():
        result = studio.jpeg(after=request.args.get("after", 0, int))
        if result is None:
            return Response(status=204)
        return Response(result[1], mimetype="image/jpeg",
                        headers={"X-Frame-Id": str(result[0]), "Cache-Control": "no-store"})

    @app.post("/api/camera")
    def camera():
        studio.start_camera()
        return done()

    @app.post("/api/video")
    def video():
        file = request.files.get("file")
        suffix = Path(file.filename or "").suffix.lower() if file else ""
        if suffix not in VIDEO_TYPES:
            raise ValueError("Choose a video file (mp4, avi, mov, mkv or webm).")
        uploads.mkdir(parents=True, exist_ok=True)
        path = uploads / f"{uuid.uuid4().hex}{suffix}"  # never the name sent by the browser
        file.save(path)
        studio.open_video(path)
        return done()

    @app.post("/api/stop")
    def stop():
        studio.stop()
        return done()

    @app.post("/api/pause")
    def pause():
        studio.toggle_pause()
        return done()

    @app.post("/api/preset")
    def preset():
        studio.set_preset(body().get("name"))
        return done()

    @app.post("/api/effect")
    def effect():
        data = body()
        name = data.pop("name", None)
        studio.set_effect(name, **{k: v for k, v in data.items() if k in ("on", "color", "intensity", "style", "options")})
        return done()

    @app.post("/api/clear")
    def clear():
        studio.clear_look()
        return done()

    @app.post("/api/settings")
    def settings():
        studio.set_settings(**{k: v for k, v in body().items()
                               if k in ("filter", "occlusion", "mirror", "landmarks", "gestures")})
        return done()

    @app.post("/api/snapshot")
    def snapshot():
        return done(file=studio.snapshot())

    @app.post("/api/record")
    def record():
        return done(recording=studio.toggle_record())

    @app.post("/api/sample")
    def sample():
        data = body()
        return done(sampling=studio.toggle_sample(data.get("scenario"), data.get("split", "test"),
                                                  data.get("consent") is True))

    @app.post("/api/reference")
    def reference():
        file = request.files.get("file")
        if not file:
            raise ValueError("Choose a photo.")
        return done(colours=studio.copy_look(file.read()))  # read in memory, never saved

    @app.get("/api/shade")
    def shade():
        return jsonify(studio.shade_match())

    @app.post("/api/export")
    def export():
        studio.start_export()
        return done()

    @app.get("/api/gallery")
    def gallery():
        return jsonify(studio.gallery())

    @app.get("/exports/<path:name>")
    def exports(name):
        return send_from_directory(studio.export_dir, name)

    @app.get("/api/report.json")
    def report_json():
        response = jsonify(studio.report())
        response.headers["Content-Disposition"] = "attachment; filename=session_report.json"
        return response

    @app.get("/api/report.csv")
    def report_csv():
        return Response(studio.report_csv(), mimetype="text/csv",
                        headers={"Content-Disposition": "attachment; filename=session_frames.csv"})

    return app
