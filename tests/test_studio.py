"""Engine and web server, driven with a synthetic video."""
import io
import json
import time

import cv2
import numpy as np
import pytest

from studio.engine import Studio, export_video, preview_size
from studio.server import create_app
from tests.synthetic import canonical_points, drawn_face

HEADERS = {"X-Studio": "1"}


@pytest.fixture(scope="module")
def video(tmp_path_factory):
    path = tmp_path_factory.mktemp("video") / "face.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 480))
    for i in range(45):
        writer.write(drawn_face(canonical_points() + (30 * np.sin(i / 8), 0)))
    writer.release()
    return path


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    folder = tmp_path_factory.mktemp("studio")
    studio = Studio(export_dir=folder / "exports", data_dir=folder / "raw", occlusion=False)
    yield create_app(studio, uploads=folder / "uploads").test_client()
    studio.close()


def test_other_sites_are_refused(client):
    assert client.post("/api/stop").status_code == 403  # no custom header
    assert client.get("/api/state", headers={"Host": "evil.example"}).status_code == 403


def test_page_and_configuration(client):
    assert b"Glow Studio" in client.get("/").data
    config = client.get("/api/config").get_json()
    assert "lipstick" in config["effects"] and config["palettes"]["lipstick"]


def test_bad_requests_get_a_message(client):
    for path, data in [("/api/preset", {"name": "nope"}), ("/api/effect", {"name": "lipstick", "style": "x"}),
                       ("/api/effect", {"name": "lipstick", "color": "red"}), ("/api/settings", {"filter": "x"}),
                       ("/api/export", {}), ("/api/snapshot", {}), ("/api/sample", {"consent": True})]:
        response = client.post(path, headers=HEADERS, json=data)
        assert response.status_code == 400 and response.get_json()["error"], path
    photo = {"file": (io.BytesIO(b"not an image"), "x.png")}
    assert client.post("/api/reference", headers=HEADERS, data=photo).status_code == 400
    wrong = {"file": (io.BytesIO(b"x"), "x.exe")}
    assert client.post("/api/video", headers=HEADERS, data=wrong).status_code == 400


def test_lipstick_settings(client):
    send = lambda options: client.post("/api/effect", headers=HEADERS, json={"name": "lipstick", "options": options})
    assert send({"gloss": 0.7, "liner": 2, "liner_colour": "#112233"}).status_code == 200
    options = client.get("/api/state").get_json()["look"]["lipstick"]["options"]
    assert options["gloss"] == 0.7 and options["liner"] == 1.0 and options["liner_colour"] == "#112233"
    assert send({"liner_colour": None}).status_code == 200
    assert send({"glitter": 1}).status_code == 400
    assert "lipstick" not in client.get("/api/config").get_json()["styles"]


def test_video_is_processed_and_controls_apply(client, video):
    upload = {"file": (io.BytesIO(video.read_bytes()), "face.mp4")}
    assert client.post("/api/video", headers=HEADERS, data=upload).status_code == 200
    time.sleep(0.8)
    frame = client.get("/api/frame?after=0")
    assert frame.status_code == 200
    assert cv2.imdecode(np.frombuffer(frame.data, np.uint8), 1).shape == (480, 1280, 3)  # before | after
    client.post("/api/pause", headers=HEADERS, json={})
    before = client.get("/api/frame?after=0").data
    client.post("/api/effect", headers=HEADERS, json={"name": "lipstick", "color": "#00FF00",
                                                      "intensity": 1, "on": True})
    assert client.get("/api/frame?after=0").data != before  # a paused frame is redrawn
    state = client.get("/api/state").get_json()
    assert state["insights"]["face"] and state["look"]["lipstick"]["color"] == "#00FF00"
    assert client.post("/api/snapshot", headers=HEADERS, json={}).get_json()["file"].endswith(".jpg")
    assert client.get("/api/gallery").get_json()
    assert client.get("/api/report.json").get_json()["frames"] > 0
    assert client.get("/api/report.csv").data.startswith(b"time,face")


def test_clip_is_filmed_untouched_at_its_real_rate(video, tmp_path):
    studio = Studio(export_dir=tmp_path / "exports", data_dir=tmp_path / "raw", occlusion=False)
    try:
        with studio.lock:  # a file stands in for the webcam
            studio._start(cv2.VideoCapture(str(video)), "camera", None)
        time.sleep(0.3)
        with studio.lock:
            studio.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            studio.toggle_sample("still face", "test", True)
        time.sleep(1.5)  # the file ends, which saves the clip
        clip = next((tmp_path / "raw" / "test").glob("*.mp4"))
        meta = json.loads(clip.with_suffix(".json").read_text(encoding="utf-8"))
        capture = cv2.VideoCapture(str(clip))
        ok, frame = capture.read()
        assert ok and frame.shape == (480, 640, 3) and meta["frames"] == 45
        assert abs(capture.get(cv2.CAP_PROP_FPS) - meta["fps"]) < 0.5
        capture.release()
    finally:
        studio.close()


def test_preview_is_limited_on_its_longest_side():
    assert preview_size(np.zeros((1920, 1080, 3), np.uint8)).shape[:2] == (960, 540)
    assert preview_size(np.zeros((720, 1280, 3), np.uint8)).shape[:2] == (540, 960)
    assert preview_size(np.zeros((480, 640, 3), np.uint8)).shape[:2] == (480, 640)


def test_full_quality_export(video, tmp_path):
    target = tmp_path / "out.mp4"
    assert export_video(video, target, {"lipstick": ((0, 0, 200), 0.8)}, occlusion=False) == 45
    assert target.stat().st_size > 1000
