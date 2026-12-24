"""Download the pretrained models into models/."""
import urllib.request
from pathlib import Path

MODELS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "selfie_multiclass.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
    # Baseline for the model comparison only (OpenCV LBF, 68 points).
    "lbfmodel.yaml": "https://raw.githubusercontent.com/kurnianggoro/GSOC2017/master/data/lbfmodel.yaml",
}

if __name__ == "__main__":
    folder = Path(__file__).resolve().parent.parent / "models"
    folder.mkdir(exist_ok=True)
    for name, url in MODELS.items():
        target = folder / name
        if target.exists():
            print("present", name)
            continue
        print("downloading", name)
        urllib.request.urlretrieve(url, target.with_suffix(".part"))
        target.with_suffix(".part").replace(target)
