# Glow Studio: Virtual Makeup Assistant

Semester project 4, subject 5 (Landmark Tracking), 5th year Computer Engineering, Data Science.

Virtual makeup on a webcam or video: 478 face points are tracked and stabilised over time, and the
effects stay in place while the head moves, talks and turns. Hands, hair and objects in front of the
face are not painted. Everything runs locally, on CPU.

## Features
**Makeup**: blemish removal, foundation, contour, blush, highlighter, eyebrows, eyeshadow (3 styles),
glitter, eyeliner (winged, classic, bold), mascara/lashes (3 styles), lipstick (26 shades; matte, gloss
and shimmer sliders). Palettes and free colours, adjustable strength, 4 looks.

**Compliments**: a kind word for each makeup added or changed, for each smile, then every 5 seconds
while a face is on screen (shown in the interface only, never on saved photos or videos). Can be
switched off in the settings.

**Tracking**: up to 2 faces with stable identifiers, 5 stabilisers to compare live (none, EMA, One
Euro, head and shape, optical flow), optional display of the points.

**Application logic**: framing, light and occlusion alerts; blinks, smiles and winks; hands-free mode
(smile for a photo, wink to change look); head pose; face position frame by frame (CSV); detection
rate; JSON/CSV report.

**Extras**: foundation shade finder (ITA and CIEDE2000), "copy a look" from a photo, before/after
comparison, photo, recording, full-quality export, filming of test clips with metadata.

## Installation (Python 3.11, Windows)
```
py -3.11 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_models.py
```

## Run
```
python app.py
```
The browser opens on `http://127.0.0.1:5000` (`--port` to change it). Without the interface:
```
python process_video.py input.mp4 output.mp4 --look Evening
```

## Tests
```
python -m pytest -q
```

## Reproduce the evaluations
Results in the repository (public images, rebuilt locally):
```
python scripts/prepare_eval_images.py
python scripts/run_evaluation.py --faces "data/eval/test/*.png" --occluder data/eval/hand.png
```
The filter parameters were tuned on the two other faces:
`python scripts/benchmark_synthetic.py --tune --faces "data/eval/tune/*.png"`.

Results on filmed videos (filming protocol: `docs/data_protocol.md`, videos in `data/raw/test/`):
```
python scripts/annotate.py "data/raw/test/*.mp4" --per-video 8
python scripts/run_evaluation.py --videos "data/raw/test/*.mp4"
```
The summary is written to `results/RESULTS.md`, the charts to `results/figures/`.

| Script | Measures |
|---|---|
| `evaluate_models.py` | MediaPipe against Haar + LBF without annotation: detection, consistency, time |
| `benchmark_synthetic.py` | error and jitter of each stabiliser, exact ground truth |
| `evaluate_stability.py` | jitter and lag on your videos |
| `evaluate_accuracy.py` | NME on annotated frames, against Haar + LBF |
| `evaluate_robustness.py` | light, blur, noise, resolution, rotation, occlusion |
| `evaluate_occlusion.py` | makeup wrongly laid on an object |
| `evaluate_transfer.py` | precision of "copy a look" |
| `evaluate_speed.py` | compute time per stage |

## Structure
| Path | Content |
|---|---|
| `makeup/` | vision: tracking, filters, segmentation, effects, gestures, shade, copying a look |
| `studio/engine.py` | application: video sources, recording, export, report |
| `studio/server.py`, `studio/static/` | local server and web interface |
| `scripts/` | models, annotation, evaluations, slides |
| `tests/` | tests on a synthetic face (MediaPipe canonical model, Apache 2.0) |
| `docs/` | report, protocol, consent, demonstration, defense |

## Privacy
The server only listens on `127.0.0.1` and refuses requests from other sites. No image leaves the
computer. Filmed videos and annotations are not published on GitHub.

## Models and licences
MediaPipe Face Landmarker and multiclass selfie segmentation (Google, Apache 2.0); LBF model
(comparison baseline, file published by GSOC2017/kurnianggoro for OpenCV); models are downloaded, not
versioned. Evaluation images: StyleGAN (NVIDIA, CC BY-NC 4.0) and a MediaPipe sample image (Google),
not redistributed.

## Contributions
| Member | Contributions |
|---|---|
| Salsabil Ouni | to complete |
| Yakine Bannour | to complete |
