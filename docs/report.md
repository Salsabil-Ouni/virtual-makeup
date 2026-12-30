# Glow Studio, a virtual makeup assistant: technical documentation

Semester project 4, subject 5 (Landmark Tracking). Team: **Salsabil Ouni** and **Yakine Bannour**

The full numerical results are in `results/RESULTS.md`.

## 1. Problem and objectives
Trying makeup without applying it requires every effect to stay attached to the right area while the
face moves, talks and turns. The objectives, and how each one is checked:

| Objective | Check |
|---|---|
| Locate lips, eyes, eyebrows, cheeks and forehead precisely | NME on annotated frames |
| No visible jitter or lag | ground-truth benchmark, then filmed videos |
| Never paint a hand, hair or an object | test with an object of known outline |
| Run on a laptop, without Internet | time per stage |
| Go beyond displaying points | alerts, gestures, indicators, report, shade |

### 1.1 Features
- **Inputs**: webcam or video file (mp4, avi, mov, mkv, webm), up to two faces.
- **Makeup**: 11 adjustable effects (colour, strength, style), 4 looks, palettes, copying a look from a
  photo, foundation shade finder.
- **Tracking results on screen**: face points with a "detected face" label (on demand), before/after
  comparison, head pose, detection rate, covered share of the face, events.
- **Application logic**: alerts, hands-free gestures, session report as JSON and CSV.
- **Outputs**: photo, recording, full-resolution video export.

### 1.2 Test scenarios
| Scenario | Expected behaviour | Coverage so far |
|---|---|---|
| still face | makeup without jitter | filmed and measured (6.7) |
| head turned up to about 45° | effects stay in place, hidden side fades | not measured |
| tilting and nodding | effects follow without lag | not measured |
| from very close to about 1.5 m | effects keep their scale, distance alerts | not measured |
| talking, smiling, open mouth, blinking | teeth and eyes never painted | shown in the demonstration |
| hand in front of the face | hand not painted | demonstration; measured on a test image (6.3) |
| dark room | face still tracked, light alert | darkened images only (6.4) |
| glasses | frames spared as far as possible | shown in the demonstration |
| two people | two stable identifiers | shown in the demonstration |
| free use | overall behaviour | shown in the demonstration |

### 1.3 Technical feasibility
Everything runs in Python on a laptop without using a GPU (i7-11800H), and without a connection once
the models are downloaded (face points 4 MB, segmentation 16 MB; the LBF comparison model, 56 MB, is
only used for evaluation). No training is needed. The risks identified at the start were CPU speed
(6.6) and occlusions (6.3).

## 2. State of the art and choices

### 2.1 Facial landmark models
| Solution | Points | Principle | Strengths | Limits for this project |
|---|---|---|---|---|
| **MediaPipe Face Landmarker** (chosen) | 478 | network regressing a 3D mesh, attention on lips and eyes [1][2] | dense contours, cheeks and forehead covered, CPU, video mode, pose and expressions | also predicts hidden areas |
| dlib | 68 | ensemble of regression trees [3] | very fast, classic | no point on cheeks or forehead |
| OpenCV Haar + LBF | 68 | local binary features [4] | very light | mostly frontal detector |
| FAN (face-alignment) | 68 | hourglass networks [5] | robust to large poses | expensive without a GPU |

Makeup rendering needs dense closed contours (upper and lower lip, eyelids) and smooth areas (cheeks,
forehead): among these solutions only the dense mesh provides them. **Haar + LBF** is kept as a
measured baseline. **No fine-tuning**: the required points are already predicted, and we have neither
data annotated with 478 points nor a demonstrated need.

The measured comparison of the two solutions that run here is in 6.2.

### 2.2 Occlusions
The mesh is complete even when the face is hidden. We therefore add MediaPipe's multiclass selfie
segmentation (background, hair, body skin, **face skin**, clothes, other) [6]: makeup is only laid on
face skin (and around the eyes, lips and eyebrows).

### 2.3 Existing applications
Commercial products (ModiFace, Perfect Corp / YouCam) offer live try-on, shade finding and matte,
satin, gloss or shimmer finishes [7]. They are closed SDKs. Our project takes up these uses with
public models, and makes stability, occlusion handling and precision measurable.

## 3. Architecture
```mermaid
flowchart LR
  S[Webcam or video] --> L[Face Landmarker<br/>478 points, pose, expressions]
  L --> A[Face association<br/>stable identifiers]
  A --> F[Temporal filter]
  S --> G[Skin segmentation<br/>separate thread]
  G --> W[Mask moved<br/>with the face]
  F --> W
  F --> R[11 makeup effects]
  W --> R
  R --> E[Engine: display, gestures,<br/>alerts, export, report]
  E --> U[Local web interface]
```

| Module | Role |
|---|---|
| `makeup/tracker.py` | detection, tracking, nearest-centre association, head pose |
| `makeup/smoothing.py` | the 5 stabilisers |
| `makeup/segmentation.py` | asynchronous skin mask and its motion |
| `makeup/effects.py`, `render.py` | the effects and their composition |
| `makeup/insights.py` | alerts, gestures, indicators, report |
| `makeup/shades.py`, `transfer.py` | skin shade, copying a look |
| `studio/engine.py`, `server.py`, `static/` | application and interface |

## 4. Methods

### 4.0 The processing chain, step by step
| Step | What happens | Input and output |
|---|---|---|
| 1. Face detection | BlazeFace finds the face. In video mode it only runs again when the face is lost | image at 128×128, to a face region |
| 2. Landmark regression | a second network regresses all points at once; each index always denotes the same place on a face | face crop at 256×256, to 478 (x, y, z) points and a presence score |
| 3. Expressions and pose | a third network scores 52 blendshapes; the pose comes from the 4×4 face transform matrix | 146 points, to 52 scores in [0, 1] |
| 4. Temporal filtering | faces are matched to the previous ones by nearest centre, then filtered (4.1) | raw points, to stable points |
| 5. Segmentation | every pixel of a square crop (1.7 times the face) is classified | crop at 256×256, to 6 probabilities per pixel |
| 6. Skin mask | only the face skin probability p is kept: m = (p - 0.5) / 0.4, limited to [0, 1] | probability map, to a soft mask |
| 7. Mask motion | similarity transform p' = sRp + t fitted on 11 rigid points (least median of squares) | old mask, to a mask on the current frame |
| 8. Rendering | polygon mask from point indices, softened; blend in Lab space (4.4) | stable points and mask, to the final image |

The final image is original × (1 - m) + made-up × m. The landmarks say where an effect should be; the
segmentation says whether skin is actually visible there.

### 4.1 Temporal stabilisation
- **EMA**: exponential moving average, simple baseline.
- **One Euro** [8]: low-pass filter whose cutoff rises with speed (normalised by face size): strong
  smoothing when still, weak when moving.
- **Head and shape**: each frame is split into a similarity transform (position, size, angle) and a
  normalised shape, filtered separately. The shape changes slowly, the motion does not.
- **Optical flow**: points propagated by Lucas-Kanade [9] with a forward-backward check, fused with the
  detection; reset when they disagree.

Parameters are chosen on two tuning faces with exact ground truth: minimise jitter at rest without
letting the error of any type of motion exceed that of the raw points by more than 5%. Only "head and
shape" and optical flow meet this constraint (largest excess 3.5% and 0%); EMA and One Euro exceed it
by at least 25% whatever combination was tried, and the least bad one is kept. **Default filter: head
and shape**, which reduces jitter at rest from 0.44 to 0.17% (tuning faces), against 0.38% for optical
flow.

### 4.2 Association and tracking loss
MediaPipe tracks the face region between frames. In video mode it smooths the points itself **only
when a single face is allowed** [12]. We allow two: the points arrive raw and the smoothing is ours
(the built-in smoothing is compared in 6.1). Identifiers are assigned by nearest centre; a track is
removed after 5 frames without detection and its filter restarts.

### 4.3 Real-time occlusion
Segmentation (0.1 to 0.3 s on CPU depending on load) runs in a separate thread. The latest mask is
repositioned on the current frame with the similarity transform estimated on rigid points (eye
corners, nose, face edges). The mask therefore follows the head; an object that arrives is only taken
into account at the next segmentation. In export and evaluation, segmentation is synchronous.

### 4.4 Rendering
Softened polygon masks; blending in Lab space that moves chromaticity toward the shade and luminance
only partially, which keeps the texture; inside of the mouth and eyes excluded; matte and gloss
effects set by modulating luminance, grains fixed to the face (glitter, shimmer), tapered eyeliner
with its tip, built on the eyelid; highlighter as Gaussian gradients; the hidden side fades when the
head turns.

Lipstick is also adapted to the image: on a dim or greyish webcam, a shade painted at full saturation
looks stuck on and glowing. The saturation of skin and lips is measured; when it is low, the shade is
toned down (to 62% at most) and cooled. On a well-lit image nothing changes.

### 4.5 Blemish removal
Difference with a median-filtered image (redder or darker), small connected components, then
inpainting. The search is done in a copy of the face always aligned the same way (affine transform on
rigid points) and spots are remembered from frame to frame (moving average and double threshold). It
does not tell a pimple from a mole.

### 4.6 Skin shade and copying a look
Median Lab value of both cheeks; category from the ITA angle = arctan((L - 50) / b) [10]; 12 generic
shades ranked by CIEDE2000 distance [11]. Copying a look extracts the colour of the lips, eyelids and
cheeks from a photo; the photo is not saved.
The colour cast of the photo's lighting is first corrected using the whites of the eyes (without this,
a warm photo turned every lipstick orange). Eyeshadow is only kept if the eyelid colour differs from
that of a bare eyelid (threshold measured on the test faces): before, natural shading was taken for
makeup. Shadow and blush are adapted to the person's skin. Eyeliner is not read (it merges with lashes
and hair) and very subtle browns can be missed: the user switches them on and sets each colour and
strength next to the photo.
In the same way, choosing a ready-made look shows the settings of each of its effects (on/off, colour,
strength) and a slider for the overall strength.

### 4.7 Application logic
| Indicator or event | Rule |
|---|---|
| Alerts | head turned or tilted, too far, too close, dark image, face covered or lost |
| Blink, smile, wink | sustained expression scores, with a re-arm delay |
| Trajectory | nose position frame by frame, in the CSV report |
| Session report | detection, occlusion, counts, timed events (JSON, CSV) |

## 5. Data and privacy
No training: the data is used for tuning and evaluation.

- **Our videos**: two "still face" clips (30 s and 4 s, 1280×720, about 10 frames/s), filmed on the
  webcam with two people, dull image with a cold cast, test set. The consent of the people filmed is
  recorded with each clip (`consent.md`). A third clip, used to tune the lip rendering, is excluded
  from the measurements. Full protocol: `data_protocol.md`.
- **Annotations**: planned (6 points per frame, eye and mouth corners), not yet done.
- **Tuning and measurement faces**: fictitious people generated by StyleGAN, cut out of the
  illustration published by NVIDIA (<https://github.com/NVlabs/stylegan>, CC BY-NC 4.0 licence). Two
  faces are used for tuning, four others for measurement. Thumbnails of 256 px enlarged to 768 px,
  frontal and well lit: they do not represent the diversity of real poses and conditions, hence the
  evaluation on our videos.
- **Hand (occlusion)**: cut out of the sample image `woman_hands.jpg` distributed by Google with
  MediaPipe.
- These images are not redistributed: `python scripts/prepare_eval_images.py` rebuilds them.

Videos and annotations are not published. The server only listens locally.

## 6. Results
Measurements on four synthetic faces that were not used for tuning, i7-11800H processor.
To reproduce them:
```
python scripts/prepare_eval_images.py
python scripts/run_evaluation.py --faces "data/eval/test/*.png" --occluder data/eval/hand.png
```

### 6.1 Stabilisation, exact ground truth (% of the distance between the eyes)
| Method | Mean error | Mean jitter | Jitter at rest | Error in fast motion |
|---|---|---|---|---|
| no filter | 0.54 | 0.65 | 0.57 | 0.54 |
| EMA | 0.55 | 0.61 | 0.52 | 0.62 |
| One Euro | 0.55 | 0.56 | 0.27 | 0.59 |
| **head and shape (chosen)** | **0.51** | **0.39** | 0.24 | **0.49** |
| optical flow | 0.51 | 0.49 | 0.43 | 0.50 |
| built-in model smoothing | 0.90 | 0.54 | **0.02** | 1.49 |

![Jitter by type of motion](../results/figures/benchmark_jitter.png)

**Reading.** The chosen filter reduces mean jitter by 40% compared with the raw points, with a slightly
lower mean error. The built-in smoothing is almost motionless on a fixed face, but its error is nearly
three times larger in fast motion: makeup that "slides" behind the face. That is why we do not use it.

Protocol: a still image is moved by a known motion (still, slow, fast, shaking, zoom and tilt,
simulated speech) with sensor noise. **This test covers neither 3D rotation nor real expressions**: it
complements the evaluation on videos without replacing it.

### 6.2 Model comparison
Six common points (eye and mouth corners), 2,192 degraded or moving images, identical for both models.
Each model is compared with its own answer on the clean image.

| Model | Face found | Deviation (%) | Jitter (%) | ms / image |
|---|---|---|---|---|
| **MediaPipe Face Landmarker** | **100%** | **0.43** | **0.62** | **12** |
| Haar + LBF | 99.0% | 0.80 | 1.30 | 14 |

Haar + LBF finds no face at all in very low light and misses one in four when the lower face is
covered; MediaPipe finds them all. **This test measures robustness and consistency, not precision**: a
model can be consistently wrong. Precision (NME) needs hand-annotated frames and is not yet measured
(6.7).

### 6.3 Occlusion
An object of known outline is pasted over the mouth and one cheek; we count the share of its pixels
changed by the "Evening" look.

| Object | Without handling | With handling |
|---|---|---|
| plain card | 19.6% | 0.1% |
| hand | 12.0% | 3.4% |

The hand remains the hard case: its colour is that of skin, and near the cut edge of the collage it is
taken for the face. The segmentation confidence threshold (0.5 to 0.9) was chosen on the tuning faces:
a stricter threshold also removed legitimate makeup.

### 6.4 Robustness
| Condition | Face found | Point deviation (%) |
|---|---|---|
| low / very low light | 100% | 0.43 / 0.78 |
| overexposure | 100% | 1.14 |
| blur | 100% | 0.54 |
| sensor noise | 100% | 0.90 |
| low resolution | 100% | 0.27 |
| 20° rotation | 100% | 0.84 |
| lower face covered | 100% | 4.38 |

The deviation is measured against the points found on the undegraded image. The covered face is the
worst case: the points are guessed.

### 6.5 Copying a look
Each of the 26 shades is applied to 4 faces, then recovered from the made-up image: exact shade in
**31%** of cases, among the three closest in **50%** (chance: 4% and 12%). The extracted colour is
still influenced by the natural lip and by neighbouring shades: the feature gives a close colour, not a
product reference.

### 6.6 Speed (768 px images, face of about 470 px, lightly loaded laptop)
| Stage | Median |
|---|---|
| point tracking | 13 ms |
| makeup, Natural look | 33 ms |
| makeup, Evening look (all 11 effects) | 45 ms |
| segmentation (separate thread, outside the loop) | 116 ms |

In the application, on videos (preview limited to 960 px on the longest side, landscape or portrait):
**9 to 14 frames per second** depending on the look. A 30 frames per second video therefore plays in
slow motion in the preview; the export keeps the full resolution and the original speed. During our
demonstration (two people, screen recording running alongside), the display shows 3 to 4 frames per
second. This is the main limit for live use.

### 6.7 Stability and precision on our videos
Two "still face" clips (351 frames), one of the two faces tracked, detection: 100%.
Units: % of the distance between the eyes.

| Method | Jitter at rest | Mean jitter | Lag in motion |
|---|---|---|---|
| no filter | 0.98 | 2.37 | 0.00 |
| EMA | 0.90 | 2.25 | 0.45 |
| One Euro | 0.76 | 2.20 | 0.15 |
| **head and shape (chosen)** | **0.68** | **2.15** | 0.31 |
| optical flow | 0.72 | 2.20 | 0.16 |

On our real images, the chosen filter reduces jitter at rest by 30% compared with the raw points and
remains the best, as on the ground-truth benchmark (6.1). Without ground truth, jitter is measured by
the acceleration of the points and lag by their distance to the raw points.
**Precision (NME) is not measured**: it requires annotating frames by hand (`scripts/annotate.py` then
`scripts/evaluate_accuracy.py`).

### 6.8 Error analysis
| Observed case | Finding | Likely cause | Answer |
|---|---|---|---|
| "neon" lipstick on a dull webcam | skin almost grey (a = 5, b = 1 against 8 to 27 on the test faces) | shade painted as if under studio light | shade toned to the image (fixed) |
| copied look turning orange | photo with warm light | the cast is read as makeup | correction using the whites of the eyes; no effect with closed eyes or a strong filter |
| eyeliner and subtle shadow not copied | missing from the copied look | they merge with lashes and bare eyelid | switch on by hand |
| hand in front of the face | 3.4% of the hand pixels painted (test image) | colour close to skin | limit |
| lower face covered | 4.38% point deviation (test images) | points are guessed | "face covered" alert |
| noisy image (our clip) | no face found in 5 of 10 images with added noise | image already dark and grainy | film with more light |
| slowness with two people | 3 to 4 frames/s on screen | tracking and rendering in series on the CPU | limit (8) |

## 7. Difficulties and solutions
| Difficulty | Solution |
|---|---|
| Makeup painted on a hand | face skin segmentation |
| Segmentation too slow for every frame | separate thread and mask moved with the tracking |
| Forehead partly covered | contour raised, bounded by the segmentation |
| Strong smoothing creates lag | parameters chosen on ground truth, with an error constraint |
| Rigid benchmark favouring shape smoothing too much | a speech motion was added |
| First tuning done on points already smoothed by the model (a single face allowed) | benchmark aligned with the application, tuned again |
| Rendering too slow in the application (over 120 ms) | native OpenCV operations, constant-cost blur, 960 px preview |
| Highlighter as a stripe, too regular lashes | elliptical gradient, fixed random variation |
| Blemish remover flickering (44% of corrected pixels changed state at every frame) | search in a face-based frame, remembered spots: 10% |
| Eyeliner as a thick straight line | tapered contour built on the eyelid, with its tip |
| Portrait phone video: 101 ms per frame | preview limited on the longest side: 54 ms |
| Evaluation clips filmed at processing speed | makeup paused while filming: camera frame rate |

## 8. Limits and future work
- A fast hand gets painted during the short segmentation delay.
- Thin strands of hair, thick frames and extreme profiles remain difficult.
- 2D rendering: neither the relief nor the real shine of a product is simulated.
- Colours depend on the camera and the lighting; the shades are generic.
- Centre-based association can fail if two people cross.
- MediaPipe in Python on Windows does not use the GPU.
- 9 to 14 frames per second live: tracking and rendering run one after the other on the CPU; running
  them in parallel is the first improvement to make.
- Precision (NME) on our videos and several scenarios of table 1.2 remain to be measured.
- Future work: GPU or in-browser execution (MediaPipe Web), a faster segmentation model, the shade range
  of a real brand, a user study.

## 9. References
1. Grishchenko et al. *Attention Mesh: High-fidelity Face Mesh Prediction in Real-time*, 2020. <https://arxiv.org/abs/2006.10962>
2. Kartynnik et al. *Real-time Facial Surface Geometry from Monocular Video on Mobile GPUs*, 2019. <https://arxiv.org/abs/1907.06724>
3. Kazemi, Sullivan. *One Millisecond Face Alignment with an Ensemble of Regression Trees*, CVPR 2014.
4. Ren, Cao, Wei, Sun. *Face Alignment at 3000 FPS via Regressing Local Binary Features*, CVPR 2014.
5. Bulat, Tzimiropoulos. *How far are we from solving the 2D & 3D Face Alignment problem?*, ICCV 2017.
6. Google, *Image segmentation guide*. <https://ai.google.dev/edge/mediapipe/solutions/vision/image_segmenter>
7. Perfect Corp, *Makeup AR*. <https://www.perfectcorp.com/consumer/technologies/makeup-ar>
8. Casiez, Roussel, Vogel. *1€ Filter*, CHI 2012. <https://hal.science/hal-00670496>
9. Lucas, Kanade. *An Iterative Image Registration Technique with an Application to Stereo Vision*, IJCAI 1981.
10. Del Bino, Bernerd. *Variations in skin colour and the biological consequences of ultraviolet radiation exposure*, British Journal of Dermatology, 2013.
11. Sharma, Wu, Dalal. *The CIEDE2000 Color-Difference Formula*, Color Research & Application, 2005.
12. Google, *Face landmark detection guide*. <https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker>
