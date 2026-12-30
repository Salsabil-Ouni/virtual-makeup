# Defense preparation: likely questions

Both members must be able to answer every question and open the matching file.

## Model choice
**Why MediaPipe Face Landmarker?** 478 points, dense contours of lips, eyelids and eyebrows, runs on
CPU, video mode, provides head pose and expressions. A 68-point detector has nothing on the cheeks or
forehead. (`makeup/tracker.py`)

**Why no fine-tuning?** The pretrained model provides the points we need; we have neither data
annotated with 478 points nor a demonstrated need. The measured comparison justifies the choice.
(specification, 4.2)

**What is Haar + LBF for?** A classic baseline to measure what the chosen model brings: on the same
images it loses every face in very low light and jitters twice as much.
(`scripts/evaluate_models.py`, report 6.2)

**Does this comparison prove MediaPipe is more precise?** No: without annotation each model is compared
with itself. It shows robustness and consistency; precision comes from NME on annotated frames.

**Why a second model (segmentation)?** Face points are predicted even when the face is hidden: without
segmentation, lipstick is painted on the hand. (`makeup/segmentation.py`)

## How the vision part works
**What are the two steps of landmark detection?** A small detector (BlazeFace, 128x128 input) finds the
face; the crop, at 256x256, goes to a network that regresses 478 points at once (x, y, z).

**Detection, regression, segmentation: what is the difference?** Detection gives a box, landmark
regression gives coordinates of fixed points, semantic segmentation gives a class for every pixel.

**What does the segmentation network output?** Six probability maps (background, hair, body skin, face
skin, clothes, accessories). We keep face skin and ramp it between 0.5 and 0.9.

**How is a slow mask kept on a moving face?** A similarity transform (scale, rotation, shift) is fitted
between 11 rigid points then and now (`cv2.estimateAffinePartial2D`, least median of squares) and the
mask is warped with it.

**Why the Lab colour space?** It separates lightness from colour, so we can change the colour of the
lips while keeping their light and shadow, which is their texture.

**How is a polygon turned into lipstick?** Fill the lip contour from point indices, subtract the mouth
opening, blur the edge, then add mask x strength x (shade - average lip colour) to each pixel.

**Did you train any model?** No. All networks are Google's pretrained MediaPipe models; our work is the
tracking over time, the occlusion handling, the rendering, the application and the evaluation.

## Temporal tracking
**What is "tracking" here?** MediaPipe tracks the face region from one frame to the next; we associate
faces by nearest centre (stable identifier), filter the points over time, and move the skin mask with
the motion estimated between two segmentations.

**Explain the One Euro filter.** A low-pass filter whose cutoff frequency rises with speed:
`cutoff = min_cutoff + beta * speed`. Still: strong smoothing. Moving: weak smoothing, so little lag.
(`makeup/smoothing.py`)

**And "head and shape"?** Each frame is split into a similarity transform (position, size, angle) and a
normalised shape. The shape changes little, so it is smoothed strongly; the motion is smoothed little.

**And optical flow?** Lucas-Kanade propagates the previous points; forward-backward check; fusion with
the detection; reset when the disagreement is large (avoids drift).

**MediaPipe already smooths the points, why add a filter?** Only when a single face is allowed; we
allow two. And its smoothing, when measured, gives an error nearly three times larger in fast motion
(1.49% against 0.49%). (report, 6.1)

**How did you choose the parameters?** On two tuning faces with exact ground truth: minimise jitter at
rest without the error of any motion exceeding that of the raw detector by more than 5%. Results on
four other faces. (`scripts/benchmark_synthetic.py`)

## Rendering
**How does the makeup stay realistic?** Blending in Lab space: chromaticity is moved toward the shade,
luminance only halfway, so the texture remains. (`_blend`)

**Why does the blemish remover not flicker?** A spot close to the threshold was detected every other
frame. The face is brought into a fixed frame by an affine transform, each pixel's score is averaged
over time, with one threshold to appear and a lower one to disappear. (`acne_remover`)

**How do you avoid painting teeth?** The inner lip polygon is subtracted.

**Turned head?** The ratio of nose-to-edge distances fades the hidden side. (`side_visibility`)

**Segmentation takes 100 to 300 ms, how is this real time?** It runs in a separate thread; its latest
mask is moved by a similarity transform estimated on rigid points. Limit: an arriving hand is only
taken into account after that delay.

## Application
**Application logic?** Alerts (pose, distance, light, occlusion), events (blink, smile, wink, face
lost), hands-free mode, trajectory (CSV report), jitter indicator, session report, shade finding,
copying a look. (`makeup/insights.py`, `shades.py`, `transfer.py`)

**How does shade finding work?** Median Lab of the cheeks, ITA angle for the category, CIEDE2000
distance to 12 generic shades. Sensitive to lighting and white balance.

## Evaluation
**NME?** Mean point error divided by the distance between the outer eye corners.

**What does the synthetic benchmark measure, and what not?** The exact error for in-plane motion and a
simplified mouth motion. Neither 3D rotation nor real expressions: hence the extra evaluation on our
videos.

## Architecture and privacy
**Why a web interface in Python?** A modern interface, Python code split into three layers: `makeup/`
(vision), `studio/engine.py` (application), `studio/server.py` (web). The server only listens on
127.0.0.1 and refuses requests from other sites; no image leaves the computer.

## Limits to mention yourself
Very fast occlusion, thin strands, coloured light, thick glasses, extreme profile, several faces
crossing, CPU speed.

## Contributions
Each member prepares five sentences on what they did themselves (supported by the Git history).
