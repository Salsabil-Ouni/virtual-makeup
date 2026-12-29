# Data collection and evaluation protocol

## Rules
- Each person filmed signs `consent.md` before recording. No minors.
- Videos stay on the team's computers; they are not published on GitHub.
- Two separate sets: **dev** (tuning) and **test** (evaluation only). A test video is never used to
  adjust a parameter.

## Clips to film (10 to 15 s each)
In the application: **Settings** tab, "Film a test clip". The raw image is saved with a description
file (scenario, date, resolution, frames per second, computer).

| Scenario | Instruction | dev | test |
|---|---|---|---|
| still face | still, facing the camera | 1 | 2 |
| turn left and right | slow turn up to about 45° | 1 | 2 |
| tilt and nod | tilt then nod the head | 1 | 1 |
| move closer and farther | from very close to about 1.5 m | | 1 |
| talk and smile | talk, smile, open the mouth wide, blink | 1 | 2 |
| hand over face | move a hand over the mouth, eyes, cheeks | 1 | 2 |
| low light | dark room, a single light from the side | | 2 |
| glasses | wearing glasses | | 1 |
| two faces | two consenting people | | 1 |
| free movement | free use | | 2 |

Vary the people (skin tones), backgrounds and lighting.
Also keep **two clips never used** to rehearse the defense.

## Evaluation (from the project folder, environment activated, nothing else running)
```
python scripts/annotate.py "data/raw/test/*.mp4" --per-video 8
python scripts/run_evaluation.py --videos "data/raw/test/*.mp4"
```
Annotating means clicking 6 points per frame (eye corners then mouth corners), in the order shown.
Aim for about 100 frames.

**Annotation check.** The second member annotates at least 20 of the same frames, without consulting,
in another file; the evaluation then measures the gap between the two people:
```
python scripts/annotate.py "data/raw/test/*.mp4" --per-video 8 --out data/annotations/points_b.json
```

## Error analysis to write
For each observed failure (face lost, shifted makeup, makeup on an object, flickering): a screenshot,
the scenario, the likely cause and what could fix it.
