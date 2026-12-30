"""Build the defense slides from the current results.

    python scripts/make_slides.py [output.pptx]

An existing file is never overwritten, so changes made by hand are not lost.

Run it again after each evaluation: tables and charts are read from results/.
Screenshots are read from data/screens/ (not versioned, they show real faces);
a slide keeps its text when a picture is missing.
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
RESULTS, SCREENS = ROOT / "results", ROOT / "data" / "screens"
INK, PINK, SOFT, WHITE, LILAC, PALE = (
    RGBColor(0x4A, 0x20, 0x38), RGBColor(0xC9, 0x3D, 0x7A), RGBColor(0xFF, 0xF3, 0xF8),
    RGBColor(0xFF, 0xFF, 0xFF), RGBColor(0x9D, 0x7B, 0xD8), RGBColor(0xF6, 0xB8, 0xD2))
FILTERS = {"none": "No filter", "ema": "EMA", "one_euro": "One Euro", "rigid_shape": "Head and shape (chosen)",
           "flow": "Optical flow", "built_in": "Built-in smoothing"}
CONDITIONS = {"clean": "Original", "low light": "Low light", "very low light": "Very low light",
              "overexposed": "Overexposed", "blur": "Blur", "sensor noise": "Sensor noise",
              "low resolution": "Low resolution", "rotated 20 deg": "Rotated 20°",
              "lower face covered": "Lower face covered"}


def read(name):
    path = RESULTS / name
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class Deck:
    def __init__(self):
        self.presentation = Presentation()
        self.presentation.slide_width, self.presentation.slide_height = Inches(13.333), Inches(7.5)

    def slide(self, title, subtitle=None):
        slide = self.presentation.slides.add_slide(self.presentation.slide_layouts[6])
        fill = slide.background.fill
        fill.solid()
        fill.fore_color.rgb = SOFT
        self.box(slide, 0.5, 0.35, 0.14, 0.75, fill=PINK)
        self.text(slide, title, 0.8, 0.28, 12, 0.7, size=30, colour=PINK, bold=True)
        if subtitle:
            self.text(slide, subtitle, 0.82, 0.92, 12, 0.5, size=15)
        return slide

    @staticmethod
    def text(slide, content, x, y, w, h, size=18, colour=INK, bold=False, align=None):
        frame = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h)).text_frame
        frame.word_wrap = True
        for i, line in enumerate(content if isinstance(content, list) else [content]):
            paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
            paragraph.text = line
            paragraph.space_after = Pt(10)
            paragraph.font.size, paragraph.font.bold = Pt(size), bold
            paragraph.font.color.rgb = colour
            if align is not None:
                paragraph.alignment = align

    def box(self, slide, x, y, w, h, label=None, fill=WHITE, line=None, size=14, colour=INK, bold=False):
        shape = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.fill.solid()
        shape.fill.fore_color.rgb = fill
        if line is None:
            shape.line.fill.background()
        else:
            shape.line.color.rgb = line
            shape.line.width = Pt(1.5)
        shape.shadow.inherit = False
        shape.adjustments[0] = min(0.5, 0.1 / min(w, h))  # the same small corner on every size
        if label:
            frame = shape.text_frame
            frame.word_wrap, frame.vertical_anchor = True, MSO_ANCHOR.MIDDLE
            frame.text = label
            for paragraph in frame.paragraphs:
                paragraph.alignment = PP_ALIGN.CENTER
                paragraph.font.size, paragraph.font.bold = Pt(size), bold
                paragraph.font.color.rgb = colour
        return shape

    def arrow(self, slide, x, y, w, h, point=MSO_SHAPE.RIGHT_ARROW):
        shape = slide.shapes.add_shape(point, Inches(x), Inches(y), Inches(w), Inches(h))
        shape.fill.solid()
        shape.fill.fore_color.rgb = PALE
        shape.line.fill.background()

    def cards(self, slide, items, x, y, w, h=1.05, gap=0.18, size=15):
        """A column of cards, each with a bold heading and one line."""
        for i, (head, body) in enumerate(items):
            top = y + i * (h + gap)
            self.box(slide, x, top, w, h)
            self.box(slide, x, top + 0.18, 0.08, h - 0.36, fill=PINK)
            self.text(slide, head, x + 0.2, top + 0.06, w - 0.3, 0.4, size=size + 1, colour=PINK, bold=True)
            self.text(slide, body, x + 0.2, top + 0.45, w - 0.3, h - 0.45, size=size - 2)

    def picture(self, slide, path, x, y, w, h, caption=None):
        """The picture, centred in the box without distortion, on a white frame."""
        path = Path(path)
        if not path.exists():
            return
        with Image.open(path) as image:
            ratio = image.width / image.height
        width, height = (w, w / ratio) if w / ratio <= h else (h * ratio, h)
        left, top = x + (w - width) / 2, y + (h - height) / 2
        self.box(slide, left - 0.07, top - 0.07, width + 0.14, height + 0.14, line=PALE)
        slide.shapes.add_picture(str(path), Inches(left), Inches(top), Inches(width), Inches(height))
        if caption:
            self.text(slide, caption, left, top + height + 0.08, width, 0.35, size=12, align=PP_ALIGN.CENTER)

    def table(self, slide, rows, x, y, w, size=14, height=0.42, widths=None):
        shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                                       Inches(height * len(rows)))
        if widths:
            for column, width in zip(shape.table.columns, widths):
                column.width = Inches(width)
        for r, row in enumerate(rows):
            for c, value in enumerate(row):
                cell = shape.table.cell(r, c)
                cell.text = str(value)
                cell.fill.solid()
                cell.fill.fore_color.rgb = PINK if r == 0 else WHITE
                cell.vertical_anchor = MSO_ANCHOR.MIDDLE
                font = cell.text_frame.paragraphs[0].font
                font.size, font.bold = Pt(size), r == 0
                font.color.rgb = WHITE if r == 0 else INK

    def chart(self, slide, title, categories, series, x, y, w, h, number="0.00", horizontal=False):
        data = CategoryChartData()
        data.categories = categories
        for name, values in series:
            data.add_series(name, values)
        kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
        self.box(slide, x, y, w, h)
        chart = slide.shapes.add_chart(kind, Inches(x + 0.1), Inches(y + 0.1), Inches(w - 0.2),
                                       Inches(h - 0.2), data).chart
        chart.has_title = True
        chart.chart_title.text_frame.text = title
        heading = chart.chart_title.text_frame.paragraphs[0].font
        heading.size, heading.bold, heading.color.rgb = Pt(14), True, INK
        chart.font.size, chart.font.color.rgb = Pt(11), INK
        chart.value_axis.has_major_gridlines = False
        chart.value_axis.visible = False
        if horizontal:
            chart.category_axis.reverse_order = True
        chart.has_legend = len(series) > 1
        if chart.has_legend:
            chart.legend.position, chart.legend.include_in_layout = XL_LEGEND_POSITION.BOTTOM, False
        plot = chart.plots[0]
        plot.gap_width = 60
        plot.has_data_labels = True
        plot.data_labels.number_format, plot.data_labels.number_format_is_linked = number, False
        plot.data_labels.font.size = Pt(11)
        for item, colour in zip(plot.series, (PINK, LILAC, PALE)):
            item.format.fill.solid()
            item.format.fill.fore_color.rgb = colour

    def takeaway(self, slide, content, y=6.55):
        self.box(slide, 0.8, y, 11.75, 0.62, content, fill=PINK, colour=WHITE, size=16, bold=True)


def mean(rows, name, key):
    return float(np.mean([float(r[key]) for r in rows if r["filter"] == name]))


def main():
    deck = Deck()

    s = deck.presentation.slides.add_slide(deck.presentation.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = SOFT
    deck.text(s, "Glow Studio", 0.7, 1.3, 5, 0.9, size=50, colour=PINK, bold=True)
    deck.text(s, "A virtual makeup assistant", 0.72, 2.35, 5, 0.5, size=24)
    deck.text(s, ["Semester project 4: Landmark Tracking", "5th year Computer Engineering, Data Science"],
              0.72, 3.4, 5, 1.1, size=16)
    deck.box(s, 0.75, 4.9, 4.6, 1.0, "Salsabil Ouni  and  Yakine Bannour", line=PALE, size=16, bold=True)
    deck.picture(s, SCREENS / "looks.png", 5.9, 1.2, 7.0, 5.0)

    s = deck.slide("The problem", "Trying makeup without applying it")
    deck.cards(s, [("Stay in place", "Effects follow the face when it moves, talks and turns"),
                   ("No jitter, no lag", "Points are stabilised over time"),
                   ("Respect the scene", "Hands, hair and objects are not painted"),
                   ("Private and local", "On a laptop, no image sent over the Internet")], 0.8, 1.65, 4.2)
    deck.picture(s, SCREENS / "compare.png", 5.4, 1.65, 7.4, 4.75, "Before / after slider in the application")

    s = deck.slide("Objectives and test scenarios")
    deck.table(s, [["Scenario", "Expected", "Coverage so far"],
                   ["Still face", "no jitter", "filmed and measured"],
                   ["Head turned, tilted, nodding", "effects stay in place", "not measured"],
                   ["Near to about 1.5 m", "scale kept, distance alerts", "not measured"],
                   ["Talking, smiling, blinking", "teeth and eyes not painted", "shown in the demo"],
                   ["Hand in front of the face", "hand not painted", "demo and test image"],
                   ["Dark room", "face still tracked, alert", "darkened images"],
                   ["Glasses", "frames spared", "shown in the demo"],
                   ["Two people", "two stable identifiers", "shown in the demo"],
                   ["Free use", "overall behaviour", "shown in the demo"]],
               0.8, 1.4, 11.75, 15, 0.46, (4.2, 4.15, 3.4))
    deck.takeaway(s, "Feasibility: Python on a laptop, CPU only, offline, no training needed", 6.3)

    s = deck.slide("State of the art", "Which landmark model can carry makeup?")
    deck.table(s, [["Solution", "Points", "Strength", "Limit for this project"],
                   ["MediaPipe Face Landmarker (chosen)", "478", "dense, CPU, video mode", "guesses hidden areas"],
                   ["dlib (regression trees)", "68", "light, classic", "nothing on cheeks or forehead"],
                   ["OpenCV Haar + LBF (baseline)", "68", "very light", "mostly frontal"],
                   ["FAN (face-alignment)", "68", "robust to poses", "slow without a GPU"]],
               0.8, 1.6, 11.75, 16, 0.6, (4.2, 1.1, 3.0, 3.45))
    deck.cards(s, [("Occlusion", "MediaPipe selfie segmentation keeps makeup on face skin only"),
                   ("Commercial apps", "ModiFace and YouCam are closed SDKs; we use public models and measure them")],
               0.8, 4.85, 11.75, 0.95, 0.15)

    s = deck.slide("478 tracked points", "Dense contours on lips, eyelids and brows; cheeks and forehead covered")
    deck.picture(s, SCREENS / "landmarks.png", 0.8, 1.55, 8.4, 5.5)
    deck.cards(s, [("Video mode", "The face region is followed from frame to frame"),
                   ("Stable identifiers", "Up to two faces, matched by nearest centre"),
                   ("Head pose", "Turn, nod and tilt, used to fade the hidden side"),
                   ("Expressions", "Blinks, smiles and winks")], 9.55, 1.55, 3.2, 1.2)

    s = deck.slide("Architecture", "Vision, application and web interface are separate layers")
    flow = ["Webcam or video", "Face Landmarker\n478 points, pose", "Face association\nstable identifiers",
            "Temporal filter\nhead and shape"]
    for i, label in enumerate(flow):
        deck.box(s, 0.8 + i * 3.08, 1.75, 2.5, 1.15, label, line=PINK, size=15, bold=True)
        if i < 3:
            deck.arrow(s, 3.38 + i * 3.08, 2.15, 0.42, 0.34)
    deck.arrow(s, 11.1, 3.05, 0.34, 0.5, point=MSO_SHAPE.DOWN_ARROW)
    deck.box(s, 9.0, 3.7, 3.55, 1.15, "11 makeup effects\nLab colour blending", line=PINK, size=15, bold=True)
    deck.box(s, 0.8, 3.7, 4.2, 1.15, "Skin segmentation\nseparate thread, 0.1 to 0.3 s", line=LILAC, size=15, bold=True)
    deck.arrow(s, 5.25, 4.1, 0.6, 0.34)
    deck.box(s, 6.1, 3.7, 2.3, 1.15, "Mask moved\nwith the face", line=LILAC, size=15, bold=True)
    deck.arrow(s, 8.5, 4.1, 0.42, 0.34)
    deck.arrow(s, 2.7, 3.05, 0.34, 0.5, point=MSO_SHAPE.DOWN_ARROW)
    deck.arrow(s, 10.6, 5.0, 0.34, 0.45, point=MSO_SHAPE.DOWN_ARROW)
    deck.box(s, 6.1, 5.55, 6.45, 0.85, "Engine: gestures, alerts, recording, export, report", line=PINK, size=15, bold=True)
    deck.arrow(s, 5.25, 5.82, 0.6, 0.34, point=MSO_SHAPE.LEFT_ARROW)
    deck.box(s, 0.8, 5.55, 4.2, 0.85, "Local web interface (127.0.0.1)", fill=PINK, colour=WHITE, size=15, bold=True)
    deck.text(s, "makeup/  vision      studio/  application and interface      scripts/  evaluations",
              0.8, 6.7, 11.75, 0.4, size=13, align=PP_ALIGN.CENTER)

    s = deck.slide("The application", "Live camera or video file, makeup panel, compliments")
    deck.picture(s, SCREENS / "home.png", 0.8, 1.55, 11.75, 5.65)

    s = deck.slide("Four ready-made looks", "Natural, Evening, Soft pink, Bronze: each one stays adjustable")
    deck.picture(s, SCREENS / "looks_grid.png", 0.8, 1.55, 11.75, 3.1)
    deck.picture(s, SCREENS / "looks.png", 0.8, 4.8, 5.5, 2.5)
    deck.cards(s, [("Adjust a look", "Each effect: on or off, colour, strength"),
                   ("Overall strength", "One slider fades the whole look")], 6.9, 4.8, 5.65, 1.05, 0.2)
    deck.text(s, "Fictitious faces generated with StyleGAN (NVIDIA, CC BY-NC 4.0)", 6.9, 7.1, 5.65, 0.3, size=10)

    s = deck.slide("Lips", "26 shades in named families, with matte, gloss and shimmer sliders")
    deck.picture(s, SCREENS / "lips.png", 0.8, 1.55, 11.75, 4.85)
    deck.takeaway(s, "Shades are toned to the image, so a dim webcam does not give a neon lip")

    s = deck.slide("Eyes", "Eyeshadow, glitter, eyeliner and lashes, each with its styles")
    deck.picture(s, SCREENS / "eyes.png", 0.8, 1.7, 5.75, 3.2, "Shadow: soft, smoky, halo")
    deck.picture(s, SCREENS / "lashes.png", 6.8, 1.7, 5.75, 3.2, "Eyeliner: winged, classic, bold")
    deck.cards(s, [("Built on the eyelid", "Tapered liner and lashes follow blinks and head turns")], 0.8, 5.6, 5.75)
    deck.cards(s, [("Stable grain", "Glitter is fixed to the face, so it does not flicker")], 6.8, 5.6, 5.75)

    s = deck.slide("Face", "Foundation, blemish removal, contour, blush and highlighter")
    deck.picture(s, SCREENS / "face.png", 0.8, 1.55, 11.75, 4.85)
    deck.takeaway(s, "Blemish spots are remembered in a face-based frame: flickering pixels fell from 44% to 10%")

    s = deck.slide("Magic: copy a look", "Read the colours of a photo, then tune them; also finds a foundation shade")
    deck.picture(s, SCREENS / "magic.png", 0.8, 1.6, 8.6, 4.7)
    rows = read("transfer.csv")
    if rows:
        deck.cards(s, [("Exact shade", f"{float(rows[0]['top1_accuracy']):.0%} of {rows[0]['trials']} trials "
                                       f"({rows[0]['shades']} shades)"),
                       ("Among the closest 3", f"{float(rows[0]['top3_accuracy']):.0%}"),
                       ("Honest limit", "A close colour, not a product reference")], 9.75, 1.6, 2.8, 1.35)

    s = deck.slide("Tracking results and application logic", "Head pose, detection rate, covered share, events, report")
    deck.picture(s, SCREENS / "insights.png", 0.8, 1.55, 8.6, 5.5)
    deck.cards(s, [("Alerts", "Pose, distance, light, face covered or lost"),
                   ("Hands-free", "Smile for a photo, wink to change look"),
                   ("Report", "JSON and CSV, position frame by frame"),
                   ("Export", "Video in full resolution")], 9.75, 1.55, 2.8, 1.2)

    rows = read("models.csv")
    if rows:
        s = deck.slide("Measured model comparison", f"{rows[0]['images']} identical images, 6 common points")
        names = ["MediaPipe" if "MediaPipe" in r["model"] else "Haar + LBF" for r in rows]
        deck.chart(s, "Deviation and jitter (%, lower is better)", names,
                   [("Deviation", [float(r["deviation_percent"]) for r in rows]),
                    ("Jitter", [float(r["jitter_percent"]) for r in rows])], 0.8, 1.6, 5.75, 4.6)
        deck.chart(s, "Face found in very low light", names,
                   [("Found", [float(r["found very low light"]) for r in rows])], 6.8, 1.6, 5.75, 4.6, "0%")
        deck.takeaway(s, "MediaPipe is more robust and more consistent (this is not a precision measure)")

    rows = read("synthetic_benchmark.csv")
    if rows:
        names = list(dict.fromkeys(r["filter"] for r in rows))
        s = deck.slide("Stabilisation, exact ground truth", "Generated faces, known motions; % of the eye distance")
        labels = [FILTERS.get(n, n) for n in names]
        deck.chart(s, "Mean jitter (lower is better)", labels,
                   [("Jitter", [mean(rows, n, "jitter") for n in names])], 0.8, 1.6, 5.75, 4.7, horizontal=True)
        fast = {r["filter"]: float(r["error"]) for r in rows if r["motion"] == "fast"}
        deck.chart(s, "Error in fast motion (lower is better)", labels,
                   [("Error", [fast[n] for n in names])], 6.8, 1.6, 5.75, 4.7, horizontal=True)
        deck.takeaway(s, "Head and shape: 40% less jitter than raw points and the lowest error in fast motion")

    rows = read("stability.csv")
    if rows:
        names = list(dict.fromkeys(r["filter"] for r in rows))
        s = deck.slide("Stabilisation on our own videos",
                       f"{len({r['video'] for r in rows})} webcam clips, still face; % of the eye distance")
        labels = [FILTERS.get(n, n) for n in names]
        deck.chart(s, "Jitter at rest", labels, [("Jitter", [mean(rows, n, "jitter_still") for n in names])],
                   0.8, 1.6, 5.75, 4.7, horizontal=True)
        deck.chart(s, "Lag in motion", labels, [("Lag", [mean(rows, n, "lag_moving") for n in names])],
                   6.8, 1.6, 5.75, 4.7, horizontal=True)
        deck.takeaway(s, "30% less jitter at rest with the chosen filter. Precision (NME) not yet measured")

    rows = read("occlusion.csv")
    if rows:
        s = deck.slide("Occlusion", "Without protection the makeup is painted on the object")
        deck.picture(s, SCREENS / "occlusion.png", 0.8, 1.55, 7.6, 4.3, "Fictitious face (StyleGAN, CC BY-NC 4.0)")
        value = {(r["object"], r["occlusion_handling"]): float(r["object_pixels_painted_percent"]) for r in rows}
        objects = list(dict.fromkeys(r["object"] for r in rows))
        deck.chart(s, "Object pixels painted (%)", [o.capitalize() for o in objects],
                   [("Protection off", [value[o, "off"] for o in objects]),
                    ("Protection on", [value[o, "on"] for o in objects])], 8.75, 1.55, 3.8, 4.3, "0.0")
        deck.takeaway(s, "The hand stays the hard case: its colour is that of skin")

    rows = read("robustness.csv")
    if rows:
        s = deck.slide("Robustness", "Degraded copies of test images; the face was found in every condition"
                       if all(float(r["detection_rate"]) == 1 for r in rows) else "Degraded copies of test images")
        kept = [r for r in rows if r["condition"] != "clean"]
        deck.chart(s, "Point deviation from the clean image (% of eye distance)",
                   [CONDITIONS.get(r["condition"], r["condition"]) for r in kept],
                   [("Deviation", [float(r["deviation_percent"]) for r in kept])], 0.8, 1.6, 11.75, 4.7,
                   horizontal=True)
        deck.takeaway(s, "A covered face is the worst case: hidden points are guessed, so an alert is raised")

    rows = read("speed.csv")
    if rows:
        wanted = {"tracking": "Point tracking", "look: Natural": "Makeup, Natural",
                  "look: Evening": "Makeup, Evening", "segmentation (background thread)": "Segmentation (own thread)"}
        kept = [r for r in rows if r["stage"] in wanted]
        s = deck.slide("Speed on a CPU", "i7-11800H, 768 px images")
        deck.chart(s, "Median time per stage (ms)", [wanted[r["stage"]] for r in kept],
                   [("ms", [float(r["median_ms"]) for r in kept])], 0.8, 1.6, 8.4, 4.7, "0", horizontal=True)
        deck.cards(s, [("In the application", "9 to 14 frames per second on videos"),
                       ("In our demo", "3 to 4: two faces and screen recording"),
                       ("Next step", "Run tracking and rendering in parallel")], 9.55, 1.6, 3.0, 1.4)

    s = deck.slide("Data and privacy")
    deck.cards(s, [("No training", "Data is only used for tuning and evaluation"),
                   ("Our videos", "Webcam clips, consent recorded, never published on GitHub"),
                   ("Tuning and test faces", "StyleGAN fictitious people: 2 to tune, 4 to measure"),
                   ("Annotations", "Manual 6-point annotation for NME is planned, not done yet")], 0.8, 1.4, 11.75, 1.05, 0.2)

    s = deck.slide("Difficulties and solutions")
    deck.table(s, [["Difficulty", "Solution"],
                   ["Makeup painted through a hand", "Face skin segmentation"],
                   ["Segmentation too slow for every frame", "Own thread, mask moved with the tracking"],
                   ["Strong smoothing creates lag", "Parameters tuned on ground truth with an error limit"],
                   ["Built-in smoothing lags in fast motion", "Our own filter on head and shape"],
                   ["Flickering blemish remover", "Spots remembered in a face-based frame"],
                   ["Neon lipstick on a dim webcam", "Shade toned to the image"],
                   ["Copied look turning orange", "Photo colour cast corrected with the eye whites"],
                   ["Rendering over 120 ms", "Native OpenCV operations and 960 px preview"]],
               0.8, 1.4, 11.75, 16, 0.55, (5.2, 6.55))

    s = deck.slide("Limits and future work")
    deck.text(s, "Limits", 0.8, 1.35, 5.5, 0.5, size=22, colour=PINK, bold=True)
    deck.text(s, "Future work", 6.8, 1.35, 5.5, 0.5, size=22, colour=PINK, bold=True)
    deck.cards(s, [("Fast hand", "Painted during the short segmentation delay"),
                   ("Hard cases", "Thin hair, thick frames, extreme profile"),
                   ("2D rendering", "No real relief or product shine"),
                   ("Measures missing", "NME and several scenarios")], 0.8, 1.95, 5.75, 1.05, 0.2)
    deck.cards(s, [("Faster", "GPU or in-browser execution, lighter segmentation"),
                   ("Parallel pipeline", "Tracking and rendering at the same time"),
                   ("Real products", "Shade range of a real brand"),
                   ("Users", "A user study")], 6.8, 1.95, 5.75, 1.05, 0.2)

    s = deck.slide("Demonstration", "Live webcam, then a video the application has never seen")
    deck.picture(s, SCREENS / "hand.png", 0.8, 1.6, 8.6, 4.8)
    deck.cards(s, [("Live", "Looks, shades, before / after"), ("Unseen video", "No change to the code"),
                   ("Your questions", "Thank you")], 9.75, 1.6, 2.8, 1.45)

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "livrables" / "presentation.pptx"
    if target.exists():
        raise SystemExit(f"{target} already exists: give another file name")
    target.parent.mkdir(parents=True, exist_ok=True)
    deck.presentation.save(target)
    print("written", target)


if __name__ == "__main__":
    main()
