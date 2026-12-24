"""Desktop interface. Run: python app.py"""
import ctypes
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox

import cv2
from PIL import Image, ImageTk

from makeup.effects import EFFECTS
from makeup.looks import EYESHADOW_SHADES, LIPSTICK_REDS, PRESETS
from makeup.pipeline import MakeupPipeline
from makeup.shades import analyse_skin
from makeup.smoothing import FILTERS
from makeup.theme import (BG, BORDER, CARD, FONT, MUTED, PINK_DARK, SCRIPT, TEXT, Card, Dot, PillButton,
                          Slider, Toggle, scale)

OUTPUT_DIR = Path(__file__).parent / "results" / "exports"
STABILISATION = {"none": "Off", "ema": "Simple", "one_euro": "Smart"}


def hex_colour(bgr):
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


class App:
    def __init__(self, root):
        self.root = root
        root.title("Virtual Makeup Assistant")
        self.pipeline = MakeupPipeline()
        self.capture = self.writer = self.frame = self.output = None
        self.faces = []
        self.is_camera = False
        self.paused = False
        self.fps = 0.0
        self.last_tick = self.start = time.monotonic()
        self.frame_index = 0
        self.source_fps = 30.0
        self.enabled, self.intensity, self.colour, self.swatch = {}, {}, {}, {}
        self.photo = None
        self._build()
        self.apply_preset("Natural")
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.loop()

    def _build(self):
        root = self.root
        root.configure(bg=BG)
        header = tk.Frame(root, bg=BG)
        header.pack(fill="x", pady=(4, 0))
        tk.Label(header, text="✿ ♡  Virtual Makeup Studio  ♡ ✿", bg=BG, fg=PINK_DARK,
                 font=(SCRIPT, 18, "bold")).pack()

        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=8, pady=8)
        left, right = tk.Frame(body, bg=BG), tk.Frame(body, bg=BG)
        left.pack(side="left", fill="y")
        right.pack(side="right", fill="y")
        main = tk.Frame(body, bg=BG)
        main.pack(side="left", fill="both", expand=True, padx=8)
        self._build_controls(left)
        self._build_effects(right)

        frame = tk.Frame(main, bg=CARD, highlightbackground=BORDER, highlightthickness=4)
        frame.pack(fill="both", expand=True)
        self.view = tk.Canvas(frame, bg=CARD, highlightthickness=0, width=scale(root, 560), height=scale(root, 420))
        self.view.pack(fill="both", expand=True, padx=6, pady=6)
        self.view.bind("<Configure>", lambda _: self._refresh())
        self.status = tk.Label(main, bg=BG, fg=TEXT, font=(FONT, 10), text="Hello, gorgeous ♡")
        self.status.pack(fill="x", pady=(4, 0))

    def _build_controls(self, parent):
        camera = Card(parent, "♡ Mirror, mirror")
        camera.pack(fill="x", pady=(0, 6))
        PillButton(camera.body, "✿ Start webcam", self.open_camera, primary=True).pack(pady=2)
        PillButton(camera.body, "Open a video", self.open_video).pack(pady=2)
        row = tk.Frame(camera.body, bg=CARD)
        row.pack()
        PillButton(row, "Pause / play", self.toggle_pause, width=93).pack(side="left", padx=(0, 4))
        PillButton(row, "Stop", self.stop, width=93).pack(side="left")
        PillButton(camera.body, "✨ Snapshot", self.snapshot).pack(pady=2)
        self.record_button = PillButton(camera.body, "● Record", self.toggle_record)
        self.record_button.pack(pady=2)

        looks = Card(parent, "✿ Looks")
        looks.pack(fill="x", pady=(0, 6))
        self.preset_buttons = {}
        for i, name in enumerate(PRESETS):
            button = PillButton(looks.body, name, lambda n=name: self.apply_preset(n), width=93)
            button.grid(row=i // 2, column=i % 2, padx=2, pady=2)
            self.preset_buttons[name] = button
        PillButton(looks.body, "♥ Pick one for me", self.recommend, primary=True).grid(
            row=2, column=0, columnspan=2, pady=(4, 0))

        options = Card(parent, "❀ Options")
        options.pack(fill="x")
        self.compare, self.mirror, self.points = tk.BooleanVar(), tk.BooleanVar(value=True), tk.BooleanVar()
        for i, (text, variable) in enumerate([("Before / after", self.compare), ("Mirror webcam", self.mirror),
                                              ("Show landmarks", self.points)]):
            tk.Label(options.body, text=text, bg=CARD, fg=TEXT, font=(FONT, 9)).grid(row=i, column=0, sticky="w")
            Toggle(options.body, variable, self._refresh).grid(row=i, column=1, sticky="e", pady=1)
        options.body.columnconfigure(0, weight=1)
        tk.Label(options.body, text="Stabilisation", bg=CARD, fg=MUTED, font=(FONT, 8)).grid(
            row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))
        self.filter = tk.StringVar(value="one_euro")
        chips = tk.Frame(options.body, bg=CARD)
        chips.grid(row=4, column=0, columnspan=2)
        for key in FILTERS:
            tk.Radiobutton(chips, text=STABILISATION[key], value=key, variable=self.filter, indicatoron=False,
                           bg=CARD, fg=TEXT, selectcolor=BORDER, activebackground=BORDER, relief="flat",
                           bd=0, padx=10, pady=2, font=(FONT, 9), cursor="hand2",
                           command=lambda: self.pipeline.tracker.set_filter(self.filter.get())).pack(side="left")

    def _build_effects(self, parent):
        card = Card(parent, "♡ My makeup bag")
        card.pack(fill="both", expand=True)
        palettes = {"lipstick": LIPSTICK_REDS, "eyeshadow": EYESHADOW_SHADES}
        for name in EFFECTS:
            box = tk.Frame(card.body, bg=CARD)
            box.pack(fill="x", pady=1)
            self.enabled[name] = tk.BooleanVar()
            self.intensity[name] = tk.DoubleVar(value=0.5)
            Toggle(box, self.enabled[name], self.update_look).grid(row=0, column=0)
            tk.Label(box, text=name.capitalize(), bg=CARD, fg=TEXT, font=(FONT, 10, "bold")).grid(
                row=0, column=1, sticky="w", padx=6)
            self.swatch[name] = Dot(box, "#ffffff", lambda n=name: self.pick_colour(n))
            self.swatch[name].grid(row=0, column=2, sticky="e")
            if name == "acne remover":
                self.swatch[name].grid_remove()  # has no colour
            box.columnconfigure(1, weight=1)
            Slider(box, self.intensity[name], self.update_look).grid(row=1, column=0, columnspan=3)
            if name in palettes:
                self._shade_row(box, name, palettes[name])

    def _shade_row(self, box, name, shades):
        palette = tk.Frame(box, bg=CARD)
        palette.grid(row=2, column=0, columnspan=3)
        columns = 8 if len(shades) <= 8 else 6
        for i, (label, colour) in enumerate(shades.items()):
            Dot(palette, hex_colour(colour), lambda c=colour, t=label: self.use_shade(name, c, t),
                size=26).grid(row=i // columns, column=i % columns)

    def use_shade(self, name, colour, label):
        self.colour[name] = colour
        self.enabled[name].set(True)
        self._paint_swatch(name)
        self.update_look()
        self.status.configure(text=f"{name.capitalize()}: {label} ♡")

    # --- look ---------------------------------------------------------------
    def apply_preset(self, name):
        for effect in EFFECTS:
            colour, intensity = PRESETS[name].get(effect, PRESETS["Evening"][effect])  # defaults for unused effects
            self.enabled[effect].set(effect in PRESETS[name])
            self.colour[effect] = colour
            self.intensity[effect].set(intensity)
            self._paint_swatch(effect)
        for key, button in self.preset_buttons.items():
            button.set_text(f"♥ {key}" if key == name else key)
        self.update_look()

    def _paint_swatch(self, name):
        self.swatch[name].set_colour(hex_colour(self.colour[name]))

    def pick_colour(self, name):
        rgb, _ = colorchooser.askcolor(color=hex_colour(self.colour[name]), title=name)
        if rgb:
            self.colour[name] = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
            self._paint_swatch(name)
            self.update_look()

    def update_look(self):
        self.pipeline.look = {n: (self.colour[n], self.intensity[n].get())
                              for n in self.colour if self.enabled[n].get()}

    def recommend(self):
        if not self.faces:
            return messagebox.showinfo("Recommendation", "No face is being tracked.")
        result = analyse_skin(self.frame, self.faces[0].points)
        if result and messagebox.askyesno(
                "Recommendation",
                f"Estimated skin tone: {result['tone']} (ITA {result['ita']:.0f} deg)\n"
                f"Suggested look: {result['look']}\n\nThe estimate depends on lighting. Apply it?"):
            self.apply_preset(result["look"])

    # --- source -------------------------------------------------------------
    def _open(self, source, is_camera):
        self.stop()
        capture = cv2.VideoCapture(source)
        if not capture.isOpened():
            return messagebox.showerror("Error", "Could not open the video source.")
        self.capture, self.is_camera, self.paused = capture, is_camera, False
        self.source_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_index = 0
        self.pipeline.tracker.set_filter(self.filter.get())

    def open_camera(self):
        self._open(0, True)

    def open_video(self):
        path = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")])
        if path:
            self._open(path, False)

    def toggle_pause(self):
        self.paused = not self.paused

    def stop(self):
        if self.writer is not None:
            self.writer.release()
            self.record_button.set_text("● Record")
        if self.capture is not None:
            self.capture.release()
        self.capture = self.writer = None

    def snapshot(self):
        if self.output is None:
            return
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUTPUT_DIR / f"snapshot_{time.strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imencode(".png", self.output)[1].tofile(path)
        self.status.configure(text=f"Saved {path}")

    def toggle_record(self):
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            self.record_button.set_text("● Record")
            return
        if self.output is None or self.capture is None:
            return
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUTPUT_DIR / f"recording_{time.strftime('%Y%m%d_%H%M%S')}.mp4"
        h, w = self.output.shape[:2]
        fps = max(self.fps, 5) if self.is_camera else self.source_fps
        self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        self.record_button.set_text("■ Stop recording")

    # --- main loop ----------------------------------------------------------
    def loop(self):
        delay = 15
        began = time.monotonic()
        if self.capture is not None and not self.paused:
            ok, frame = self.capture.read()
            if ok:
                if self.is_camera and self.mirror.get():
                    frame = cv2.flip(frame, 1)
                self.frame = frame
                self.frame_index += 1
                stamp = (began - self.start) * 1000
                self.pipeline.show_landmarks = self.points.get()
                self.output, self.faces = self.pipeline.process(frame, stamp)
                if self.compare.get():
                    half = frame.shape[1] // 2
                    self.output[:, :half] = frame[:, :half]
                    cv2.line(self.output, (half, 0), (half, frame.shape[0]), (255, 255, 255), 2)
                if self.writer is not None:
                    self.writer.write(self.output)
                self._show(self.output)
                now = time.monotonic()
                self.fps = 0.9 * self.fps + 0.1 / max(now - self.last_tick, 1e-3)
                self.last_tick = now
                recording = " | REC" if self.writer is not None else ""
                self.status.configure(text=f"{self.pipeline.status(self.faces)} | {self.fps:.0f} FPS{recording}")
                if not self.is_camera:
                    delay = max(1, int(1000 / self.source_fps - (time.monotonic() - began) * 1000))
                else:
                    delay = 1
            else:
                self.stop()
                self.status.configure(text="End of video")
        self.root.after(delay, self.loop)

    def _refresh(self):
        """Redraw the preview (new frame size, or the video is paused)."""
        if self.output is not None:
            self._show(self.output)
        else:
            self._welcome()

    def _welcome(self):
        w, h = self.view.winfo_width(), self.view.winfo_height()
        self.view.delete("all")
        self.view.create_text(w / 2, h / 2 - scale(self.root, 40), text="♡", fill=BORDER, font=(FONT, 64))
        self.view.create_text(w / 2, h / 2 + scale(self.root, 40), text="Start the webcam\nand let's get glowing ✨",
                              fill=PINK_DARK, font=(SCRIPT, 14), justify="center")

    def _show(self, frame):
        h, w = frame.shape[:2]
        width, height = max(self.view.winfo_width(), 2), max(self.view.winfo_height(), 2)
        scale_by = min(width / w, height / h)
        small = cv2.resize(frame, None, fx=scale_by, fy=scale_by)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB)))
        self.view.delete("all")
        self.view.create_image(width / 2, height / 2, image=self.photo)

    def quit(self):
        self.stop()
        self.pipeline.close()
        self.root.destroy()


def make_window():
    if sys.platform == "win32":
        ctypes.windll.shcore.SetProcessDpiAwareness(1)  # sharp text on scaled screens
    window = tk.Tk()
    if sys.platform == "win32":
        window.state("zoomed")
    return window


if __name__ == "__main__":
    window = make_window()
    App(window)
    window.mainloop()
