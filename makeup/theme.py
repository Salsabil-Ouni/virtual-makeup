"""Pink theme and the small rounded widgets used by the interface."""
import tkinter as tk

BG, CARD, BORDER = "#FFF0F5", "#FFFFFF", "#FFC9DB"
PINK, PINK_DARK, PINK_SOFT = "#F472A8", "#D94F87", "#FFE1EC"
TEXT, MUTED = "#6B2D48", "#B07A90"
FONT, SCRIPT = "Segoe UI", "Segoe Script"


def scale(widget, value):
    """Logical pixels to screen pixels."""
    return int(round(value * widget.winfo_fpixels("1i") / 96))


def rounded(canvas, x0, y0, x1, y1, radius, **style):
    r = max(0, min(radius, (x1 - x0) / 2, (y1 - y0) / 2))
    points = [x0 + r, y0, x1 - r, y0, x1, y0, x1, y0 + r, x1, y1 - r, x1, y1, x1 - r, y1,
              x0 + r, y1, x0, y1, x0, y1 - r, x0, y0 + r, x0, y0]
    return canvas.create_polygon(points, smooth=True, **style)


class Card(tk.Frame):
    """White panel with a thin pink border and a title. Add children to ``body``."""

    def __init__(self, parent, title):
        super().__init__(parent, bg=CARD, highlightbackground=BORDER, highlightcolor=BORDER, highlightthickness=2)
        tk.Label(self, text=title, bg=CARD, fg=PINK_DARK, font=(SCRIPT, 11, "bold")).pack(anchor="w", padx=10)
        self.body = tk.Frame(self, bg=CARD)
        self.body.pack(fill="both", expand=True, padx=10, pady=(0, 8))


class PillButton(tk.Canvas):
    def __init__(self, parent, text, command, width=190, height=30, primary=False):
        w, h = scale(parent, width), scale(parent, height)
        super().__init__(parent, width=w, height=h, bg=parent["bg"], highlightthickness=0, cursor="hand2")
        self.colours = (PINK, PINK_DARK) if primary else (PINK_SOFT, BORDER)
        self.shape = rounded(self, 1, 1, w - 1, h - 1, h / 2, fill=self.colours[0], outline="")
        self.label = self.create_text(w / 2, h / 2, text=text, fill="white" if primary else TEXT,
                                      font=(FONT, 9, "bold"))
        self.bind("<Enter>", lambda _: self.itemconfigure(self.shape, fill=self.colours[1]))
        self.bind("<Leave>", lambda _: self.itemconfigure(self.shape, fill=self.colours[0]))
        self.bind("<Button-1>", lambda _: command())

    def set_text(self, text):
        self.itemconfigure(self.label, text=text)


class Toggle(tk.Canvas):
    """On/off switch bound to a BooleanVar."""

    def __init__(self, parent, variable, command=None):
        self.w, self.h = scale(parent, 36), scale(parent, 20)
        super().__init__(parent, width=self.w, height=self.h, bg=parent["bg"], highlightthickness=0, cursor="hand2")
        self.variable, self.command = variable, command
        self.bind("<Button-1>", self._click)
        variable.trace_add("write", lambda *_: self._draw())
        self._draw()

    def _click(self, _):
        self.variable.set(not self.variable.get())
        if self.command:
            self.command()

    def _draw(self):
        self.delete("all")
        on = self.variable.get()
        rounded(self, 1, 1, self.w - 1, self.h - 1, self.h / 2, fill=PINK if on else "#E9DCE2", outline="")
        d = self.h - 6
        x = self.w - d - 3 if on else 3
        self.create_oval(x, 3, x + d, 3 + d, fill="white", outline="")


class Slider(tk.Canvas):
    """Value in [0, 1] with a heart as the handle."""

    def __init__(self, parent, variable, command, width=230):
        self.w, self.h = scale(parent, width), scale(parent, 18)
        super().__init__(parent, width=self.w, height=self.h, bg=parent["bg"], highlightthickness=0, cursor="hand2")
        self.variable, self.command = variable, command
        self.pad = self.h / 2
        self.bind("<Button-1>", self._move)
        self.bind("<B1-Motion>", self._move)
        variable.trace_add("write", lambda *_: self._draw())
        self._draw()

    def _move(self, event):
        self.variable.set(min(1.0, max(0.0, (event.x - self.pad) / (self.w - 2 * self.pad))))
        self.command()

    def _draw(self):
        self.delete("all")
        x = self.pad + self.variable.get() * (self.w - 2 * self.pad)
        y, t = self.h / 2, self.h * 0.14
        rounded(self, self.pad, y - t, self.w - self.pad, y + t, t, fill=PINK_SOFT, outline="")
        rounded(self, self.pad, y - t, max(x, self.pad + 2 * t), y + t, t, fill=PINK, outline="")
        self.create_text(x, y - 1, text="♥", fill=PINK_DARK, font=(FONT, 12))


class Dot(tk.Canvas):
    """Round colour swatch."""

    def __init__(self, parent, colour, command, size=22):
        d = scale(parent, size)
        super().__init__(parent, width=d, height=d, bg=parent["bg"], highlightthickness=0, cursor="hand2")
        self.oval = self.create_oval(2, 2, d - 3, d - 3, fill=colour, outline=BORDER, width=2)
        self.bind("<Button-1>", lambda _: command())

    def set_colour(self, colour):
        self.itemconfigure(self.oval, fill=colour)
