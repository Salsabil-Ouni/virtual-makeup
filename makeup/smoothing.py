"""Temporal filters applied to landmark coordinates."""
import numpy as np


class NoFilter:
    """Baseline: raw detector output."""

    def __call__(self, points, t):
        return points


class EMAFilter:
    """Exponential moving average with a fixed coefficient."""

    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self.state = None

    def __call__(self, points, t):
        if self.state is None:
            self.state = points.astype(np.float64)
        else:
            self.state = self.alpha * points + (1 - self.alpha) * self.state
        return self.state


class OneEuroFilter:
    """One Euro filter (Casiez et al., CHI 2012), vectorised over all points.

    The cutoff frequency rises with speed: strong smoothing when the face is
    still (less jitter), weak smoothing when it moves (less lag). Speed is
    measured in pixels divided by ``scale`` (the face size) so the behaviour
    does not depend on the distance to the camera.
    """

    def __init__(self, min_cutoff=1.2, beta=8.0, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, points, t):
        points = points.astype(np.float64)
        if self.x is None:
            self.x, self.dx, self.t = points, np.zeros_like(points), t
            return points
        dt = max(t - self.t, 1e-3)
        scale = max(np.ptp(points[:, 0]), 1.0)
        dx = (points - self.x) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1 - a_d) * self.dx
        speed = np.linalg.norm(self.dx, axis=1, keepdims=True) / scale
        a = self._alpha(self.min_cutoff + self.beta * speed, dt)
        self.x = a * points + (1 - a) * self.x
        self.t = t
        return self.x


FILTERS = {"none": NoFilter, "ema": EMAFilter, "one_euro": OneEuroFilter}
