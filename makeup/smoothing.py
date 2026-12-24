"""Temporal filters applied to landmark coordinates.

Every filter is called as ``filter(points, t, grey)`` with ``points`` an (N, 2)
array in pixels, ``t`` in seconds and ``grey`` the current frame (only the
optical-flow filter uses it).

Default parameters were selected with ``scripts/benchmark_synthetic.py --tune``
on two tuning faces, with two faces allowed (MediaPipe then does no smoothing of
its own). "rigid_shape" is the default: the only filter that removed most of the
trembling while staying within 5 % of the raw error for every motion type.
"""
import cv2
import numpy as np


class _OneEuro:
    """One Euro filter (Casiez et al., CHI 2012) for an array of values.

    The cutoff frequency rises with speed: strong smoothing at rest (less
    jitter), weak smoothing in motion (less lag). For 2-D points the speed is
    the norm of each row; ``scale`` converts it to a size-independent unit.
    """

    def __init__(self, min_cutoff, beta, d_cutoff=1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1.0 / (1.0 + 1.0 / (2 * np.pi * cutoff * dt))

    def __call__(self, x, t, scale=1.0):
        x = np.asarray(x, np.float64)
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        a_d = self._alpha(self.d_cutoff, dt)
        self.dx = a_d * (x - self.x) / dt + (1 - a_d) * self.dx
        speed = np.linalg.norm(self.dx, axis=-1, keepdims=True) if x.ndim == 2 else np.abs(self.dx)
        a = self._alpha(self.min_cutoff + self.beta * speed / scale, dt)
        self.x = a * x + (1 - a) * self.x
        self.t = t
        return self.x


class NoFilter:
    """Baseline: raw detector output."""

    def __call__(self, points, t, grey=None):
        return points


class EMAFilter:
    """Exponential moving average with a fixed coefficient."""

    def __init__(self, alpha=0.95):
        self.alpha = alpha
        self.state = None

    def __call__(self, points, t, grey=None):
        if self.state is None:
            self.state = points.astype(np.float64)
        else:
            self.state = self.alpha * points + (1 - self.alpha) * self.state
        return self.state


class OneEuroFilter:
    """One Euro filter applied independently to every landmark."""

    def __init__(self, min_cutoff=5.0, beta=250.0):
        self.filter = _OneEuro(min_cutoff, beta)

    def __call__(self, points, t, grey=None):
        return self.filter(points, t, max(np.ptp(points[:, 0]), 1.0))


class RigidShapeFilter:
    """Filter head motion and face deformation separately.

    Each frame is split into a similarity transform (position, size, in-plane
    angle) and the remaining normalised shape. The head can move fast while the
    shape of the face barely changes, so the shape is smoothed strongly and the
    transform lightly: less jitter without adding lag to head movements.
    """

    def __init__(self, motion_cutoff=1.5, motion_beta=1000.0, shape_cutoff=2.0, shape_beta=20.0):
        self.centre = _OneEuro(motion_cutoff, motion_beta)
        self.size = _OneEuro(motion_cutoff, motion_beta)
        self.angle = _OneEuro(motion_cutoff, motion_beta)
        self.shape = _OneEuro(shape_cutoff, shape_beta)
        self.previous_angle = None

    def __call__(self, points, t, grey=None):
        points = points.astype(np.float64)
        centre = points.mean(axis=0)
        offset = points - centre
        size = max(np.sqrt((offset ** 2).sum(axis=1).mean()), 1e-6)
        eye = points[263] - points[33]
        angle = np.arctan2(eye[1], eye[0])
        if self.previous_angle is not None:  # avoid a jump at +/- pi
            angle = self.previous_angle + (angle - self.previous_angle + np.pi) % (2 * np.pi) - np.pi
        self.previous_angle = angle
        c, s = np.cos(angle), np.sin(angle)
        shape = offset @ np.array([[c, -s], [s, c]]) / size

        centre_f = self.centre(centre, t, size)
        size_f = float(self.size(np.log(size), t))
        angle_f = float(self.angle(angle, t))
        shape_f = self.shape(shape, t)
        c, s = np.cos(angle_f), np.sin(angle_f)
        return shape_f @ np.array([[c, s], [-s, c]]) * np.exp(size_f) + centre_f


class FlowFusionFilter:
    """Fuse detection with Lucas-Kanade optical flow (classic point tracking).

    The previous output is propagated by optical flow and blended with the new
    detection. A forward-backward check rejects unreliable points, and a large
    disagreement resets the point to the detection so errors cannot accumulate.
    """

    def __init__(self, detection_weight=0.7, max_disagreement=0.015):
        self.weight, self.max_disagreement = detection_weight, max_disagreement
        self.grey = self.points = None
        self.options = dict(winSize=(21, 21), maxLevel=3,
                            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.01))

    def __call__(self, points, t, grey=None):
        output = points.astype(np.float64)
        if self.grey is not None and grey is not None and self.grey.shape == grey.shape:
            start = self.points.astype(np.float32).reshape(-1, 1, 2)
            forward, ok_f, _ = cv2.calcOpticalFlowPyrLK(self.grey, grey, start, None, **self.options)
            back, ok_b, _ = cv2.calcOpticalFlowPyrLK(grey, self.grey, forward, None, **self.options)
            predicted = forward.reshape(-1, 2)
            size = max(np.ptp(points[:, 0]), 1.0)
            reliable = ((ok_f.ravel() == 1) & (ok_b.ravel() == 1)
                        & (np.linalg.norm(back.reshape(-1, 2) - self.points, axis=1) < 1.0)
                        & (np.linalg.norm(predicted - points, axis=1) < self.max_disagreement * size))
            output[reliable] = self.weight * points[reliable] + (1 - self.weight) * predicted[reliable]
        self.grey, self.points = grey, output
        return output


FILTERS = {"none": NoFilter, "ema": EMAFilter, "one_euro": OneEuroFilter,
           "rigid_shape": RigidShapeFilter, "flow": FlowFusionFilter}
DEFAULT_FILTER = "rigid_shape"
