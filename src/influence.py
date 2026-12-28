"""Image influence (0.1-10): how much of the input image survives img2img. Pure Python.

An influence value maps, through a per-family curve, to the share of noise the run starts
from: ``sigma / (1 + sigma)``, which means the same thing for every sampler and model type.
Every requested step then runs from that level (SPEC §7).

- Flow matching (Z-Image) gets custom sigmas.
- The SD samplers don't all accept custom sigmas, so the backend cuts the training schedule off
  at the wanted level instead: every sampler then starts there, at any step count.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from functools import lru_cache

MIN_INFLUENCE, MAX_INFLUENCE = 0.1, 10.0
# A one-step SD schedule (linspace timesteps) is always almost noise-free.
MIN_SD_STEPS = 2

# (upper bound, label); the same for every family, the curves below make them comparable.
LABELS = ((2, "Very low"), (4, "Low"), (6, "Balanced"), (8, "High"), (math.inf, "Very high"))

# Starting noise at each influence in CURVE_POINTS, linear in between. Deliberately uneven: the
# useful range (chosen by the owner on SDXL; assumed for the others) fills 0.5-8, and 8-10 runs
# quickly through the rest, up to an almost unchanged image. SDXL and Z-Image keep more of an
# image at the same noise than SD 1.5 (more pixels), so they need more. SD tops out at ~94%.
CURVE_POINTS = (0.1, 0.5, 8.0, 9.0, 10.0)
CURVES: dict[str, tuple[float, ...]] = {  # by architecture
    "sd15": (0.935, 0.928, 0.805, 0.67, 0.15),
    "sdxl": (0.935, 0.930, 0.848, 0.74, 0.18),
    "zimage": (0.995, 0.991, 0.919, 0.82, 0.22),
}


def label(influence: float) -> str:
    return next(name for upper, name in LABELS if influence < upper)


def _interpolate(x: float, xs: tuple[float, ...], ys: tuple[float, ...]) -> float:
    """Piecewise linear, clamped to the ends; ``xs`` ascending."""
    if x <= xs[0]:
        return ys[0]
    for x0, x1, y0, y1 in zip(xs, xs[1:], ys, ys[1:], strict=False):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return ys[-1]


def noise_for(arch: str, influence: float) -> float:
    return _interpolate(influence, CURVE_POINTS, CURVES[arch])


# ---------------------------------------------------------------------------
# Flow matching (Z-Image)
# ---------------------------------------------------------------------------


def flow_sigmas(steps: int, noise: float, shift: float) -> list[float]:
    """Unshifted sigmas, evenly spaced, for a run that starts at ``noise`` once the scheduler
    has applied its ``shift`` (Diffusers' default Z-Image schedule is the same from 1.0)."""
    start = noise / (shift - (shift - 1) * noise)
    return [start * (1 - i / steps) for i in range(steps)]


# ---------------------------------------------------------------------------
# SD 1.5 / SDXL
# ---------------------------------------------------------------------------


@lru_cache(maxsize=1)
def _training_sigmas() -> list[float]:
    """Noise levels of the 1000 training timesteps (scaled-linear betas, SD 1.5 and SDXL)."""
    low, high = math.sqrt(0.00085), math.sqrt(0.012)
    sigmas, alpha = [], 1.0
    for i in range(1000):
        alpha *= 1 - (low + (high - low) * i / 999) ** 2
        sigmas.append(math.sqrt((1 - alpha) / alpha))
    return sigmas


def sd_train_steps(noise: float) -> int:
    """How many training timesteps to keep so that the last one is closest to ``noise``."""
    sigmas = _training_sigmas()
    i = bisect_left(sigmas, noise / (1 - noise))
    return min((i, i + 1), key=lambda n: abs(sd_start_noise(n) - noise) if 0 < n <= 1000 else 1)


def sd_start_noise(train_steps: int) -> float:
    sigma = _training_sigmas()[train_steps - 1]
    return sigma / (1 + sigma)
