"""Image influence (0.1-10): how much of the input image survives img2img. Pure Python.

An influence value maps, through a per-family curve, to the share of noise the run starts
from: ``sigma / (1 + sigma)``, which means the same thing for every sampler and model type.
Every requested step then runs from that level (SPEC §7).

- Flow matching (Z-Image) accepts any starting level (custom sigmas).
- The SD samplers don't all accept custom sigmas, so the backend runs the last ``steps`` steps
  of a longer schedule. Its length is a whole number, so few steps means few distinct settings.
"""

from __future__ import annotations

import math
from functools import lru_cache

MIN_INFLUENCE, MAX_INFLUENCE = 0.1, 10.0
# One step from the end of an SD schedule is always almost noise-free, whatever its length.
MIN_SD_STEPS = 2

# (upper bound, label); the same for every family, the curves below make them comparable.
LABELS = ((2, "Very low"), (4, "Low"), (6, "Balanced"), (8, "High"), (math.inf, "Very high"))

# Starting noise at each influence in CURVE_POINTS, linear in between. Best estimates, to be
# tuned by eye on real checkpoints. SDXL and Z-Image keep more of an image at the same noise
# than SD 1.5 (more pixels), so they need more. SD schedules can't start above ~94%.
CURVE_POINTS = (0.1, 2.5, 5.0, 7.5, 10.0)
CURVES: dict[str, tuple[float, ...]] = {  # by architecture
    "sd15": (0.935, 0.82, 0.67, 0.45, 0.15),
    "sdxl": (0.935, 0.86, 0.74, 0.54, 0.18),
    "zimage": (0.995, 0.93, 0.82, 0.62, 0.22),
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


def influence_for(arch: str, noise: float) -> float:
    return _interpolate(noise, CURVES[arch][::-1], CURVE_POINTS[::-1])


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


def sd_start_noise(sampler: str, steps: int, length: int) -> float:
    """Noise at which the last ``steps`` steps of a ``length``-step schedule start (linspace
    timesteps; Karras sampler IDs end in ``_karras``)."""
    sigmas = _training_sigmas()
    position = (steps - 1) / (length - 1)  # 1 = start of the schedule, 0 = its last step
    if sampler.endswith("_karras"):
        low, high = sigmas[0] ** (1 / 7), sigmas[-1] ** (1 / 7)
        sigma = (low + (high - low) * position) ** 7
    else:
        i = min(int(999 * position), 998)
        sigma = sigmas[i] + (sigmas[i + 1] - sigmas[i]) * (999 * position - i)
    return sigma / (1 + sigma)


def sd_schedule_length(sampler: str, steps: int, noise: float) -> int:
    """Schedule length (>= ``steps``) whose last ``steps`` steps start closest to ``noise``."""
    low, high = steps, steps + 1
    while sd_start_noise(sampler, steps, high) > noise:  # noise falls as the length grows
        low, high = high, high * 2
    while high - low > 1:
        mid = (low + high) // 2
        if sd_start_noise(sampler, steps, mid) > noise:
            low = mid
        else:
            high = mid
    return min((low, high), key=lambda n: abs(sd_start_noise(sampler, steps, n) - noise))


@lru_cache(maxsize=256)
def sd_settings(arch: str, sampler: str, steps: int) -> tuple[float, ...]:
    """The distinct influence values (to 0.1) that really exist at this step count."""
    found = set()
    for tenth in range(1, 101):
        length = sd_schedule_length(sampler, steps, noise_for(arch, tenth / 10))
        found.add(round(influence_for(arch, sd_start_noise(sampler, steps, length)), 1))
    return tuple(sorted(found))
