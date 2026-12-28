import pytest

from src import influence
from src.backend import FAMILIES


def test_every_architecture_has_a_falling_curve():
    assert set(influence.CURVES) == {spec.arch for spec in FAMILIES.values()}
    for arch, curve in influence.CURVES.items():
        assert list(curve) == sorted(curve, reverse=True)
        levels = [influence.noise_for(arch, tenth / 10) for tenth in range(1, 101)]
        assert all(a > b for a, b in zip(levels, levels[1:], strict=False))


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.1, "Very low"), (2, "Low"), (5, "Balanced"), (7.9, "High"), (10, "Very high")],
)
def test_labels(value, expected):
    assert influence.label(value) == expected


def test_flow_sigmas_start_at_the_noise_level():
    assert influence.flow_sigmas(4, 0.8, 1.0) == pytest.approx([0.8, 0.6, 0.4, 0.2])
    assert influence.flow_sigmas(9, 1.0, 3.0) == pytest.approx([1 - i / 9 for i in range(9)])


def test_sd_train_steps_is_the_closest_one():
    for target in (0.99, 0.93, 0.7, 0.45, 0.15, 0.001):
        n = influence.sd_train_steps(target)
        errors = [abs(influence.sd_start_noise(k) - target) for k in range(1, 1001)]
        assert errors[n - 1] == min(errors)


@pytest.mark.parametrize("arch", ["sd15", "sdxl"])
def test_every_sd_slider_position_is_a_different_setting(arch):
    settings = [influence.sd_train_steps(influence.noise_for(arch, t / 10)) for t in range(1, 101)]
    assert len(set(settings)) == 100


def test_useful_sdxl_range_fills_most_of_the_slider():
    """0.25-2.75 on the first (even) scale, i.e. 93% to 85% noise, now spans 0.5-8."""
    assert influence.noise_for("sdxl", 0.5) == pytest.approx(0.930)
    assert influence.noise_for("sdxl", 8) == pytest.approx(0.848)
