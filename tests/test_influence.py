import pytest

from src import influence
from src.backend import _SD_SAMPLERS, FAMILIES


def test_every_architecture_has_a_falling_curve():
    assert set(influence.CURVES) == {spec.arch for spec in FAMILIES.values()}
    for arch, curve in influence.CURVES.items():
        assert list(curve) == sorted(curve, reverse=True)
        for value in (0.1, 1, 3.3, 5, 9.9, 10):
            noise = influence.noise_for(arch, value)
            assert influence.influence_for(arch, noise) == pytest.approx(value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.1, "Very low"), (2, "Low"), (5, "Balanced"), (7.9, "High"), (10, "Very high")],
)
def test_labels(value, expected):
    assert influence.label(value) == expected


def test_flow_sigmas_start_at_the_noise_level():
    assert influence.flow_sigmas(4, 0.8, 1.0) == pytest.approx([0.8, 0.6, 0.4, 0.2])
    assert influence.flow_sigmas(9, 1.0, 3.0) == pytest.approx([1 - i / 9 for i in range(9)])


@pytest.mark.parametrize("sampler", _SD_SAMPLERS)
@pytest.mark.parametrize("steps", [2, 4, 15, 50, 150])
def test_sd_schedule_is_the_closest_one(sampler, steps):
    for target in (0.94, 0.7, 0.45, 0.15):
        length = influence.sd_schedule_length(sampler, steps, target)

        def error(n, target=target):
            return abs(influence.sd_start_noise(sampler, steps, n) - target)

        assert length >= steps
        assert error(length) <= error(length + 1)
        assert length == steps or error(length) <= error(length - 1)


@pytest.mark.parametrize("arch", ["sd15", "sdxl"])
@pytest.mark.parametrize("sampler", _SD_SAMPLERS)
def test_full_range_at_any_step_count_and_finer_with_more(arch, sampler):
    jumps = []
    for steps in (2, 4, 15, 50):
        settings = influence.sd_settings(arch, sampler, steps)
        assert settings[0] == 0.1 and settings[-1] >= 9
        jumps.append(max(b - a for a, b in zip(settings, settings[1:], strict=False)))
    assert jumps == sorted(jumps, reverse=True) and jumps[1] > 1 and jumps[-1] < 0.5
