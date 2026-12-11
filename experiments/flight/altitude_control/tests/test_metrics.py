import pytest
import math

from experiments.flight.altitude_control.metrics import (
    calculate_metrics,
    calculate_overshoot,
    calculate_rise_time,
    calculate_settling_time,
)
from experiments.flight.altitude_control.simulation import SimulationSample


def make_samples(altitudes: list[float]) -> list[SimulationSample]:
    return [
        SimulationSample(
            time=float(index),
            altitude=altitude,
            velocity=0.0,
            error=0.0,
            correction=None,
            thrust=None,
        )
        for index, altitude in enumerate(altitudes)
    ]


@pytest.mark.parametrize(
    ("altitudes", "target", "expected_overshoot", "expected_percentage"),
    [
        pytest.param([5, 10, 20, 23, 20], 20, 3, 20, id="ascending_overshoots"),
        pytest.param([10, 12, 14.8], 15, 0, 0, id="ascending_stays_below_target"),
        pytest.param([20, 15, 10, 7, 10], 10, 3, 30, id="descending_overshoots"),
        pytest.param([20, 15, 11], 10, 0, 0, id="descending_stays_above_target"),
        pytest.param([10, 12, 8.5, 10], 10, 2, None, id="hovering_peak_is_above"),
        pytest.param([10, 11, 7, 10], 10, 3, None, id="hovering_peak_is_below"),
        pytest.param([10, 10, 10], 10, 0, None, id="hovering_no_deviation"),
        pytest.param([5, 10, 15], 15, 0, 0, id="ascending_reaches_target_exactly"),
    ],
)
def test_calculate_overshoot(
    altitudes,
    target,
    expected_overshoot,
    expected_percentage,
):
    overshoot, percentage = calculate_overshoot(make_samples(altitudes), target)

    assert overshoot == pytest.approx(expected_overshoot)

    if expected_percentage is None:
        assert percentage is None
    else:
        assert percentage == pytest.approx(expected_percentage)


def test_calculate_overshoot_raises_value_error_for_empty_samples():
    with pytest.raises(ValueError):
        calculate_overshoot([], 10)


@pytest.mark.parametrize(
    ("altitudes", "target", "expected_rise_time"),
    [
        pytest.param([5, 6.5, 9, 13, 17, 18.5, 20], 20, 4, id="ascending"),
        pytest.param([20, 19, 16, 13, 11, 10], 10, 3, id="descending"),
        pytest.param([5, 6, 7, 8], 10, None, id="never_reaches_90_percent"),
        pytest.param([5, 5.1, 5.2], 10, None, id="never_reaches_10_percent"),
        pytest.param([10, 10, 10], 10, None, id="no_requested_change"),
        pytest.param([0, 1.2, 0.6, 2, 5, 9, 10], 10, 4, id="dip_after_10_percent"),
        pytest.param([0, 10], 10, 0, id="both_thresholds_in_same_sample"),
        pytest.param([0, -2, -1, 1, 5, 9], 10, 2, id="initial_move_away_from_target"),
        pytest.param([5], 10, None, id="single_sample"),
    ],
)
def test_calculate_rise_time(altitudes, target, expected_rise_time):
    rise_time = calculate_rise_time(make_samples(altitudes), target)

    if expected_rise_time is None:
        assert rise_time is None
    else:
        assert rise_time == pytest.approx(expected_rise_time)


def test_calculate_rise_time_raises_value_error_for_empty_samples():
    with pytest.raises(ValueError):
        calculate_rise_time([], 10)


@pytest.mark.parametrize(
    ("altitudes", "target", "expected"),
    [
        pytest.param([0, 5, 9, 9.8, 10.1, 10], 10, 3, id="normal"),
        pytest.param([0, 10, 10.3, 9.9, 10], 10, 3, id="leaves_after_entry"),
        pytest.param([0, 5, 9], 10, None, id="never_settles"),
        pytest.param([0, 10, 10.3, 11], 10, None, id="leaves_permanently"),
        pytest.param([10, 10.04, 9.96], 10, 0, id="always_within_band"),
        pytest.param([20, 15, 10.3, 9.9, 10], 10, 3, id="descending"),
        pytest.param([0, 5, 10], 10, 2, id="final_sample"),
        pytest.param([0, 0.96, 1.04], 1, 1, id="minimum_tolerance"),
        pytest.param([0, 9.8, 10.2], 10, 1, id="inclusive_boundaries"),
        pytest.param([0, 9.8, 10.200000000000001], 10, None, id="outside_boundary_by_ulp"),
    ],
)
def test_calculate_settling_time(altitudes, target, expected):
    result = calculate_settling_time(make_samples(altitudes), target)
    assert result == expected


def test_calculate_settling_time_custom_tolerances():
    samples = make_samples([0, 9.6, 10.4])
    assert calculate_settling_time(samples, 10, settling_tolerance=0.05) == 1
    assert calculate_settling_time(samples, 10, settling_tolerance=0.01) is None
    assert calculate_settling_time(
        make_samples([10, 10.08]), 10, minimum_tolerance=0.1
    ) == 0


@pytest.mark.parametrize("value", [0, -0.1, math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("parameter", ["settling_tolerance", "minimum_tolerance"])
def test_calculate_settling_time_rejects_invalid_tolerance(value, parameter):
    with pytest.raises(ValueError):
        calculate_settling_time(make_samples([0, 10]), 10, **{parameter: value})


def test_calculate_settling_time_rejects_empty_samples():
    with pytest.raises(ValueError):
        calculate_settling_time([], 10)


@pytest.mark.parametrize(
    ("altitudes", "velocities", "target", "expected"),
    [
        ([0, 1, 9, 11, 10.1], [0, 3, -4, 1, -0.2], 10, (1, 1, 10, 4, 0.1, 4)),
        ([20, 19, 11, 9, 10.1], [0, -3, -5, 2, 0.1], 10, (1, 1, 10, 4, 0.1, 5)),
    ],
)
def test_calculate_metrics_integrates_flight_metrics(
    altitudes, velocities, target, expected
):
    samples = make_samples(altitudes)
    for sample, velocity in zip(samples, velocities):
        sample.velocity = velocity
    result = calculate_metrics(samples, target)
    assert result.rise_time == pytest.approx(expected[0])
    assert result.overshoot == pytest.approx(expected[1])
    assert result.overshoot_percentage == pytest.approx(expected[2])
    assert result.settling_time == expected[3]
    assert result.final_error == pytest.approx(expected[4])
    assert result.max_velocity == expected[5]


def test_calculate_metrics_passes_custom_tolerance():
    assert calculate_metrics(make_samples([0, 9.6, 10.4]), 10, 0.05).settling_time == 1


def test_calculate_metrics_rejects_empty_samples_and_invalid_tolerance():
    with pytest.raises(ValueError):
        calculate_metrics([], 10)
    with pytest.raises(ValueError):
        calculate_metrics(make_samples([0, 10]), 10, math.nan)
