from dataclasses import replace

import pytest

from experiments.flight.altitude_control.controller import (
    PIDController,
)
from experiments.flight.altitude_control.physics import (
    DronePhysics,
)
from experiments.flight.altitude_control.simulation import (
    SimulationConfig,
    run_simulation,
)


def make_config(**overrides) -> SimulationConfig:
    base = SimulationConfig(
        mass=2.0,
        initial_altitude=5.0,
        initial_velocity=0.0,
        target_altitude=10.0,
        duration=1.0,
        dt=0.1,
    )
    return replace(base, **overrides)


def make_controller() -> PIDController:
    return PIDController(kp=4.0, ki=0.5, kd=3.0)


def test_runs_expected_number_of_physics_updates(monkeypatch):
    calls = 0
    original_step = DronePhysics.step

    def counting_step(self, *args, **kwargs):
        nonlocal calls
        calls += 1
        return original_step(self, *args, **kwargs)

    monkeypatch.setattr(DronePhysics, "step", counting_step)

    samples = run_simulation(
        make_config(duration=2.0, dt=0.1),
        make_controller(),
    )

    # 2.0 s / 0.1 s = 20 physics updates, plus the final recorded state.
    assert calls == 20
    assert len(samples) == 21


def test_initial_and_final_timestamps():
    config = make_config(duration=2.0, dt=0.1)

    samples = run_simulation(config, make_controller())

    assert samples[0].time == 0.0
    assert samples[-1].time == pytest.approx(2.0)

    for index, sample in enumerate(samples):
        assert sample.time == pytest.approx(index * config.dt)


def test_sample_altitude_and_error_are_consistent():
    config = make_config(duration=5.0, dt=0.1)

    samples = run_simulation(config, make_controller())

    # The drone actually moves, so this isn't trivially true.
    assert samples[-1].altitude != samples[0].altitude

    for sample in samples:
        assert sample.error == pytest.approx(config.target_altitude - sample.altitude)


def test_thrust_never_becomes_negative():
    # Far above the target with a high gain, so the requested thrust
    # (baseline + correction) is strongly negative and must be clamped.
    config = make_config(
        mass=1.0,
        initial_altitude=10.0,
        target_altitude=0.0,
        duration=2.0,
        dt=0.1,
    )
    controller = PIDController(kp=5.0, ki=0.0, kd=0.0)

    samples = run_simulation(config, controller)
    thrusts = [s.thrust for s in samples if s.thrust is not None]

    assert all(thrust >= 0.0 for thrust in thrusts)
    assert thrusts[0] == 0.0  # the clamp was actually exercised


def test_final_sample_has_no_control_action():
    samples = run_simulation(make_config(), make_controller())

    assert samples[-1].correction is None
    assert samples[-1].thrust is None
    assert all(s.correction is not None for s in samples[:-1])
    assert all(s.thrust is not None for s in samples[:-1])


def test_drone_maintains_altitude_when_starting_at_target():
    config = make_config(
        initial_altitude=10.0,
        target_altitude=10.0,
        duration=5.0,
        dt=0.1,
    )

    samples = run_simulation(config, make_controller())

    for sample in samples:
        assert sample.altitude == pytest.approx(10.0)
        assert sample.velocity == pytest.approx(0.0, abs=1e-9)
        assert sample.error == pytest.approx(0.0, abs=1e-9)


def test_drone_approaches_target_altitude():
    config = make_config(
        initial_altitude=5.0,
        target_altitude=10.0,
        duration=20.0,
        dt=0.01,
    )

    samples = run_simulation(config, make_controller())

    initial_error = abs(samples[0].error)
    final_error = abs(samples[-1].error)

    assert final_error < initial_error
    assert final_error < 0.1
    assert samples[-1].velocity == pytest.approx(0.0, abs=0.1)


def test_repeated_simulations_produce_identical_results():
    config = make_config(duration=5.0, dt=0.1)
    controller = make_controller()

    # Reusing the same controller instance also checks that it is reset.
    first = run_simulation(config, controller)
    second = run_simulation(config, controller)

    assert first == second


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("dt", 0.0),
        ("dt", -0.1),
        ("dt", float("nan")),
        ("dt", float("inf")),
        ("duration", 0.0),
        ("duration", -1.0),
        ("duration", float("nan")),
        ("duration", float("inf")),
        ("mass", 0.0),
        ("mass", -1.0),
        ("mass", float("nan")),
        ("mass", float("inf")),
        ("duration", 0.01),  # shorter than one timestep
    ],
)
def test_invalid_configurations_raise_value_error(field, value):
    config = make_config(**{field: value})

    with pytest.raises(ValueError):
        run_simulation(config, make_controller())


def test_duration_that_is_not_a_multiple_of_dt_raises_value_error():
    config = make_config(duration=1.0, dt=0.3)

    with pytest.raises(ValueError):
        run_simulation(config, make_controller())
