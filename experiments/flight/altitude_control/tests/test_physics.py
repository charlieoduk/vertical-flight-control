import pytest

from experiments.flight.altitude_control.physics import (
    DronePhysics,
    DroneState,
)


def test_drone_maintains_altitude_when_forces_are_balanced():
    physics = DronePhysics(mass=2.0)
    state = DroneState(altitude=5.0, velocity=0.0)

    result = physics.step(
        state=state,
        thrust=19.62,
        dt=1.0,
    )

    assert result.altitude == pytest.approx(5.0)
    assert result.velocity == pytest.approx(0.0)


def test_drone_ascends_when_thrust_exceeds_weight():
    physics = DronePhysics(mass=2.0)
    state = DroneState(altitude=5.0, velocity=0.0)

    result = physics.step(state=state, thrust=23.62, dt=1.0)

    assert result.altitude == pytest.approx(7.0)
    assert result.velocity == pytest.approx(2.0)


def test_drone_descends_when_weight_exceeds_thrust():
    physics = DronePhysics(mass=2.0)
    state = DroneState(altitude=5.0, velocity=0.0)

    result = physics.step(state=state, thrust=15.62, dt=1.0)

    assert result.altitude == pytest.approx(3.0)
    assert result.velocity == pytest.approx(-2.0)


def test_existing_upward_momentum_is_preserved_when_forces_are_balanced():
    physics = DronePhysics(mass=2.0)
    state = DroneState(altitude=5.0, velocity=2.0)

    result = physics.step(state=state, thrust=19.62, dt=1.0)

    assert result.altitude == pytest.approx(7.0)
    assert result.velocity == pytest.approx(2.0)


@pytest.mark.parametrize("dt", [0.0, -0.1, -1.0])
def test_non_positive_timestep_raises_value_error(dt):
    physics = DronePhysics(mass=2.0)
    state = DroneState(altitude=5.0, velocity=0.0)

    with pytest.raises(ValueError):
        physics.step(state=state, thrust=19.62, dt=dt)


@pytest.mark.parametrize("mass", [0.0, -1.0])
def test_non_positive_mass_raises_value_error(mass):
    with pytest.raises(ValueError):
        DronePhysics(mass=mass)


def test_step_does_not_modify_original_state():
    physics = DronePhysics(mass=2.0)
    state = DroneState(altitude=5.0, velocity=0.0)

    result = physics.step(state=state, thrust=23.62, dt=1.0)

    assert state.altitude == 5.0
    assert state.velocity == 0.0
    assert result is not state


def test_small_timestep_integrates_ascent_from_rest():
    physics = DronePhysics(mass=2.0)
    state = DroneState(altitude=5.0, velocity=0.0)

    # net force = 23.62 - 2.0 * 9.81 = 4.00 N -> acceleration = 2.00 m/s^2
    # velocity = 0 + 2.00 * 0.1 = 0.20 m/s
    # altitude = 5.0 + 0.20 * 0.1 = 5.02 m
    result = physics.step(state=state, thrust=23.62, dt=0.1)

    assert result.altitude == pytest.approx(5.02)
    assert result.velocity == pytest.approx(0.20)
