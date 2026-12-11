import pytest

from experiments.flight.altitude_control.controller import (
    PIDController,
)


def test_proportional_correction():
    controller = PIDController(
        kp=2.0,
        ki=0.0,
        kd=0.0,
    )

    result = controller.update(error=3.0, dt=0.1)

    assert result == pytest.approx(6.0)


def test_integral_accumulates_across_iterations():
    controller = PIDController(kp=0.0, ki=0.5, kd=0.0)

    # accumulated error after each call: 0.2, 0.4, 0.6
    # output = ki * accumulated error
    first = controller.update(error=2.0, dt=0.1)
    second = controller.update(error=2.0, dt=0.1)
    third = controller.update(error=2.0, dt=0.1)

    assert first == pytest.approx(0.1)
    assert second == pytest.approx(0.2)
    assert third == pytest.approx(0.3)


def test_derivative_correction_across_iterations():
    controller = PIDController(kp=0.0, ki=0.0, kd=4.0)

    # derivative = (error - previous_error) / dt
    first = controller.update(error=2.0, dt=0.1)  # no previous error -> 0
    second = controller.update(error=1.5, dt=0.1)  # -0.5 / 0.1 = -5 -> -20
    third = controller.update(error=1.0, dt=0.1)  # -0.5 / 0.1 = -5 -> -20
    fourth = controller.update(error=1.5, dt=0.1)  # +0.5 / 0.1 = +5 -> +20

    assert first == pytest.approx(0.0)
    assert second == pytest.approx(-20.0)
    assert third == pytest.approx(-20.0)
    assert fourth == pytest.approx(20.0)


def test_combined_pid_correction():
    controller = PIDController(kp=2.0, ki=0.5, kd=4.0)

    first = controller.update(error=2.0, dt=0.1)
    second = controller.update(error=1.9, dt=0.1)
    third = controller.update(error=1.7, dt=0.1)

    assert first == pytest.approx(4.1)
    assert second == pytest.approx(-0.005)
    assert third == pytest.approx(-4.32)


@pytest.mark.parametrize("dt", [0.0, -0.1, -1.0])
def test_non_positive_timestep_raises_value_error(dt):
    controller = PIDController(kp=1.0, ki=1.0, kd=1.0)

    with pytest.raises(ValueError):
        controller.update(error=1.0, dt=dt)


def test_invalid_update_does_not_modify_controller_state():
    controller = PIDController(kp=1.0, ki=1.0, kd=1.0)
    controller.update(error=2.0, dt=0.1)

    accumulated_before = controller.accumulated_error
    previous_before = controller.previous_error

    with pytest.raises(ValueError):
        controller.update(error=5.0, dt=0.0)

    assert controller.accumulated_error == accumulated_before
    assert controller.previous_error == previous_before


def test_reset_clears_accumulated_and_previous_errors():
    controller = PIDController(kp=1.0, ki=1.0, kd=1.0)
    controller.update(error=2.0, dt=0.1)
    controller.update(error=1.0, dt=0.1)

    controller.reset()

    assert controller.accumulated_error == 0.0
    assert controller.previous_error is None


def test_reset_preserves_controller_gains():
    controller = PIDController(kp=2.0, ki=0.5, kd=4.0)
    controller.update(error=2.0, dt=0.1)

    controller.reset()

    assert controller.kp == 2.0
    assert controller.ki == 0.5
    assert controller.kd == 4.0


def test_first_update_after_reset_behaves_like_new_controller():
    used = PIDController(kp=2.0, ki=0.5, kd=4.0)
    used.update(error=2.0, dt=0.1)
    used.update(error=1.0, dt=0.1)
    used.reset()

    fresh = PIDController(kp=2.0, ki=0.5, kd=4.0)

    assert used.update(error=1.7, dt=0.1) == pytest.approx(
        fresh.update(error=1.7, dt=0.1)
    )


def test_zero_error_on_fresh_controller_produces_zero_correction():
    controller = PIDController(kp=2.0, ki=0.5, kd=4.0)

    result = controller.update(error=0.0, dt=0.1)

    assert result == pytest.approx(0.0)

def test_negative_error_reduces_accumulated_error():
    controller = PIDController(kp=0.0, ki=0.5, kd=0.0)

    controller.update(error=2.0, dt=1.0)
    controller.update(error=2.0, dt=1.0)

    third = controller.update(error=0.0, dt=1.0)

    assert controller.accumulated_error == pytest.approx(4.0)
    assert third == pytest.approx(2.0)

    fourth = controller.update(error=-2.0, dt=1.0)

    assert controller.accumulated_error == pytest.approx(2.0)
    assert fourth == pytest.approx(1.0)


    