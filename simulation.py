import math
from dataclasses import dataclass

from experiments.flight.altitude_control.controller import (
    PIDController,
)
from experiments.flight.altitude_control.physics import (
    GRAVITY,
    DronePhysics,
    DroneState,
)


@dataclass
class SimulationConfig:
    mass: float
    initial_altitude: float
    initial_velocity: float
    target_altitude: float
    duration: float
    dt: float


@dataclass
class SimulationSample:
    time: float
    altitude: float
    velocity: float
    error: float
    correction: float | None
    thrust: float | None


def run_simulation(
    config: SimulationConfig,
    controller: PIDController,
) -> list[SimulationSample]:
    # Validate configuration.
    if not math.isfinite(config.dt) or config.dt <= 0:
        raise ValueError("dt must be finite and positive")

    if not math.isfinite(config.duration) or config.duration <= 0:
        raise ValueError("duration must be finite and positive")

    if not math.isfinite(config.mass) or config.mass <= 0:
        raise ValueError("mass must be finite and positive")

    # Ensure duration is an exact multiple of dt,
    # allowing for floating-point rounding.
    steps = round(config.duration / config.dt)

    if steps < 1 or not math.isclose(
        steps * config.dt,
        config.duration,
        rel_tol=1e-9,
        abs_tol=0.0,
    ):
        raise ValueError("duration must be a multiple of dt")

    # Initialise physics engine and drone state.
    physics = DronePhysics(mass=config.mass)

    state = DroneState(
        altitude=config.initial_altitude,
        velocity=config.initial_velocity,
    )

    # Start with a clean controller.
    controller.reset()

    # Calculate the thrust required to counter gravity.
    baseline_thrust = config.mass * GRAVITY

    samples: list[SimulationSample] = []

    for step in range(steps):
        current_time = step * config.dt

        # Calculate current altitude error.
        error = config.target_altitude - state.altitude

        # Calculate PID correction.
        correction = controller.update(
            error=error,
            dt=config.dt,
        )

        # Calculate and constrain thrust.
        requested_thrust = baseline_thrust + correction
        thrust = max(0.0, requested_thrust)

        # Record the current state and the control action
        # that will be applied during this timestep.
        samples.append(
            SimulationSample(
                time=current_time,
                altitude=state.altitude,
                velocity=state.velocity,
                error=error,
                correction=correction,
                thrust=thrust,
            )
        )

        # Advance the physical state.
        state = physics.step(
            state=state,
            thrust=thrust,
            dt=config.dt,
        )

    # Record the final state without advancing the
    # controller or physics engine again.
    samples.append(
        SimulationSample(
            time=steps * config.dt,
            altitude=state.altitude,
            velocity=state.velocity,
            error=config.target_altitude - state.altitude,
            correction=None,
            thrust=None,
        )
    )

    return samples
