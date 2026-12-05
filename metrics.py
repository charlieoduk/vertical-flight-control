import math
from dataclasses import dataclass

from experiments.flight.altitude_control.simulation import (
    SimulationSample,
)


@dataclass
class FlightMetrics:
    """Metrics computed from recorded samples, with no interpolation between them.

    Times are sample timestamps (rise time is a difference of timestamps).
    Missing rise or settling events are represented by None. Overshoot is
    measured beyond the target in the direction of travel; its percentage is
    relative to the requested altitude change and is None for a zero change.
    Final error and maximum velocity are absolute magnitudes.
    """
    rise_time: float | None
    overshoot: float
    overshoot_percentage: float | None
    settling_time: float | None
    final_error: float
    max_velocity: float


def calculate_metrics(
    samples: list[SimulationSample],
    target_altitude: float,
    settling_tolerance: float = 0.02,
) -> FlightMetrics:
    """Summarize a nonempty, chronological flight sample sequence.

    Settling uses the default 0.05 altitude-unit floor and the supplied
    fractional tolerance. The recorded final sample defines final error;
    behavior after the final sample cannot be inferred.
    """
    overshoot, overshoot_percentage = calculate_overshoot(samples, target_altitude)
    return FlightMetrics(
        rise_time=calculate_rise_time(samples, target_altitude),
        overshoot=overshoot,
        overshoot_percentage=overshoot_percentage,
        settling_time=calculate_settling_time(
            samples, target_altitude, settling_tolerance
        ),
        final_error=abs(samples[-1].altitude - target_altitude),
        max_velocity=max(abs(sample.velocity) for sample in samples),
    )


def calculate_overshoot(
    samples: list[SimulationSample],
    target_altitude: float,
) -> tuple[float, float | None]:
    if not samples:
        raise ValueError("the samples list cannot be empty")

    initial_altitude = samples[0].altitude

    maximum_altitude = max(sample.altitude for sample in samples)

    minimum_altitude = min(sample.altitude for sample in samples)

    if target_altitude > initial_altitude:
        overshoot = max(0.0, maximum_altitude - target_altitude)
    elif target_altitude < initial_altitude:
        overshoot = max(0.0, target_altitude - minimum_altitude)
    else:
        overshoot = max(
            abs(maximum_altitude - target_altitude),
            abs(minimum_altitude - target_altitude),
        )

    requested_change = abs(target_altitude - initial_altitude)

    if requested_change == 0:
        overshoot_percentage = None
    else:
        overshoot_percentage = overshoot / requested_change * 100

    return overshoot, overshoot_percentage


def calculate_rise_time(
    samples: list[SimulationSample],
    target_altitude: float,
) -> float | None:
    """Time taken to go from 10% to 90% of the requested altitude change.

    Returns None if there is no requested change or 90% is never reached.
    """
    if not samples:
        raise ValueError("the samples list cannot be empty")

    initial_altitude = samples[0].altitude
    requested_change = target_altitude - initial_altitude

    if requested_change == 0:
        return None

    time_10: float | None = None

    for sample in samples:
        progress = (sample.altitude - initial_altitude) / requested_change

        if progress >= 0.1 and time_10 is None:
            time_10 = sample.time

        if progress >= 0.9 and time_10 is not None:
            return sample.time - time_10

    return None


def calculate_settling_time(
    samples: list[SimulationSample],
    target_altitude: float,
    settling_tolerance: float = 0.02,
    minimum_tolerance: float = 0.05,
) -> float | None:
    """First recorded time after which every sample stays in the target band.

    The inclusive band has half-width max(requested change times fractional
    tolerance, minimum absolute tolerance). Returns None if the final sample
    is outside it. Assumes samples are in chronological order; crossings
    between samples and behavior after the recording are not observable.
    """
    if not samples:
        raise ValueError("the samples list cannot be empty")

    if not math.isfinite(settling_tolerance) or settling_tolerance <= 0:
        raise ValueError("settling tolerance must be finite and positive")

    if not math.isfinite(minimum_tolerance) or minimum_tolerance <= 0:
        raise ValueError("minimum tolerance must be finite and positive")

    initial_altitude = samples[0].altitude
    requested_change = abs(target_altitude - initial_altitude)

    tolerance = max(
        requested_change * settling_tolerance,
        minimum_tolerance,
    )

    if abs(samples[-1].altitude - target_altitude) > tolerance:
        return None

    for index in range(len(samples) - 1, -1, -1):
        sample = samples[index]

        if abs(sample.altitude - target_altitude) > tolerance:
            return samples[index + 1].time

    return samples[0].time
