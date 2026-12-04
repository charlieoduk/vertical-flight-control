from dataclasses import dataclass

GRAVITY = 9.81


@dataclass
class DroneState:
    altitude: float
    velocity: float


class DronePhysics:
    def __init__(self, mass: float):
        if not mass > 0:
            raise ValueError("mass must be positive")

        self.mass = mass

    def step(
        self,
        state: DroneState,
        thrust: float,
        dt: float,
    ) -> DroneState:

        if dt <= 0:
            raise ValueError("dt must be positive")

        weight = self.mass * GRAVITY
        net_force = thrust - weight
        acceleration = net_force / self.mass
        updated_velocity = state.velocity + acceleration * dt
        updated_altitude = state.altitude + updated_velocity * dt


        return DroneState(altitude=updated_altitude, velocity=updated_velocity)
