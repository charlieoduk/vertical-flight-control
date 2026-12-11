class PIDController:
    def __init__(
        self,
        kp: float,
        ki: float,
        kd: float,
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd

        self.accumulated_error = 0.0
        self.previous_error: float | None = None

    def update(self, error: float, dt: float) -> float:
        if dt <= 0:
            raise ValueError("dt must be a positive value")
        proportional_correction = self.kp * error

        self.accumulated_error += error * dt
        integral_correction = self.ki * self.accumulated_error

        if self.previous_error is None:
            derivative = 0.0
        else:
            derivative = (error - self.previous_error) / dt
        derivative_correction = self.kd * derivative

        self.previous_error = error

        return proportional_correction + integral_correction + derivative_correction

    def reset(self) -> None:
        """Clear the controller's memory; gains are left unchanged."""
        self.accumulated_error = 0.0
        self.previous_error = None
