# Altitude control PID comparison

Run from the repository root:

```sh
UV_CACHE_DIR=/tmp/aerial-uv-cache uv run python -m experiments.flight.altitude_control.experiment
UV_CACHE_DIR=/tmp/aerial-uv-cache uv run pytest
```

The runner writes `results/results.json` (configuration, metrics and every recorded sample), `results/comparison.csv`, and three SVG plots. Pass `--output PATH` to write elsewhere. The JSON and CSV are deterministic for the same code and Python floating point behavior.

All three runs use a 2 kg drone, initial altitude 5 m, initial vertical velocity 0 m/s, target altitude 10 m, duration 20 s, and step 0.02 s. PID gains are expressed in N/m (Kp), N/(m·s) (Ki), and N·s/m (Kd). The tested gains are baseline `(4, 0.5, 3)`, responsive candidate `(12, 1, 4)`, and stable candidate `(2, 0, 5)` in `(Kp, Ki, Kd)` order. The baseline gains match the existing simulation test fixture; its 1 s test duration is extended to 20 s for settling evaluation. No other simulation parameters vary.

`calculate_metrics` supplies the numerical results. Rise and settling times are seconds; overshoot and final error are metres; maximum absolute vertical velocity is m/s. Overshoot percentage uses the 5 m requested change. The settling band uses `max(2% × 5 m, 0.05 m) = ±0.1 m`, and is shaded on the altitude plot. Thrust is in newtons. The final state has no control action, so the thrust plot ends at the preceding sample.

| Configuration | Rise (s) | Overshoot (m) | Overshoot (%) | Settling (s) | Final error (m) | Max speed (m/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 1.10 | 1.260 | 25.19 | 12.66 | 0.0363 | 4.022 |
| Responsive | 0.58 | 1.557 | 31.13 | 5.00 | 0.0242 | 7.560 |
| Stable | 4.64 | 0 | 0 | 8.44 | 0.00032 | 1.580 |

The responsive candidate rises fastest and reaches the band sooner, but has the highest overshoot and peak speed. The stable candidate has no measured overshoot and the lowest peak speed, with the slowest rise. These labels describe measured behavior in this scenario only.

The physics model is one dimensional, has constant gravity and no drag, actuator lag, sensor noise, thrust ceiling, or ground contact. Thrust is clamped at zero. Samples are discrete; metrics do not interpolate crossings, and settling describes only the 20 s recording. The deterministic run is a comparison, not a robustness or real flight validation.
