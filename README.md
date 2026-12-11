# Vertical flight control experiment

A small, reproducible simulation comparing three PID controller configurations for a drone climbing from 5 m to 10 m. It includes the model, controller, measurements, plots, and tests.

## Run the tests

Requires Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```sh
uv sync
uv run pytest experiments/flight/altitude_control/tests
```

## Regenerate the results

```sh
uv run python -m experiments.flight.altitude_control.experiment --output /tmp/altitude-control-results
```

The checked-in results are in [`experiments/flight/altitude_control/results`](experiments/flight/altitude_control/results). The [experiment README](experiments/flight/altitude_control/README.md) explains the setup, metrics, and limitations.
