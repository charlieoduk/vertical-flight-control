import csv
import json

import pytest

from experiments.flight.altitude_control.experiment import (
    CONFIG,
    GAINS,
    run_experiment,
    write_results,
)


def test_experiment_uses_same_simulation_for_each_configuration():
    results = run_experiment()
    assert set(results) == set(GAINS)
    for result in results.values():
        samples = result["samples"]
        assert len(samples) == round(CONFIG.duration / CONFIG.dt) + 1
        assert samples[0]["altitude"] == CONFIG.initial_altitude
        assert samples[-1]["time"] == pytest.approx(CONFIG.duration)
        assert samples[-1]["thrust"] is None
        assert all(sample["thrust"] is not None for sample in samples[:-1])
        assert result["metrics"]["final_error"] == pytest.approx(
            abs(samples[-1]["altitude"] - CONFIG.target_altitude)
        )


def test_output_is_complete_and_reproducible(tmp_path):
    write_results(tmp_path)
    first = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    assert set(first) == {
        "results.json",
        "comparison.csv",
        "altitude.svg",
        "velocity.svg",
        "thrust.svg",
    }
    payload = json.loads(first["results.json"])
    assert payload["settling_band_half_width_m"] == pytest.approx(0.1)
    assert set(payload["configurations"]) == set(GAINS)
    with (tmp_path / "comparison.csv").open(newline="") as file:
        assert {row["configuration"] for row in csv.DictReader(file)} == set(GAINS)
    assert b"Target 10 m; band" in first["altitude.svg"]
    write_results(tmp_path)
    assert first == {path.name: path.read_bytes() for path in tmp_path.iterdir()}
