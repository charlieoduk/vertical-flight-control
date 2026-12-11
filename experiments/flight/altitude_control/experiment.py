"""Reproducible PID comparison for the fixed altitude step experiment."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from xml.sax.saxutils import escape

from experiments.flight.altitude_control.controller import PIDController
from experiments.flight.altitude_control.metrics import calculate_metrics
from experiments.flight.altitude_control.simulation import (
    SimulationConfig,
    run_simulation,
)

CONFIG = SimulationConfig(
    mass=2.0,
    initial_altitude=5.0,
    initial_velocity=0.0,
    target_altitude=10.0,
    duration=20.0,
    dt=0.02,
)
SETTLING_TOLERANCE = 0.02
MINIMUM_TOLERANCE = 0.05
GAINS = {
    "baseline": (4.0, 0.5, 3.0),
    "responsive": (12.0, 1.0, 4.0),
    "stable": (2.0, 0.0, 5.0),
}
COLORS = {"baseline": "#2563eb", "responsive": "#dc2626", "stable": "#15803d"}


def run_experiment():
    results = {}
    for name, (kp, ki, kd) in GAINS.items():
        samples = run_simulation(CONFIG, PIDController(kp, ki, kd))
        results[name] = {
            "gains": {"kp": kp, "ki": ki, "kd": kd},
            "metrics": asdict(
                calculate_metrics(samples, CONFIG.target_altitude, SETTLING_TOLERANCE)
            ),
            "samples": [asdict(sample) for sample in samples],
        }
    return results


def write_plot(
    path: Path, results: dict, field: str, label: str, band: float | None = None
):
    series = {
        name: [(s["time"], s[field]) for s in result["samples"] if s[field] is not None]
        for name, result in results.items()
    }
    values = [value for points in series.values() for _, value in points]
    if band is not None:
        values.extend((CONFIG.target_altitude - band, CONFIG.target_altitude + band))
    low, high = min(values), max(values)
    margin = (high - low) * 0.07 or 1.0
    low -= margin
    high += margin
    left, right, top, bottom = 78, 955, 56, 478
    x = lambda t: left + (right - left) * t / CONFIG.duration
    y = lambda v: bottom - (bottom - top) * (v - low) / (high - low)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="540" viewBox="0 0 1000 540">',
        '<rect width="1000" height="540" fill="white"/>',
        f'<text x="78" y="30" font-size="20" font-family="sans-serif">{escape(label)} versus time</text>',
    ]
    if band is not None:
        upper, lower = (
            y(CONFIG.target_altitude + band),
            y(CONFIG.target_altitude - band),
        )
        parts.append(
            f'<rect x="{left}" y="{upper:.2f}" width="{right - left}" height="{lower - upper:.2f}" fill="#e5e7eb"/>'
        )
        parts.append(
            f'<line x1="{left}" x2="{right}" y1="{y(CONFIG.target_altitude):.2f}" y2="{y(CONFIG.target_altitude):.2f}" stroke="#6b7280" stroke-dasharray="5 4"/>'
        )
    for tick in range(5):
        value = low + (high - low) * tick / 4
        yy = y(value)
        parts.append(
            f'<line x1="{left}" x2="{right}" y1="{yy:.2f}" y2="{yy:.2f}" stroke="#e5e7eb"/>'
        )
        parts.append(
            f'<text x="{left - 8}" y="{yy + 4:.2f}" text-anchor="end" font-size="12" font-family="sans-serif">{value:.2f}</text>'
        )
    for tick in range(5):
        t = CONFIG.duration * tick / 4
        xx = x(t)
        parts.append(
            f'<text x="{xx:.2f}" y="{bottom + 20}" text-anchor="middle" font-size="12" font-family="sans-serif">{t:g}</text>'
        )
    parts.extend(
        (
            f'<line x1="{left}" x2="{right}" y1="{bottom}" y2="{bottom}" stroke="#111827"/>',
            f'<text x="{(left + right) / 2}" y="{bottom + 47}" text-anchor="middle" font-size="14" font-family="sans-serif">Time (s)</text>',
            f'<text transform="translate(18 {(top + bottom) / 2}) rotate(-90)" text-anchor="middle" font-size="14" font-family="sans-serif">{escape(label)}</text>',
        )
    )
    for index, (name, points) in enumerate(series.items()):
        color = COLORS[name]
        coordinates = " ".join(f"{x(t):.2f},{y(value):.2f}" for t, value in points)
        parts.append(
            f'<polyline points="{coordinates}" fill="none" stroke="{color}" stroke-width="2"/>'
        )
        lx = left + index * 170
        parts.append(
            f'<line x1="{lx}" x2="{lx + 24}" y1="51" y2="51" stroke="{color}" stroke-width="3"/>'
        )
        parts.append(
            f'<text x="{lx + 30}" y="55" font-size="13" font-family="sans-serif">{name}</text>'
        )
    if band is not None:
        parts.append(
            f'<text x="{right}" y="55" text-anchor="end" font-size="12" font-family="sans-serif">Target {CONFIG.target_altitude:g} m; band ±{band:g} m</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_results(output: Path):
    output.mkdir(parents=True, exist_ok=True)
    results = run_experiment()
    band = max(
        abs(CONFIG.target_altitude - CONFIG.initial_altitude) * SETTLING_TOLERANCE,
        MINIMUM_TOLERANCE,
    )
    payload = {
        "simulation": asdict(CONFIG),
        "settling_tolerance_fraction": SETTLING_TOLERANCE,
        "settling_band_half_width_m": band,
        "configurations": results,
    }
    (output / "results.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    fields = [
        "configuration",
        "kp",
        "ki",
        "kd",
        "rise_time_s",
        "overshoot_m",
        "overshoot_percent",
        "settling_time_s",
        "final_error_m",
        "max_velocity_m_per_s",
    ]
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        for name, result in results.items():
            m, g = result["metrics"], result["gains"]
            writer.writerow(
                [
                    name,
                    g["kp"],
                    g["ki"],
                    g["kd"],
                    m["rise_time"],
                    m["overshoot"],
                    m["overshoot_percentage"],
                    m["settling_time"],
                    m["final_error"],
                    m["max_velocity"],
                ]
            )
    write_plot(output / "altitude.svg", results, "altitude", "Altitude (m)", band)
    write_plot(output / "velocity.svg", results, "velocity", "Vertical velocity (m/s)")
    write_plot(output / "thrust.svg", results, "thrust", "Thrust (N)")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).parent / "results"
    )
    write_results(parser.parse_args().output)
