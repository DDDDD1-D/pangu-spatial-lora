"""Generate fabricated station pairs for the offline verification example."""

import argparse
from pathlib import Path

import numpy as np

from station_verify import LEAD_DAYS, PARAMETERS


def write_split(directory, name, first, stop, rng, elevation):
    starts = np.arange(np.datetime64(first, "m"), np.datetime64(stop, "m"),
                       np.timedelta64(12, "h"))
    lead_half_days = 2 * LEAD_DAYS
    valid_index = np.arange(len(starts))[:, None] + lead_half_days
    calendar = starts[0] + np.arange(len(starts) + lead_half_days[-1]) * np.timedelta64(12, "h")
    t = calendar.astype("datetime64[D]").astype(float)
    clock = (calendar.astype("datetime64[h]").astype(np.int64) % 24) / 12
    signal = 11 + 12 * np.sin(2 * np.pi * t / 365.25) + 4 * clock
    observed = signal[:, None] + np.arange(len(elevation))[None] / 3
    observed += rng.normal(0, 1.6, observed.shape)
    observed[rng.random(observed.shape) < 0.04] = np.nan

    targets = observed[valid_index]
    predictions = targets[..., None] + (
        elevation * PARAMETERS["lapse_rate_c_per_m"]
    )[None, None, :, None]
    predictions = predictions + np.array([0.8, -0.3])
    noise = rng.normal(size=predictions.shape)
    magnitude = (0.9 + 0.2 * LEAD_DAYS)[None, :, None, None] * np.array([1.0, 0.7])
    predictions += magnitude * noise
    predictions[rng.random(predictions.shape) < 0.02] = np.nan

    np.savez_compressed(directory / f"{name}.npz", initial_time_utc=starts.astype(str),
                        forecast_c=predictions, observed_c=targets,
                        elevation_difference_m=elevation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    rng = np.random.default_rng(42)
    elevation = np.linspace(-500, 300, 12)
    write_split(args.output_dir, "training", "2019-01-01", "2019-12-22", rng, elevation)
    write_split(args.output_dir, "development", "2021-01-01", "2021-03-01", rng, elevation)
    write_split(args.output_dir, "verification", "2022-01-01", "2022-03-01", rng, elevation)


if __name__ == "__main__":
    main()
