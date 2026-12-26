# Spatial LoRA for Pangu-Weather and station temperature verification

This repository provides NumPy reference implementations of a spatially gated LoRA residual for Pangu-Weather and a station-based workflow for correcting and evaluating 2 m temperature forecasts. The example runs offline with synthetic data.

## Contents

- `spatial_gate.py` implements cosine-tapered spatial masks and a gated low-rank linear residual on a global token grid.
- `station_verify.py` fits matched station post-processors using the training split, selects affine shrinkage on the development split, and scores the verification split with daily RMSE and block bootstrap intervals.
- `synthetic_example.py` creates fabricated paired forecasts and observations for an offline run. The generated values are random synthetic data and are not scientific results.
- `study_config.json` records the time windows and verification settings used by the scripts. Its adapter section documents the study design.
- `requirements.txt` lists the runtime dependency.
- `LICENSE` contains the Apache License 2.0.

## Installation

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the synthetic example

The example is self-contained and does not access any external data or project files.

```bash
python synthetic_example.py --output-dir example_data
python station_verify.py \
  --training example_data/training.npz \
  --development example_data/development.npz \
  --verification example_data/verification.npz \
  --output example_results.json
```

The JSON report contains the selected affine shrinkage strength, paired sample counts, daily RMSE, window-mean RMSE, and 5-, 10-, and 15-day block bootstrap intervals. Values from this synthetic run must not be quoted as results from the associated study.

## Input archive format

`station_verify.py` reads three compressed NumPy archives, one for each split. Every archive must contain the following arrays.

| Key | Shape | Type and meaning |
| --- | --- | --- |
| `initial_time_utc` | `(n,)` | Unicode ISO timestamps such as `YYYY-MM-DDTHH:MM`, strictly increasing, at 00 or 12 UTC |
| `forecast_c` | `(n, 10, s, 2)` | Forecast 2 m temperature in degrees Celsius. The final axis is model order `B0`, `E1`. |
| `observed_c` | `(n, 10, s)` | Matched observed 2 m temperature in degrees Celsius |
| `elevation_difference_m` | `(s,)` | Station elevation minus interpolated grid elevation in metres |

The station axis and elevation differences must be identical in all three archives. Missing temperatures must be represented by `NaN`, while elevations must be finite. The default protocol uses ten 24-hour lead times, with lead 1 at 24 hours and lead 10 at 240 hours.

The default protocol uses three disjoint time periods. Calibration targets are restricted to 2018–2020, development starts and targets are restricted to 2021, and verification starts may range from `2022-01-01T00:00 UTC` through `2025-12-21T12:00 UTC`. These bounds apply to initialization times in the verification archive. The +240 h target of the last start falls on 31 December 2025. Verification archives must contain both 00 and 12 UTC cycles for consecutive calendar days within this window because the block bootstrap resamples calendar-day blocks.

## What the verification script fits

All calibration quantities are estimated from the training archive only. The script applies a fixed elevation lapse correction, a station-by-month-and-cycle additive correction with shrinkage, a province-wide linear calibration, and a station-specific affine calibration with shrinkage. The shrinkage strength is selected on the development archive and then held fixed for verification. No verification observations are used to fit or select a correction.

The output compares the two forecast columns and reports the difference as `E1 - B0`. Negative values indicate lower RMSE for `E1`.

## Data and reproducibility boundary

Users with authorized access to their own paired station forecasts, observations, and elevation differences can run the station workflow with the documented NPZ schema. The scripts start from already paired temperatures. The study's data preparation, model training and forecast replay, gridded verification, and figure production are outside the scope of this reference implementation. The package alone cannot reproduce the paper's numerical results.

## License

This code is licensed under the [Apache License 2.0](LICENSE).
