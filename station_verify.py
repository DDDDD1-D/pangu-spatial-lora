"""Fit matched station postprocessors and score paired B0 and E1 forecasts."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import warnings

import numpy as np


STUDY = json.loads(Path(__file__).with_name("study_config.json").read_text(encoding="utf-8"))
PARAMETERS = STUDY["verification_parameters"]
LEAD_DAYS = np.arange(1, STUDY["forecast_steps"] + 1)
WINDOWS = {"days_1_7": slice(0, 7), "days_8_10": slice(7, 10)}


@dataclass
class StationPairs:
    starts: np.ndarray
    valid_times: np.ndarray
    groups: np.ndarray
    forecast: np.ndarray
    observed: np.ndarray
    elevation_difference: np.ndarray


def read_pairs(path):
    with np.load(path, allow_pickle=False) as archive:
        timestamps = archive["initial_time_utc"]
        forecast = archive["forecast_c"]
        observed = archive["observed_c"]
        elevation = archive["elevation_difference_m"]

    if timestamps.ndim != 1 or timestamps.size == 0 or timestamps.dtype.kind != "U":
        raise ValueError(f"{path}: expected a nonempty Unicode timestamp vector")
    starts = timestamps.astype("datetime64[m]")
    starts_hour = starts.astype("datetime64[h]").astype(np.int64)
    if (np.isnat(starts).any() or np.any(np.diff(starts) <= np.timedelta64(0, "m"))
            or not np.array_equal(starts.astype(str), timestamps)
            or not np.isin(starts_hour % 24, STUDY["initialization_hours_utc"]).all()
            or np.any(starts.astype(np.int64) % 60)):
        raise ValueError(f"{path}: use unique, increasing YYYY-MM-DDTHH:MM UTC starts at 00 or 12")
    expected = (len(starts), len(LEAD_DAYS), elevation.size)
    if (elevation.ndim != 1 or not elevation.size or observed.shape != expected
            or forecast.shape != (*expected, 2)):
        raise ValueError(f"{path}: inconsistent start, lead, station or model axes")
    if any(array.dtype.kind not in "fiu" for array in (forecast, observed, elevation)):
        raise ValueError(f"{path}: expected real numeric temperature and elevation arrays")
    if not np.isfinite(elevation).all() or np.isinf(forecast).any() or np.isinf(observed).any():
        raise ValueError(f"{path}: elevation must be finite; use NaN for missing temperatures")

    valid_times = starts[:, None] + LEAD_DAYS.astype("timedelta64[D]")
    month = valid_times.astype("datetime64[M]").astype(np.int64) % 12
    cycle = (valid_times.astype("datetime64[h]").astype(np.int64) % 24) // 12
    return StationPairs(starts, valid_times, 2 * month + cycle, forecast, observed, elevation)


def check_splits(training, development, verification):
    start = np.datetime64(STUDY["calibration_fit"]["first_initialization_utc"])
    cutoff = np.datetime64(STUDY["calibration_fit"]["exclusive_valid_time_cutoff_utc"])
    dev_start = np.datetime64(str(STUDY["development"]["year"]))
    test_start = np.datetime64(STUDY["verification"]["first_initialization_utc"])
    test_end = np.datetime64(STUDY["verification"]["last_initialization_utc"])
    if training.starts[0] < start or training.valid_times[-1, -1] >= cutoff:
        raise ValueError("Training starts and targets must fall inside the training window")
    if development.starts[0] < dev_start or development.valid_times[-1, -1] >= test_start:
        raise ValueError("Development starts and targets must fall inside 2021")
    if verification.starts[0] < test_start or verification.starts[-1] > test_end:
        raise ValueError("Verification starts must fall inside the 2022–2025 study window")
    if any(not np.array_equal(training.elevation_difference, other.elevation_difference)
           for other in (development, verification)):
        raise ValueError("Use the same station axis and elevation differences in all splits")


def observed_climatology(training):
    # A single observation can be a target of up to ten different initializations.
    times, first, index = np.unique(training.valid_times, return_index=True, return_inverse=True)
    index = index.reshape(training.valid_times.shape)
    unique_observed = np.full((len(times), training.observed.shape[-1]), np.nan)
    for lead in range(len(LEAD_DAYS)):
        old = unique_observed[index[:, lead]]
        new = training.observed[:, lead]
        if np.any(np.isfinite(old) & np.isfinite(new) & (old != new)):
            raise ValueError("Conflicting observations for the same valid time and station")
        unique_observed[index[:, lead]] = np.where(np.isfinite(new), new, old)

    groups = training.groups.ravel()[first]
    climate = np.full((24, unique_observed.shape[1]), np.nan)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
        for group in np.unique(groups):
            climate[group] = np.nanmean(unique_observed[groups == group], axis=0)
    return climate


def paired(data, lead, which):
    forecast = data.forecast[which, lead].astype(np.float64, copy=False)
    observed = data.observed[which, lead].astype(np.float64, copy=False)
    mask = np.isfinite(observed) & np.isfinite(forecast).all(axis=-1)
    return forecast, observed, mask


def fit_additive(training, lapse):
    station_count = training.observed.shape[-1]
    count = np.zeros((len(LEAD_DAYS), 24, station_count), dtype=np.int64)
    residual = np.zeros((*count.shape, 2))
    for lead in range(len(LEAD_DAYS)):
        for group in np.unique(training.groups[:, lead]):
            which = training.groups[:, lead] == group
            forecast, observed, mask = paired(training, lead, which)
            errors = forecast - lapse[None, :, None] - observed[..., None]
            count[lead, group] = mask.sum(axis=0)
            residual[lead, group] = np.where(mask[..., None], errors, 0).sum(axis=0)

    province_count = count.sum(axis=2)
    if (province_count.sum(axis=1) == 0).any():
        raise ValueError("Training requires common valid pairs at every lead")
    province_sum = residual.sum(axis=2)
    lead_mean = province_sum.sum(axis=1) / province_count.sum(axis=1)[:, None]
    prior = np.broadcast_to(lead_mean[:, None], province_sum.shape).copy()
    np.divide(province_sum, province_count[..., None], out=prior,
              where=province_count[..., None] > 0)
    alpha = PARAMETERS["additive_pseudo_count"]
    return (residual + alpha * prior[:, :, None]) / (count[..., None] + alpha)


def anomalies(data, lead, lapse, additive, climate, which=slice(None)):
    forecast, observed, mask = paired(data, lead, which)
    groups = data.groups[which, lead]
    reference = climate[groups]
    if np.any(mask & ~np.isfinite(reference)):
        raise ValueError("At least one valid pair has no training station climatology")
    forecast_anomaly = forecast - lapse[None, :, None] - additive[lead, groups] - reference[..., None]
    return forecast, observed, mask, forecast_anomaly, observed - reference


def fit_linear(training, lapse, additive, climate):
    """Fit the province-wide slope and each candidate set of station coefficients."""
    province = []
    by_strength = {strength: [] for strength in PARAMETERS["affine_strength_candidates"]}
    for lead in range(len(LEAD_DAYS)):
        _, _, mask, x, y = anomalies(training, lead, lapse, additive, climate)
        x = np.where(mask[..., None], x, 0)
        y = np.where(mask, y, 0)[..., None]
        count = mask.sum(axis=0)[:, None]
        sx, sy = x.sum(axis=0), y.sum(axis=0)
        sxx, sxy = (x * x).sum(axis=0), (x * y).sum(axis=0)
        if (sxx.sum(axis=0) <= 0).any():
            raise ValueError("Training forecast anomalies must vary at every lead")
        slope = sxy.sum(axis=0) / sxx.sum(axis=0)
        province.append(slope)
        centered_xx = np.maximum(sxx - sx * sx / np.maximum(count, 1), 0)
        centered_xy = sxy - sx * sy / np.maximum(count, 1)
        variance = centered_xx.sum(axis=0) / count.sum()
        for strength, coefficients in by_strength.items():
            b = np.broadcast_to(slope, sxx.shape).copy()
            a = np.zeros_like(b)
            if strength is not None:
                penalty = strength * variance
                denominator = centered_xx + penalty
                np.divide(centered_xy + penalty * slope, denominator, out=b, where=denominator > 0)
                np.divide(sy - sx * b, count + strength, out=a, where=count + strength > 0)
            coefficients.append((a, b))
    return np.asarray(province), {key: np.asarray(value) for key, value in by_strength.items()}


def choose_strength(development, lapse, additive, climate, coefficients):
    total_scores = np.zeros(len(coefficients))
    for lead in range(len(LEAD_DAYS)):
        _, _, mask, x, y = anomalies(development, lead, lapse, additive, climate)
        if not mask.any():
            raise ValueError("Development requires common valid pairs at every lead")
        for index, value in enumerate(coefficients.values()):
            a, b = value[lead]
            errors = (a[None] + b[None] * x - y[..., None])[mask]
            total_scores[index] += np.sqrt(np.square(errors).mean(axis=0)).mean()
    mean_scores = total_scores / len(LEAD_DAYS)
    return list(coefficients)[int(np.argmin(mean_scores))], mean_scores.tolist()


def verify(data, lapse, additive, climate, province, affine):
    days, day_index = np.unique(data.starts.astype("datetime64[D]"), return_inverse=True)
    expected = days[0] + np.arange(2 * len(days)) * np.timedelta64(12, "h")
    if not np.array_equal(data.starts, expected):
        raise ValueError("Verification requires consecutive calendar days with both UTC cycles")
    names = ("direct", "fixed_lapse", "station_additive", "province_linear", "station_affine")
    sums = np.zeros((len(days), len(LEAD_DAYS), len(names), 2))
    counts = np.zeros((len(days), len(LEAD_DAYS)), dtype=np.int64)
    # Chunk along initializations to bound temporary arrays on large networks.
    for lead in range(len(LEAD_DAYS)):
        a, b = affine[lead]
        for first in range(0, len(data.starts), 256):
            subset = slice(first, first + 256)
            raw, observed, mask, x, y = anomalies(data, lead, lapse, additive, climate, subset)
            direct = raw - observed[..., None]
            errors = (direct, direct - lapse[None, :, None], x - y[..., None],
                      province[lead] * x - y[..., None], a[None] + b[None] * x - y[..., None])
            for index, error in enumerate(errors):
                squared = np.square(np.where(mask[..., None], error, 0))
                np.add.at(sums[:, lead, index], day_index[subset], squared.sum(axis=1))
            np.add.at(counts[:, lead], day_index[subset], mask.sum(axis=1))
    return names, sums, counts


def summarize(names, sums, counts):
    if (counts.sum(axis=0) <= 0).any():
        raise ValueError("Verification requires common valid pairs at every lead")
    daily_rmse = np.sqrt(sums.sum(axis=0) / counts.sum(axis=0)[:, None, None])
    report = {}
    for index, name in enumerate(names):
        daily = daily_rmse[:, index]
        row = {"daily_rmse_c": daily.tolist(), "daily_delta_c": np.diff(daily, axis=1).ravel().tolist()}
        for name_window, window in WINDOWS.items():
            rmse = daily[window].mean(axis=0)
            row[name_window] = {
                "rmse_c": rmse.tolist(),
                "delta_e1_minus_b0_c": float(rmse[1] - rmse[0]),
                "ci95_by_block_days_c": {},
            }
        report[name] = row

    days = len(counts)
    blocks = PARAMETERS["block_days"]
    if days < max(blocks):
        raise ValueError(f"Verification requires at least {max(blocks)} consecutive days for bootstrap")
    replicates = PARAMETERS["bootstrap_replicates"]
    seed = PARAMETERS["bootstrap_base_seed"]
    for block in blocks:
        rng = np.random.default_rng(seed if block == 5 else seed + block)
        size = (replicates, (days + block - 1) // block)
        offsets = rng.choice(days - block + 1, size=size)
        draws = (offsets[..., None] + np.arange(block)).reshape(replicates, -1)[:, :days]
        weights = np.asarray([np.bincount(draw, minlength=days) for draw in draws], dtype=float)
        sampled_counts = weights @ counts
        if (sampled_counts <= 0).any():
            raise ValueError("Insufficient common pairs in a bootstrap draw")
        sampled_sums = (weights @ sums.reshape(days, -1)).reshape(replicates, *sums.shape[1:])
        sampled_rmse = np.sqrt(sampled_sums / sampled_counts[..., None, None])
        delta = sampled_rmse[..., 1] - sampled_rmse[..., 0]
        if block == 5:
            intervals = np.quantile(delta, [0.025, 0.975], axis=0)
            for index, name in enumerate(names):
                report[name]["daily_ci95_5day_c"] = intervals[:, :, index].T.tolist()
        for name_window, window in WINDOWS.items():
            interval = np.quantile(delta[:, window].mean(axis=1), [0.025, 0.975], axis=0)
            for index, name in enumerate(names):
                report[name][name_window]["ci95_by_block_days_c"][str(block)] = interval[:, index].tolist()
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("training", "development", "verification", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    input_paths = (args.training, args.development, args.verification)
    if args.output.resolve() in {path.resolve() for path in input_paths}:
        parser.error("output must not overwrite an input archive")

    training, development, verification = map(read_pairs, input_paths)
    check_splits(training, development, verification)
    lapse = PARAMETERS["lapse_rate_c_per_m"] * training.elevation_difference
    climate = observed_climatology(training)
    additive = fit_additive(training, lapse)
    province, coefficients = fit_linear(training, lapse, additive, climate)
    strength, dev_scores = choose_strength(development, lapse, additive, climate, coefficients)
    names, sums, counts = verify(verification, lapse, additive, climate, province, coefficients[strength])
    output = {
        "models": ["B0", "E1"],
        "lead_hours": (LEAD_DAYS * 24).tolist(),
        "initializations": {"training": len(training.starts), "development": len(development.starts),
                            "verification": len(verification.starts)},
        "station_columns": training.observed.shape[-1],
        "affine_shrinkage_candidates": list(coefficients),
        "development_mean_rmse_c": dev_scores,
        "affine_shrinkage_selected": strength,
        "paired_station_times_by_lead": counts.sum(axis=0).tolist(),
        "products": summarize(names, sums, counts),
    }
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
