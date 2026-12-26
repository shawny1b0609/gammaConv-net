"""Train hourly GammaConv-Net and replay held-out floods with archived rain."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .assimilation import GammaFilter, RainErrors
from .fit import fit
from .metrics import events, metrics, peaks
from .model import HISTORY, GammaCache

MODELS = ("persistence", "fixed", "capped", "rain_only", "gamma_only", "joint")
HOUR = pd.Timedelta(hours=1)


def read_data(path, validation, test):
    """Dates are issue times. A target timestamp labels the hour just ended."""
    df = pd.read_csv(path)
    df.index = pd.to_datetime(df.time_utc, utc=True)
    if not df.index.floor("h").equals(df.index):
        raise ValueError("Target times must be whole UTC hours.")
    if not df.index.to_series().diff().iloc[1:].eq(HOUR).all():
        raise ValueError("The hourly time axis must be complete and increasing.")
    i, j = [
        int(df.index.searchsorted(pd.to_datetime(s, utc=True), side="right"))
        for s in (validation, test)
    ]
    if not HISTORY + 3 <= i <= j - 6 or j > len(df) - 3:
        raise ValueError("Expected disjoint training, validation and test intervals.")
    if (j - i) % 3 or (len(df) - j) % 3:
        raise ValueError("Validation and test must contain complete 3 h blocks.")
    for values in (df[["flow_m3s", "observed_mm"]], df.forecast_mm.iloc[i:]):
        if not np.isfinite(values.to_numpy()).all() or (values.to_numpy() < 0).any():
            raise ValueError("Incomplete or negative rainfall/discharge.")
    for start, stop in ((i, j), (j, len(df))):
        fc = df.iloc[start:stop]
        run = pd.to_datetime(fc.run_utc, utc=True)
        ready = pd.to_datetime(fc.ready_utc, utc=True)
        earliest = fc.index[::3].repeat(3) - HOUR
        if not ((run <= ready) & (ready <= earliest)).all():
            raise ValueError("A meteorological forecast postdates its issue.")
        if np.any(np.ptp(run.array.asi8.reshape(-1, 3), axis=1)):
            raise ValueError("A three-hour forecast crosses meteorological runs.")
    return df, i, j


def replay(frame, start, net, scales, errors, seed):
    """Fixed weights, sequential release of newly observed inputs."""
    h = net.horizon
    values = frame[["flow_m3s", "observed_mm"]].to_numpy(dtype=float)
    idx = np.arange(start, len(frame), h)
    past = values[idx[:, None] + np.arange(-HISTORY, 0)]
    forecasts = frame.forecast_mm.to_numpy()[start:].reshape(-1, h)
    cache = GammaCache(net, past, scales)
    filt = GammaFilter(cache.alpha0, cache.beta0, errors.covariance, seed)
    zeros = np.zeros((1, 2))
    rows = []
    for i, begin in enumerate(idx):
        issue = frame.index[begin] - HOUR
        updated = False
        if i:
            measured = past[i, -h:, 1]
            prior = forecasts[i - 1]
            updated = filt.update(past[i - 1, :, 1], prior, measured)
        rain = forecasts[i]
        corrected = errors.correct(rain, past[i, -1, 1])
        # Evaluate at the log-ensemble center. This avoids confounding a change
        # in routing parameters with Monte Carlo averaging of discharge.
        z = filt.z.mean(0, keepdims=True)
        alpha, beta = filt.base * np.exp(z[0])
        estimates = {
            "persistence": np.full(h, past[i, -1, 0]),
            "fixed": cache.predict(i, rain, zeros)[0],
            "capped": cache.predict(i, np.minimum(rain, errors.limit), zeros)[0],
            "rain_only": cache.predict(i, corrected, zeros)[0],
            "gamma_only": cache.predict(i, rain, z)[0],
            "joint": cache.predict(i, corrected, z)[0],
        }
        for k in range(h):
            rows.append(
                {
                    "issued_at_utc": issue.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "time_utc": frame.time_utc.iat[begin + k],
                    "horizon": h,
                    "lead_h": k + 1,
                    "observed_mm": values[begin + k, 1],
                    "forecast_mm": rain[k],
                    "adjusted_mm": corrected[k],
                    "observed_m3s": values[begin + k, 0],
                    "alpha": alpha,
                    "beta": beta,
                    "alpha0": cache.alpha0,
                    "beta0": cache.beta0,
                    "updated": updated,
                    **{name: array[k] for name, array in estimates.items()},
                }
            )
    return pd.DataFrame(rows)


def evaluate(prediction, threshold):
    h = int(prediction.horizon.iat[0])
    obs = prediction.observed_m3s.to_numpy()
    spans = events(obs, prediction.observed_mm, threshold)
    # Restrict both peaks to the same issue grid for fixed-lead comparisons.
    support = np.flatnonzero(prediction.lead_h.to_numpy() == h)
    end_windows = {}
    for n, span in enumerate(spans, 1):
        window = slice(*np.searchsorted(support, [span.start, span.stop]))
        if window.stop > window.start and obs[support[window]].max() > 0:
            end_windows[n] = window
    end_spans = list(end_windows.values())
    peak_indices = [w.start + int(np.argmax(obs[w])) for w in spans]
    table, floods = [], []
    for name in MODELS:
        pred = prediction[name].to_numpy()
        score = metrics(obs, pred, spans)
        end = metrics(obs[support], pred[support], end_spans)
        aligned = np.abs(pred[peak_indices] / obs[peak_indices] - 1)
        table.append(
            dict(
                horizon=h,
                model=name,
                **score,
                at_peak_mape_pct=float(100 * aligned.mean()) if spans else None,
                endpoint_nse=end["nse"],
                endpoint_rmse_m3s=end["rmse_m3s"],
                endpoint_peak_mape_pct=end["peak_mape_pct"],
                endpoint_peak_time_mae_h=(
                    None if not end_spans else h * end["peak_time_mae_h"]
                ),
            )
        )
        sampled = dict(zip(end_windows, peaks(obs[support], pred[support], end_spans)))
        for n, row in enumerate(peaks(obs, pred, spans), 1):
            k = row["observed_index"]
            row["issued_for_observed_peak"] = prediction.issued_at_utc.iat[k]
            row["lead_at_observed_peak_h"] = int(prediction.lead_h.iat[k])
            row["flow_at_observed_peak"] = pred[k]
            row["issued_for_forecast_peak"] = prediction.issued_at_utc.iat[
                row["forecast_index"]
            ]
            if n in sampled:
                point = sampled[n]
                for key in ("observed_peak", "forecast_peak", "peak_error_pct"):
                    row["endpoint_" + key] = point[key]
                row["endpoint_time_error_h"] = h * point["time_error_h"]
                for key in ("observed", "forecast"):
                    i = support[point[key + "_index"]]
                    row[f"endpoint_{key}_time"] = prediction.time_utc.iat[i]
            for key in ("start", "end", "observed_index", "forecast_index"):
                row[key.replace("_index", "_time")] = prediction.time_utc.iat[
                    row.pop(key)
                ]
            floods.append(dict(horizon=h, model=name, event=f"E{n:02}", **row))
    return table, floods


def paired_changes(events, seed=42):
    """Descriptive paired resampling of floods, keeping the same cases together."""
    for h, group in events.groupby("horizon"):
        for key in ("peak_error_pct", "time_error_h"):
            table = group.pivot(index="event", columns="model", values=key).abs()
            diff = (table.joint - table.fixed).to_numpy()
            sample = np.random.default_rng(seed).choice(diff, size=(10000, len(diff)))
            lo, hi = np.quantile(sample.mean(axis=1), [0.025, 0.975])
            yield {
                "horizon": h,
                "metric": key,
                "lower_error": sum(diff < 0),
                "ties": sum(diff == 0),
                "higher_error": sum(diff > 0),
                "mean_difference": diff.mean(),
                "q025": lo,
                "q975": hi,
            }


def rain_statistics(prediction, period):
    rows = []
    for lead, group in prediction.groupby("lead_h"):
        for source in ("forecast_mm", "adjusted_mm"):
            rain = group[source].to_numpy()
            obs = group.observed_mm.to_numpy()
            e = rain - obs
            wet = (obs >= 0.25) | (group.forecast_mm.to_numpy() >= 0.25)
            rows.append(
                {
                    "period": period,
                    "horizon": int(group.horizon.iat[0]),
                    "lead_h": lead,
                    "source": source,
                    "n": len(obs),
                    "bias_mm": e.mean(),
                    "mae_mm": np.abs(e).mean(),
                    "rmse_mm": np.sqrt(np.mean(e**2)),
                    "p95_abs_error_mm": np.quantile(abs(e), 0.95),
                    "wet_union_n": wet.sum(),
                    "wet_mae_mm": np.abs(e[wet]).mean() if wet.any() else None,
                    "hits": ((obs >= 0.25) & (rain >= 0.25)).sum(),
                    "misses": ((obs >= 0.25) & (rain < 0.25)).sum(),
                    "false_alarms": ((obs < 0.25) & (rain >= 0.25)).sum(),
                }
            )
    return rows


def run(data, out, validation, test, epochs, seed):
    torch.set_num_threads(1)
    df, i, j = read_data(data, validation, test)
    out.mkdir(exist_ok=True, parents=True)
    record = {
        "data": Path(data).name,
        "validation_issue": validation,
        "test_issue": test,
        "hours": {"training": i, "validation": j - i, "test": len(df) - j},
        "epochs": epochs,
        "seed": seed,
        "horizons": {},
    }
    predictions, scores, floods, rain = [], [], [], []
    for h in (1, 3):
        training_data = df[["flow_m3s", "observed_mm"]].iloc[:j].to_numpy()
        archive = df.forecast_mm.to_numpy()[i:j].reshape(-1, h)
        obs = df.observed_mm.to_numpy()[i:j].reshape(-1, h)
        net, scales, summary = fit(training_data, i, h, archive, epochs, seed)
        errors = RainErrors.calibrate(df.observed_mm.iloc[:i], obs, archive)
        settings = {**asdict(errors), "covariance": errors.covariance.tolist()}
        torch.save(
            {
                "weights": net.state_dict(),
                "horizon": h,
                "scales": scales,
                "errors": settings,
            },
            out / f"h{h}.pt",
        )
        summary.update(scales=scales, rain_errors=settings)
        record["horizons"][str(h)] = summary
        test_frame = replay(df, j, net, scales, errors, seed)
        predictions.append(test_frame)
        rows, detail = evaluate(test_frame, summary["peak_threshold_m3s"])
        scores.extend(rows)
        floods.extend(detail)
        rain.extend(rain_statistics(test_frame, "test"))
        print(
            f"H{h}: epoch {summary['selected_epoch']}, {len(test_frame)} test hours, "
            f"{rows[0]['events']} floods",
            flush=True,
        )
    (out / "run.json").write_text(
        json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    changes = list(paired_changes(pd.DataFrame(floods))) if floods else []
    for name, table in (
        ("predictions", pd.concat(predictions)),
        ("scores", scores),
        ("events", floods),
        ("paired", changes),
        ("rain_errors", rain),
    ):
        pd.DataFrame(table).to_csv(
            out / f"hourly_{name}.csv", index=False, float_format="%.9g"
        )
    return pd.DataFrame(scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/hourly/archdale.csv"))
    parser.add_argument("--out", type=Path, default=Path("runs/hourly"))
    parser.add_argument("--validation", default="2024-05-01T00:00Z")
    parser.add_argument("--test", default="2024-07-01T00:00Z")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    print(run(**vars(parser.parse_args())).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
