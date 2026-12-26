"""Hourly hydrographs and independent, rainfall-defined flood windows."""

import numpy as np

from ..metrics import scores


def events(flow, rain, threshold):
    """Select windows once from observations. Never split on predicted peaks."""
    flow = np.asarray(flow).ravel()
    rain = np.asarray(rain).ravel()
    if flow.shape != rain.shape:
        raise ValueError("Flow and rain must cover the same hours.")
    wet = np.flatnonzero(rain >= 0.25)
    windows = []
    for storm in np.split(wet, np.flatnonzero(np.diff(wet) > 6) + 1):
        if not len(storm) or rain[storm[0] : storm[-1] + 1].sum() < 2.0:
            continue
        start = max(0, int(storm[0]) - 2)
        stop = min(len(flow), int(storm[-1]) + 11)
        if windows and start < windows[-1].stop:
            start = windows.pop().start
        windows.append(slice(start, stop))
    return [w for w in windows if flow[w].max() >= threshold and np.ptp(flow[w]) > 0]


def peaks(obs, pred, windows):
    """First maxima in each window. Positive timing errors indicate late peaks."""
    obs, pred = np.asarray(obs).ravel(), np.asarray(pred).ravel()
    for w in windows:
        i = w.start + int(np.argmax(obs[w]))
        j = w.start + int(np.argmax(pred[w]))
        yield {
            "start": w.start,
            "end": w.stop - 1,
            "observed_index": i,
            "forecast_index": j,
            "observed_peak": float(obs[i]),
            "forecast_peak": float(pred[j]),
            "peak_error_pct": float(100 * (pred[j] / obs[i] - 1)),
            "time_error_h": j - i,
        }


def metrics(obs, pred, events):
    obs, pred = np.asarray(obs).ravel(), np.asarray(pred).ravel()
    result = scores(obs, pred)
    rows = list(peaks(obs, pred, events))

    def absolute(key):
        return float(np.mean([abs(r[key]) for r in rows])) if rows else None

    return {
        "rmse_m3s": result["rmse"],
        "mae_m3s": result["mae"],
        "nse": result["nse"],
        "events": len(rows),
        "peak_mape_pct": absolute("peak_error_pct"),
        "peak_time_mae_h": absolute("time_error_h"),
    }
