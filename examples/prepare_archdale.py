"""Build the hourly public example from approved USGS samples and HRRR tiles.

Run examples/fetch_archdale_hrrr.py first. All times here denote UTC hour ends.
"""

import argparse
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

GAUGES = {
    "19": ("351132080504145", "r_1402_452"),
    "66": ("351229080480145", "r_1403_453"),
    "15": ("351320080502645", "r_1402_453"),
    "09": ("351414080463245", "r_1404_454"),
}
OUTLET = "02146507"
API = "https://api.waterdata.usgs.gov/ogcapi/v0/collections/continuous/items"
FIRST = pd.Timestamp("2024-02-01", tz="UTC")
LAST = pd.Timestamp("2024-10-01", tz="UTC")
VALID = pd.Timestamp("2024-05-01", tz="UTC")


def read_month(cache, station, month):
    path = cache / f"{station}_{month:02d}.csv"
    code = "00060" if station == OUTLET else "00045"
    url = (
        f"{API}?monitoring_location_id=USGS-{station}&parameter_code={code}"
        f"&datetime=2024-{month:02d}-01T00:00:00Z/2024-{month + 1:02d}-01T00:00:00Z"
        "&limit=10000&f=csv"
    )
    if not path.exists():
        for attempt in range(4):
            try:
                with urlopen(url, timeout=90) as response:
                    raw = response.read()
                if b"approval_status" not in raw[:300]:
                    raise ValueError("No USGS samples")
                path.write_bytes(raw)
                break
            except (OSError, ValueError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    frame = pd.read_csv(path, dtype=str)
    unit = "ft^3/s" if station == OUTLET else "in"
    if (
        len(frame) >= 10000
        or not frame.monitoring_location_id.eq("USGS-" + station).all()
        or not frame.parameter_code.eq(code).all()
        or not frame.unit_of_measure.eq(unit).all()
    ):
        raise ValueError(f"Verify USGS station, units or pagination in {path}")
    approved = frame.loc[frame.approval_status == "Approved"]
    return pd.Series(
        approved.value.to_numpy(float), index=pd.to_datetime(approved.time, utc=True)
    )


def observations(cache, station):
    raw = pd.concat([read_month(cache, station, m) for m in range(2, 10)])
    repeated = raw[raw.index.duplicated(keep=False)]
    if repeated.groupby(level=0).nunique().gt(1).any():
        raise ValueError(f"Conflicting observations at {station}")
    raw = raw[~raw.index.duplicated()]
    times = pd.date_range(FIRST, LAST, freq="5min", inclusive="right")
    series = raw.reindex(times)
    if (series < 0).any():
        raise ValueError(f"Negative measurement at {station}")
    print(station, "missing 5-minute intervals", int(series.isna().sum()))
    return series.resample("h", closed="right", label="right")


def prepare(cache, hrrr):
    cache.mkdir(exist_ok=True, parents=True)
    discharge = observations(cache, OUTLET)
    df = pd.DataFrame(
        {"flow_m3s": discharge.mean() * 0.028316846592, "n_flow": discharge.count()}
    )
    if df.n_flow.min() < 10:
        raise ValueError("Insufficient discharge samples for an hourly mean")
    gauge = {}
    for key, (station, _) in GAUGES.items():
        gauge[key] = observations(cache, station).sum(min_count=12) * 25.4
    gauge = pd.DataFrame(gauge)
    df["n_rain"] = gauge.count(axis=1)
    if df.n_rain.min() < 2:
        raise ValueError("Fewer than two complete rain gauges")
    df["observed_mm"] = gauge.mean(axis=1)

    fc = pd.read_csv(hrrr)
    fc.index = pd.to_datetime(fc.valid_at_utc, utc=True)
    fc = fc.loc[df.index[df.index > VALID]]
    if not fc.status.isin(["ok", "fallback"]).all() or not fc.index.is_unique:
        raise ValueError("Invalid HRRR source or overlapping forecasts")
    df["run_utc"] = fc.hrrr_init_utc
    df["ready_utc"] = fc.grib_ready_utc
    df["source_status"] = fc.status
    df["hrrr_lead_h"] = fc.hrrr_lead_h.astype("Int64")
    df["forecast_mm"] = fc[[cell for _, cell in GAUGES.values()]].mean(
        axis=1, skipna=False
    )
    df.index.name = "time_utc"
    if not np.isfinite(df.loc[fc.index, "forecast_mm"]).all():
        raise ValueError("Incomplete HRRR rainfall")
    for key in GAUGES:
        df["crn" + key + "_mm"] = gauge[key]
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("runs/usgs"))
    parser.add_argument("--hrrr", type=Path, default=Path("runs/charlotte_3h.csv"))
    parser.add_argument("--out", type=Path, default=Path("data/hourly/archdale.csv"))
    args = parser.parse_args()
    frame = prepare(args.cache, args.hrrr)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.out, date_format="%Y-%m-%dT%H:%M:%SZ", float_format="%.6f")
    print(len(frame), "hours.", args.out)
