"""Rebuild the Charlotte/Archdale hourly HRRR forecast table (Python 3.11).

    python -m pip install numcodecs
    python examples/fetch_archdale_hrrr.py --output runs/charlotte_3h.csv --cache runs/hrrr

Omit --cache for a one-pass download. Use --stop 2024-05-01T03 for one block.
The default covers 1,224 three-hour blocks from May through September 2024.
Use --interval 12 for 307 full blocks starting at 2024-04-30 15:00 UTC.
All times are UTC. Rain is the previous hour's total in mm at valid_at_utc.
The 42 columns r_X_Y are zero-based HRRR grid indices around the basin.

Each issue uses leads 04-06 from HRRR initialized three hours earlier. A late
source shifts the entire block to an earlier model run and marks it fallback.
The latest NOAA GRIB2 S3 modification time checks source availability. Utah's
Zarr copy may have been repacked later. Its timestamp is reported separately.

https://registry.opendata.aws/noaa-hrrr-pds/
https://mesowest.utah.edu/html/hrrr/zarr_documentation/html/zarr_variables.html
"""

import argparse
import csv
import json
import math
import struct
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

HOUR = timedelta(hours=1)
GRID = [(x, y) for y in range(450, 457) for x in range(1400, 1406)]
HEADER = [
    "issued_at_utc",
    "valid_at_utc",
    "lead_h",
    "hrrr_init_utc",
    "hrrr_lead_h",
    "grib_ready_utc",
    "status",
    "zarr_modified_utc",
] + [f"r_{x}_{y}" for x, y in GRID]


def iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def get(url):
    for attempt in range(3):
        try:
            with urlopen(url, timeout=40) as response:
                return response.read(), response.headers.get("Last-Modified")
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def fetch(init, cache, decompress):
    if cache:
        meta = cache / f"{init:%Y%m%d%H}.json"
        tile = meta.with_suffix(".blosc")
        if meta.exists() and tile.exists():
            return json.loads(meta.read_text(encoding="utf-8")), tile.read_bytes()

    prefix = f"hrrr.{init:%Y%m%d}/conus/hrrr.t{init:%H}z.wrfsfcf"
    bucket = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com/"
    xml, _ = get(f"{bucket}?list-type=2&prefix={prefix}")
    stamps = {
        o.findtext("{*}Key"): o.findtext("{*}LastModified")
        for o in ET.fromstring(xml).findall("{*}Contents")
    }
    var = "APCP_1hr_acc_fcst"
    base = (
        f"https://hrrrzarr.s3.amazonaws.com/sfc/{init:%Y%m%d}/"
        f"{init:%Y%m%d_%H}z_fcst.zarr/surface/{var}"
    )
    axis, _ = get(f"{base}/forecast_period/0")
    url = f"{base}/surface/{var}/0.3.9"
    raw, modified = get(url)
    info = {
        "hrrr_init_utc": iso(init),
        "url": url,
        "zarr_last_modified": modified,
        "hours": [h for (h,) in struct.iter_unpack("<q", decompress(axis))],
        "grib_last_modified": [
            stamps.get(f"{prefix}{i:02d}.grib2") for i in range(1, 49)
        ],
    }
    if cache:
        tile.write_bytes(raw)
        meta.write_text(json.dumps(info), encoding="utf-8")
    return info, raw


class Unavailable(Exception):
    """An archive is missing or its source did not arrive by the issue time."""


def rows(issue, interval, lag, info, data):
    init = issue - lag * HOUR
    n = 48 if init.hour % 6 == 0 else 18
    if info["hrrr_init_utc"] != iso(init) or info["hours"] != list(range(1, n + 1)):
        raise ValueError(f"Unexpected forecast time axis at {init}")
    times = info["grib_last_modified"][lag : lag + interval]
    if len(times) != interval or not all(times):
        raise Unavailable(f"Missing NOAA source at {init}")
    ready = max(map(datetime.fromisoformat, times))
    if ready > issue:
        raise Unavailable(f"Source arrived after issue at {issue}")
    modified = parsedate_to_datetime(info["zarr_last_modified"])
    status = "ok" if lag == 3 else "fallback"
    # The Zarr surface archive switched from float16 to float32 during 2024.
    cells = n * 150 * 150
    fmt = {2 * cells: "<e", 4 * cells: "<f"}[len(data)]
    for h in range(lag + 1, lag + interval + 1):
        values = []
        for x, y in GRID:
            index = ((h - 1) * 150 + y % 150) * 150 + x % 150
            value = struct.unpack_from(fmt, data, index * struct.calcsize(fmt))[0]
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid rain at {init}, lead {h}, grid {x},{y}")
            values.append(value)
        yield [
            iso(issue),
            iso(init + h * HOUR),
            h - lag,
            iso(init),
            h,
            iso(ready),
            status,
            iso(modified),
            *values,
        ]


def block(issue, interval, cache, decompress):
    for lag in (3, 3 + interval, 3 + 2 * interval):
        try:
            info, raw = fetch(issue - lag * HOUR, cache, decompress)
            return list(rows(issue, interval, lag, info, decompress(raw)))
        except HTTPError as e:
            if e.code != 404:
                raise
        except Unavailable as e:
            print(e)
    raise Unavailable(f"No complete forecast available by {iso(issue)}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--interval", type=int, choices=(3, 12), default=3)
    parser.add_argument("--output", type=Path, help="CSV path under runs/ by default")
    parser.add_argument("--cache", type=Path, help="optional local directory for reuse")
    parser.add_argument("--stop", default="2024-10-01", help="exclusive UTC issue time")
    args = parser.parse_args()
    try:
        from numcodecs import blosc
    except ImportError:
        parser.error(
            "Install the optional decoder with python -m pip install numcodecs"
        )
    blosc.set_nthreads(1)
    issue = datetime(2024, 5, 1, tzinfo=timezone.utc)
    if args.interval == 12:
        issue -= 9 * HOUR
    stop = datetime.fromisoformat(args.stop)
    if stop.tzinfo is None:
        stop = stop.replace(tzinfo=timezone.utc)
    if stop <= issue:
        parser.error("--stop must be later than the first issue")
    if args.output is None:
        name = "charlotte_3h.csv" if args.interval == 3 else "charlotte_hrrr.csv"
        args.output = Path("runs") / name
    if args.cache:
        args.cache.mkdir(parents=True, exist_ok=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_suffix(args.output.suffix + ".part")
    with partial.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        while issue < stop:
            forecast = block(issue, args.interval, args.cache, blosc.decompress)
            writer.writerows(forecast)
            print(iso(issue), forecast[0][6], flush=True)
            issue += args.interval * HOUR
    partial.replace(args.output)
    print(args.output)


if __name__ == "__main__":
    main()
