"""Draw the hourly example map offline with python examples/make_hourly_map.py.

USGS station coordinates and the unsimplified NHDPlusV2 basin outline are
public USGS data. The station names in hourly_sites.csv are abbreviated.
The NLDI outline includes the full local catchment (splitCatchment=false).
It is for orientation only. Rainfall uses the four pairs in prepare_archdale.py.

https://api.waterdata.usgs.gov/ogcapi/v1/collections/monitoring-locations/items?f=json&bbox=-80.91,35.13,-80.75,35.29&limit=1500
https://api.water.usgs.gov/nldi/linked-data/nwissite/USGS-02146507/basin?simplified=false
https://api.water.usgs.gov/docs/nldi/basin/
https://mesowest.utah.edu/html/hrrr/zarr_documentation/html/zarr_HowToDownload.html
"""

import csv
import json
from math import atan, atan2, cos, degrees, hypot, pi, radians, sin, tan

from make_readme_figures import (
    BLUE,
    DATA,
    GRAY,
    GREEN,
    INK,
    ORANGE,
    heading,
    plt,
    save,
)
from matplotlib.path import Path
from matplotlib.ticker import FuncFormatter
from prepare_archdale import GAUGES, OUTLET


def grid_center(x, y):
    """Inverse spherical Lambert conformal projection for zero-based HRRR indices."""
    phi = radians(38.5)
    n = sin(phi)
    rho0 = 6_371_229 * cos(phi) / n
    east = 3_000 * x - 2_697_520.142522
    south = rho0 - (3_000 * y - 1_587_306.152557)
    lon = -97.5 + degrees(atan2(east, south) / n)
    factor = (rho0 / hypot(east, south)) ** (1 / n)
    lat = degrees(2 * atan(tan(pi / 4 + phi / 2) * factor) - pi / 2)
    return lon, lat


def distance(a, b):
    """Great-circle distance in km on the HRRR sphere."""
    x, y = map(radians, a)
    u, v = map(radians, b)
    h = sin((v - y) / 2) ** 2 + cos(y) * cos(v) * sin((u - x) / 2) ** 2
    return 2 * 6371.229 * atan2(h**0.5, (1 - h) ** 0.5)


def read_sites():
    geo = json.loads((DATA / "hourly_basin.geojson").read_text(encoding="utf-8"))
    (ring,) = geo["features"][0]["geometry"]["coordinates"]
    boundary = Path(ring)
    with (DATA / "hourly_sites.csv").open(encoding="utf-8", newline="") as stream:
        sites = {row["site"]: row for row in csv.DictReader(stream)}
    outlet = sites.pop("Archdale")
    if outlet["usgs_id"] != f"USGS-{OUTLET}" or set(sites) != {
        f"CRN-{k}" for k in GAUGES
    }:
        raise ValueError("Map sites and hourly data inputs disagree")
    pairs = []
    for site, row in sites.items():
        xy = float(row["longitude"]), float(row["latitude"])
        x, y = int(row["hrrr_x"]), int(row["hrrr_y"])
        center = grid_center(x, y)
        station = row["usgs_id"].removeprefix("USGS-")
        if GAUGES[site[4:]] != (station, f"r_{x}_{y}"):
            raise ValueError(f"Inconsistent HRRR pairing for {site}")
        if any(
            distance(xy, grid_center(x + i, y + j)) < distance(xy, center)
            for i in (-1, 0, 1)
            for j in (-1, 0, 1)
        ):
            raise ValueError(f"A nearer HRRR cell exists for {site}")
        if not boundary.contains_points([xy, center]).all():
            raise ValueError(f"Check the location of {site} and its HRRR center")
        pairs.append((site, xy, center, x, y))
    return ring, (float(outlet["longitude"]), float(outlet["latitude"])), pairs


def main():
    ring, outlet, pairs = read_sites()
    fig = plt.figure(figsize=(11.8, 7.9))
    heading(
        fig,
        "Little Sugar Creek at Archdale Drive",
        "Charlotte, North Carolina  /  USGS 02146507  /  Hourly rainfall and streamflow",
    )
    ax = fig.add_axes([0.085, 0.14, 0.42, 0.66])
    ax.set_xlim(-80.905, -80.705)
    ax.set_ylim(35.122, 35.305)
    ax.set_aspect(1 / cos(radians(35.21)))
    ax.set_xticks([-80.88, -80.83, -80.78, -80.73])
    ax.set_yticks([35.15, 35.18, 35.21, 35.24, 35.27, 35.30])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{-x:.2f}°W"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.2f}°N"))
    ax.set_axisbelow(True)
    ax.grid(color="#E5EBEF", lw=0.8)
    ax.tick_params(length=3)
    ax.fill(*zip(*ring), facecolor="#E5F2F8", edgecolor=BLUE, lw=1.25)
    ax.plot(*outlet, "v", color=BLUE, ms=11, mec="white", zorder=4)
    ax.annotate(
        "Archdale",
        outlet,
        (10, 17),
        textcoords="offset points",
        ha="center",
        va="center",
        weight="bold",
        color=BLUE,
        fontsize=11,
    )
    offsets = {
        "CRN-19": (2, -18),
        "CRN-66": (5, -13),
        "CRN-15": (8, 8),
        "CRN-09": (-6, 11),
    }
    for site, xy, center, _, _ in pairs:
        ax.plot(*zip(xy, center), color=GRAY, lw=1.5, zorder=2)
        ax.plot(*center, "s", color=ORANGE, ms=8, mec="white", zorder=3)
        ax.plot(*xy, "o", color=GREEN, ms=9, mec="white", zorder=4)
        dx, dy = offsets[site]
        ax.annotate(
            site,
            xy,
            (dx, dy),
            textcoords="offset points",
            ha="right" if dx < 0 else "left",
            va="center",
            weight="bold",
            fontsize=11,
            color=INK,
        )
    # The scale is drawn at the latitude where its length was calculated.
    x0, y0 = -80.760, 35.139
    width = degrees(3 / (6371.229 * cos(radians(y0))))
    ax.plot([x0, x0 + width], [y0, y0], color=INK, lw=1.5, marker="|", ms=7)
    ax.text(x0 + width / 2, y0 + 0.004, "3 km", ha="center", fontsize=10)

    key = fig.add_axes([0.56, 0.14, 0.39, 0.66])
    key.set(xlim=(0, 1), ylim=(0, 1))
    key.axis("off")
    key.text(0, 0.98, "Observation network", fontsize=14, weight="bold", va="top")
    symbols = [
        ("v", BLUE, "USGS stream gauge"),
        ("o", GREEN, "USGS rain gauge"),
        ("s", ORANGE, "HRRR grid center"),
        ("s", "#E5F2F8", "USGS NLDI basin outline"),
    ]
    for i, (mark, color, text) in enumerate(symbols):
        y = 0.87 - i * 0.08
        edge = BLUE if i == 3 else "white"
        key.plot(0.02, y, mark, color=color, mec=edge, ms=11)
        key.text(0.08, y, text, va="center")

    key.text(0, 0.51, "Rain gauges and nearest HRRR cells", weight="bold", fontsize=14)
    for x, label in zip([0, 0.32, 0.99], ["Gauge", "Grid (x, y)", "Distance (km)"]):
        key.text(x, 0.417, label, color=GRAY, ha="right" if x > 0.9 else "left")
    key.axhline(0.39, color="#BCC7CE", lw=1)
    for i, (site, xy, center, x, y) in enumerate(pairs):
        yrow = 0.325 - i * 0.083
        key.text(0, yrow, site, weight="bold")
        key.text(0.32, yrow, f"({x}, {y})")
        key.text(0.99, yrow, f"{distance(xy, center):.2f}", ha="right")
    key.text(
        0,
        0,
        "Grid indices start at zero. Distances are to cell centers.",
        fontsize=10.5,
        color=GRAY,
    )
    fig.text(
        0.055,
        0.035,
        "The NLDI outline includes the entire local catchment containing the stream gauge.",
        fontsize=11,
        color=GRAY,
    )
    save(fig, "hourly_sites")


if __name__ == "__main__":
    main()
