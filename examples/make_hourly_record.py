"""Render the hourly Archdale record and experiment splits without training."""

import json

import numpy as np
import pandas as pd
from make_readme_figures import BLUE, DATA, GRAY, INK, RED, ROOT, plt, save
from matplotlib.ticker import FuncFormatter


def read_record():
    """Use issue times as boundaries between right-closed hourly intervals."""
    run = json.loads((DATA / "hourly_run.json").read_text(encoding="utf-8"))
    record = pd.read_csv(ROOT / "data" / "hourly" / run["data"])
    record.index = pd.to_datetime(record.time_utc, utc=True)
    first = record.index[0] - pd.Timedelta(hours=1)
    boundaries = pd.DatetimeIndex(
        [
            first,
            pd.Timestamp(run["validation_issue"]),
            pd.Timestamp(run["test_issue"]),
            record.index[-1],
        ]
    )
    expected = pd.date_range(first, boundaries[-1], freq="h", inclusive="right")
    if not record.index.equals(expected):
        raise ValueError("Hourly target times must be continuous.")
    for key in ("observed_mm", "forecast_mm", "flow_m3s"):
        required = record.index > (boundaries[1] if key == "forecast_mm" else first)
        values = record[key].to_numpy()
        if not np.isfinite(values[required]).all() or (values[required] < 0).any():
            raise ValueError(f"Invalid measurements or forecasts in {key}.")
        if not np.isnan(values[~required]).all():
            raise ValueError("Expected no HRRR forecasts in the training rows.")
    names = ["Training", "Validation", "Test"]
    periods = []
    for name, left, right in zip(names, boundaries, boundaries[1:]):
        block = record.loc[(record.index > left) & (record.index <= right)]
        if len(block) != run["hours"][name.lower()]:
            raise ValueError(f"{name} length disagrees with hourly_run.json.")
        periods.append((left, right, name, block))
    return record, periods


def main():
    record, periods = read_record()
    first, last = periods[0][0], periods[-1][1]
    style = {
        "font.size": 7.6,
        "axes.labelsize": 7.5,
        "axes.linewidth": 0.55,
        "axes.edgecolor": GRAY,
        "path.simplify": False,
    }
    for axis in ("xtick", "ytick"):
        style.update(
            {
                axis + ".labelsize": 7,
                axis + ".color": INK,
                axis + ".major.size": 2.2,
                axis + ".major.width": 0.55,
                axis + ".major.pad": 2.8,
            }
        )

    with plt.rc_context(style):
        fig, (p, q) = plt.subplots(2, 1, sharex=True, figsize=(183 / 25.4, 112 / 25.4))
        fig.subplots_adjust(
            left=0.095, right=0.972, top=0.757, bottom=0.09, hspace=0.44
        )
        fig.text(
            0.028,
            0.944,
            "Little Sugar Creek at Archdale Drive",
            weight="bold",
            fontsize=10,
        )
        fig.text(
            0.972,
            0.944,
            "Charlotte, NC   ·   Feb–Sep 2024 (UTC)",
            ha="right",
            fontsize=8,
        )
        for ax, letter, title in [
            (p, "a", "Hourly rainfall"),
            (q, "b", "Observed hourly discharge   ·   USGS 02146507"),
        ]:
            ax.text(
                -0.082, 1.085, letter, weight="bold", fontsize=9, transform=ax.transAxes
            )
            ax.text(0, 1.085, title, weight="bold", fontsize=8, transform=ax.transAxes)
            ax.set_axisbelow(True)
            ax.grid(axis="y", lw=0.5, color="#E3EAED")
            for left, _, _, _ in periods[1:]:
                ax.axvline(left, color="#92A4B0", lw=0.7, ls=(0, (3, 2)), zorder=1)

        for left, right, name, block in periods:
            mid = left + (right - left) / 2
            axis = p.get_xaxis_transform()
            p.text(
                mid,
                1.345,
                f"{name}  ·  {len(block):,} h",
                ha="center",
                transform=axis,
                weight="bold",
            )
            p.plot(
                [left, right],
                [1.265] * 2,
                color=GRAY,
                lw=0.65,
                transform=axis,
                marker="|",
                ms=4.2,
                mew=0.65,
                clip_on=False,
            )

        # Both sets of stems start at zero. Direction identifies the source.
        for key, sign, color, label, x in [
            ("observed_mm", 1, BLUE, "↑  Rain gauges", 0.46),
            ("forecast_mm", -1, RED, "↓  HRRR forecast", 0.74),
        ]:
            rain = record[key].dropna()
            rain = rain[rain > 0]
            p.vlines(rain.index, 0, sign * rain, lw=0.82, color=color, zorder=3)
            p.text(x, 1.085, label, color=color, weight="bold", transform=p.transAxes)
        p.set_ylim(-50, 26)
        p.set_yticks([-40, -20, 0, 20])
        p.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):g}"))
        p.set_ylabel("Depth (mm)")
        p.tick_params(axis="x", bottom=False)
        p.spines["bottom"].set_visible(False)
        p.axhline(0, color=GRAY, lw=0.55)
        end_train = periods[0][1]
        p.fill_between([first, end_train], p.get_ylim()[0], 0, color="#F1F4F6", lw=0)
        p.text(
            first + (end_train - first) / 2,
            -25,
            "No HRRR input in training",
            ha="center",
            va="center",
            color="#4D616F",
        )

        q.plot(record.index, record.flow_m3s, color=INK, lw=0.84)
        q.plot(
            0.75, 1.117, "o", color=BLUE, ms=4.1, transform=q.transAxes, clip_on=False
        )
        q.text(0.767, 1.085, "Period maximum", transform=q.transAxes)
        q.set_ylabel("Flow (m³ s⁻¹)")
        q.set_ylim(0, 215)
        q.set_yticks([0, 50, 100, 150, 200])
        q.set_xlim(first, last)
        for _, _, _, block in periods:
            when = block.flow_m3s.idxmax()
            peak = block.flow_m3s.max()
            q.plot(when, peak, "o", ms=4.6, color=BLUE, mec="white", mew=0.65)
            q.annotate(
                f"{peak:.1f}  ·  {when.day} {when:%b}",
                (when, peak),
                (5, 0),
                textcoords="offset points",
                va="center",
                weight="bold",
            )
        ticks = pd.date_range(first, last, freq="MS")
        q.set_xticks(ticks, ticks.strftime("1 %b"))
        save(fig, "hourly_record")


if __name__ == "__main__":
    main()
