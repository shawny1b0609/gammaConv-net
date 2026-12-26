"""Compare every held-out flood on a common observed-peak time axis."""

from string import ascii_lowercase

import pandas as pd
from make_readme_figures import BLUE, DATA, GRAY, INK, RED, plt, save
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

OBS = "#162837"
RULE = "#b5c4cc"


def hydrograph(ax, event, hourly, blocks, letter):
    s = blocks.loc[event.start : event.end]
    t = (s.index - event.observed_time) / pd.Timedelta(hours=1)
    q1 = hourly.loc[s.index, "joint"]
    q3 = s.joint
    ax.axvline(0, color=RULE, lw=0.7, zorder=0)
    ax.plot(t, s.observed_m3s, color=OBS, lw=1.35, solid_capstyle="round")
    ax.plot(t, q1, color=BLUE, lw=1.12, ls=(0, (3, 1.5)))
    ax.plot(t, q3, color=RED, lw=0.95)
    end = s.lead_h.eq(3)
    ax.plot(t[end], q3[end], "o", ms=2.8, mfc="white", mec=RED, mew=0.85)
    ax.set_xlim(t.min() - 0.5, t.max() + 0.5)
    ax.set_ylim(0, max(s.observed_m3s.max(), q1.max(), q3.max()) * 1.12)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
    ax.set_title(f"({letter})  {event.event}", loc="left", pad=4)
    ax.text(
        1,
        1.05,
        event.observed_time.strftime("%d %b  %H UTC"),
        ha="right",
        va="bottom",
        transform=ax.transAxes,
        fontsize=7.7,
        color=GRAY,
    )


def peak_pairs(ax, events, hourly):
    """Log axes give the same visual weight to equal relative errors."""
    ax.set_title("(o)  Event maxima", loc="left", pad=4)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.plot([7, 245], [7, 245], color=RULE, lw=0.85, zorder=0)
    q1 = [hourly.loc[e.start : e.end, "joint"].max() for e in events.itertuples()]
    ax.scatter(events.observed_peak, q1, marker="^", s=13, c=BLUE, linewidths=0)
    ax.scatter(
        events.observed_peak,
        events.forecast_peak,
        marker="o",
        s=17,
        edgecolor=RED,
        linewidths=0.85,
        facecolor="none",
    )
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks([10, 30, 100, 200], labels=["10", "30", "100", "200"])
        axis.set_ticks([], minor=True)
    ax.set_xlim(7, 245)
    ax.set_ylim(7, 245)
    ax.set_ylabel("Forecast", fontsize=8, labelpad=1)
    ax.set_xlabel("Observed (m³ s⁻¹)", fontsize=8, labelpad=2)
    ax.legend(
        handles=[
            Line2D([], [], color=BLUE, marker="^", lw=0, ms=3.5, label="1 h"),
            Line2D(
                [], [], color=RED, marker="o", lw=0, ms=3.5, mfc="white", label="3 h"
            ),
        ],
        loc="upper left",
        frameon=False,
        borderaxespad=0.12,
        handlelength=0.7,
        handletextpad=0.3,
        fontsize=7,
        labelspacing=0.25,
    )


def main():
    pred = pd.read_csv(DATA / "hourly_predictions.csv", parse_dates=["time_utc"])
    hourly, blocks = [pred[pred.horizon.eq(h)].set_index("time_utc") for h in (1, 3)]
    events = pd.read_csv(
        DATA / "hourly_events.csv", parse_dates=["observed_time", "start", "end"]
    )
    events = events.query("horizon == 3 and model == 'joint'").sort_values("start")
    if len(events) != 14 or not hourly.index.equals(blocks.index):
        raise ValueError("Expected the two aligned Archdale series and 14 test events.")
    with plt.rc_context(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 7.3,
            "ytick.labelsize": 7.3,
            "axes.linewidth": 0.58,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.edgecolor": "#657988",
        }
    ):
        fig, axes = plt.subplots(5, 3, figsize=(7.48, 8.5))
        fig.subplots_adjust(
            left=0.085, right=0.98, top=0.929, bottom=0.063, wspace=0.36, hspace=0.62
        )
        for ax in axes.flat:
            ax.set_axisbelow(True)
            ax.tick_params(length=2.4, width=0.6, pad=2)
            ax.grid(axis="y", color="#e0e7eb", lw=0.43)
        for ax, event, letter in zip(axes.flat, events.itertuples(), ascii_lowercase):
            hydrograph(ax, event, hourly, blocks, letter)
        peak_pairs(axes[-1, -1], events, hourly)
        fig.legend(
            handles=[
                Line2D([], [], color=OBS, lw=1.35, label="Observed"),
                Line2D(
                    [], [], color=BLUE, lw=1.12, ls=(0, (3, 1.5)), label="1 h forecast"
                ),
                Line2D([], [], color=RED, lw=1, label="3 h blocks"),
                Line2D(
                    [],
                    [],
                    color=RED,
                    marker="o",
                    mfc="white",
                    lw=0,
                    ms=3.5,
                    label="Lead +3 h",
                ),
            ],
            loc="upper center",
            bbox_to_anchor=(0.52, 1),
            ncol=4,
            frameon=False,
            columnspacing=1.4,
            handlelength=2.3,
            handletextpad=0.55,
            fontsize=8.8,
        )
        fig.text(
            0.012, 0.515, "Discharge (m³ s⁻¹)", va="center", rotation=90, fontsize=9
        )
        fig.text(0.355, 0.011, "Hours from observed peak", ha="center", fontsize=8.6)
        save(fig, "hourly_events")


if __name__ == "__main__":
    main()
