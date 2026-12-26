"""Build the project overview and optionally all daily and hourly figures."""

import argparse
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
from make_readme_figures import BLUE, DATA, GRAY, INK, RED, ROOT, plt, save
from matplotlib.ticker import MaxNLocator

TEAL = "#00816F"
RAIN = "#579CCA"


def nse(obs, pred):
    return 1 - np.sum((obs - pred) ** 2) / np.sum((obs - obs.mean()) ** 2)


def hydrograph(fig, location, data, obs, pred, rain, label, daily):
    group = location.subgridspec(2, 1, height_ratios=[0.25, 0.75], hspace=0.03)
    p = fig.add_subplot(group[0])
    q = fig.add_subplot(group[1], sharex=p)
    x = np.arange(-15, 16)
    p.bar(x, data[rain], 0.8, color=RAIN, lw=0)
    p.set_ylim(1.08 * data[rain].max(), 0)
    p.set_yticks([0, 30, 60] if daily else [0, 6, 12])
    p.tick_params(bottom=False, labelbottom=False)
    p.spines["bottom"].set_visible(False)
    p.spines["top"].set_visible(True)
    p.set_ylabel("Rain\n(mm)", labelpad=3)
    div = 1000 if daily else 1
    q.plot(x, data[obs] / div, color=INK, lw=1.2, label="Observed", zorder=2)
    q.plot(
        x,
        data[pred] / div,
        color=RED,
        lw=1.0,
        ls=(0, (3.4, 1.25)),
        label=label,
        zorder=3,
    )
    if not daily:
        end = data.lead_h.eq(3)
        q.plot(
            x[end],
            data.joint[end],
            "o",
            markersize=3,
            markeredgecolor=BLUE,
            markeredgewidth=0.78,
            clip_on=False,
            markerfacecolor="white",
            label="Lead +3 h",
            zorder=4,
        )
    q.set_xlim(-15.5, 15.5)
    q.set_xticks(range(-15, 16, 5))
    q.set_ylim(0, 1.13 * max(data[obs].max(), data[pred].max()) / div)
    q.yaxis.set_major_locator(MaxNLocator(nbins=4))
    q.set_ylabel("Flow (10³ m³ s⁻¹)" if daily else "Flow (m³ s⁻¹)")
    q.set_xlabel(("Days" if daily else "Hours") + " from observed peak")
    q.legend(
        loc="upper left",
        ncol=1,
        frameon=False,
        handlelength=2.0,
        handletextpad=0.5,
        borderaxespad=0.16,
        labelspacing=0.37,
        fontsize=6.5,
    )
    return p


def overview():
    daily = pd.read_csv(DATA / "example_predictions.csv").merge(
        pd.read_csv(ROOT / "data/series_a.csv")[["day", "rain"]],
        on="day",
        validate="one_to_one",
    )
    paper = pd.read_csv(DATA / "paper_metrics.csv")
    hourly = pd.read_csv(DATA / "hourly_predictions.csv")
    blocks = hourly[hourly.horizon == 3].reset_index(drop=True)
    one = hourly[hourly.horizon == 1].set_index("time_utc")
    blocks["hourly"] = blocks.time_utc.map(one.joint)
    k = daily.observed.idxmax()
    j = blocks.observed_m3s.idxmax()
    size = np.array([183, 117]) / 25.4
    with plt.rc_context(
        {
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.linewidth": 0.55,
            "axes.edgecolor": "#5e6e78",
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.major.size": 2.1,
            "ytick.major.size": 2.1,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
            "xtick.major.pad": 2,
            "ytick.major.pad": 2,
        }
    ):
        fig = plt.figure(figsize=size)
        grid = fig.add_gridspec(
            2,
            2,
            width_ratios=[1.7, 1],
            left=0.089,
            right=0.973,
            bottom=0.094,
            top=0.927,
            wspace=0.31,
            hspace=0.51,
        )
        a = hydrograph(
            fig,
            grid[0, 0],
            daily.iloc[k - 15 : k + 16],
            "observed",
            "dual",
            "rain",
            "Dual kernel",
            True,
        )
        b = fig.add_subplot(grid[0, 1])
        c = hydrograph(
            fig,
            grid[1, 0],
            blocks.iloc[j - 15 : j + 16],
            "observed_m3s",
            "hourly",
            "observed_mm",
            "Lead +1 h",
            False,
        )
        d = fig.add_subplot(grid[1, 1])
        for ax, letter, name in [
            (a, "a", "Daily response   ·   Series A"),
            (b, "b", "Training size   ·   Published study"),
            (c, "c", "Hourly response   ·   Little Sugar Creek"),
            (d, "d", "Forecast lead   ·   Hourly test"),
        ]:
            ax.text(
                -0.158 if letter in "ac" else -0.237,
                1.14 if letter in "ac" else 1.035,
                letter,
                transform=ax.transAxes,
                fontsize=9,
                weight="bold",
                va="bottom",
            )
            ax.text(
                0,
                1.15 if letter in "ac" else 1.04,
                name,
                transform=ax.transAxes,
                fontsize=7.45,
                weight="bold",
                va="bottom",
            )
        for name, color, mark, style in [
            ("Dual", RED, "o", "-"),
            ("MLP", TEAL, "s", "--"),
            ("XAJ", GRAY, "^", ":"),
        ]:
            part = paper[paper.model == name].sort_values("fraction_pct")
            b.plot(
                np.arange(6),
                part.nse,
                ms=3.3,
                color=color,
                marker=mark,
                ls=style,
                lw=1,
                markeredgewidth=0.7,
                mfc="white" if name != "Dual" else color,
                label=name,
            )
        b.set(
            xticks=np.arange(6),
            xticklabels=["5", "10", "25", "50", "75", "100"],
            ylim=(0.57, 0.947),
            yticks=[0.6, 0.7, 0.8, 0.9],
            xlabel="Training data (%)",
        )
        for key, name, color, mark, style in [
            ("persistence", "Persistence", GRAY, "^", ":"),
            ("fixed", "Fixed", BLUE, "s", "--"),
            ("joint", "Joint", RED, "o", "-"),
        ]:
            values = [
                nse(group.observed_m3s, group[key])
                for _, group in blocks.groupby("lead_h")
            ]
            d.plot(
                [1, 2, 3],
                values,
                ms=3.5,
                marker=mark,
                color=color,
                ls=style,
                lw=1.1,
                markeredgewidth=0.7,
                mfc="white" if key != "joint" else color,
                label=name,
            )
        d.set(
            xlim=(0.86, 3.15),
            ylim=(0.32, 1),
            xticks=[1, 2, 3],
            yticks=[0.4, 0.6, 0.8, 1],
            xlabel="Lead within a three-hour block (h)",
        )
        for ax in (b, d):
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E3EAED", lw=0.48)
            ax.set_ylabel("NSE")
            handles, labels = ax.get_legend_handles_labels()
            if ax is d:
                handles, labels = handles[::-1], labels[::-1]
            ax.legend(
                handles,
                labels,
                ncol=3,
                fontsize=6.15,
                loc="lower center",
                handlelength=1.4,
                handletextpad=0.33,
                columnspacing=0.85,
                frameon=False,
                borderaxespad=0.1,
            )
        save(fig, "overview")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--all", action="store_true", help="Also regenerate the two study collections."
    )
    if parser.parse_args().all:
        for script in [
            "readme_figures",
            "hourly_architecture",
            "hourly_figures",
            "hourly_events",
            "hourly_leads",
            "hourly_uncertainty",
            "hourly_map",
            "hourly_record",
            "hourly_diagnostics",
            "hourly_peak_errors",
        ]:
            runpy.run_path(
                str(Path(__file__).with_name(f"make_{script}.py")), run_name="__main__"
            )
    overview()
