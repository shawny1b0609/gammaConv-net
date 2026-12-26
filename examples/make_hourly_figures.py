"""Rebuild hourly figures from the published test tables without training."""

import numpy as np
import pandas as pd
from make_readme_figures import (
    BLUE,
    DATA,
    GRAY,
    GREEN,
    INK,
    ORANGE,
    PINK,
    RED,
    arrow,
    clean,
    heading,
    plt,
    save,
)
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator


def protocol():
    """Align both issues on one hourly time axis, with one cell per target."""
    fig = plt.figure(figsize=(14, 5.7))
    heading(
        fig,
        "Rolling forecasts with rainfall feedback",
        "Each issue predicts three hourly flows in this example. The 1 h run advances one hour at a time.",
    )
    ax = fig.add_axes([0.17, 0.365, 0.79, 0.38])
    ax.set_xlim(-29.5, 6.5)
    ax.set_ylim(-0.5, 2.1)
    ax.spines[:].set_visible(False)
    ax.tick_params(axis="both", length=0, pad=10)
    ax.xaxis.tick_top()
    ticks = [-29, -26, -20, -15, -10, -5, 0, 3, 6]
    ax.set_xticks(ticks, [f"$t{t:+d}$" if t else "$t$" for t in ticks])
    ax.set_yticks(
        [1.6, 0], ["Issue at $t$", "Issue at $t+3$"], color=INK, weight="bold"
    )
    for issue, y in [(0, 1.6), (3, 0)]:
        hours = np.arange(issue - 29, issue + 4)
        colors = [ORANGE if t > issue else GREEN if t > 0 else BLUE for t in hours]
        ax.bar(hours, 0.78, bottom=y - 0.39, width=0.965, color=colors)
        ax.text(
            -14.5 + issue,
            y,
            "30 hours of observed rainfall and flow"
            if issue == 0
            else "27 retained hours + 3 new hours of observations",
            color="white",
            fontsize=14,
            weight="bold",
            ha="center",
            va="center",
            bbox={"facecolor": BLUE, "edgecolor": "none", "pad": 4},
        )
        for lead in (1, 2, 3):
            ax.text(issue + lead, y, str(lead), ha="center", va="center", weight="bold")
    for t in (1, 2, 3):
        arrow(ax, [(t, 1.14), (t, 0.46)], GREEN)
    ax.text(
        0,
        0.8,
        "Replace the completed block with measurements",
        ha="right",
        va="center",
        color=INK,
        fontsize=12,
    )
    handles = [
        Patch(color=BLUE, label="Observed history"),
        Patch(color=GREEN, label="New observations"),
        Patch(color=ORANGE, label="Issued rain and flow targets by lead (h)"),
    ]
    fig.legend(
        handles=handles, loc="center", bbox_to_anchor=(0.5, 0.28), ncol=3, frameon=False
    )
    fig.text(
        0.055,
        0.145,
        "Past rainfall errors update α and β. The latest observed depth informs the next rainfall forecast.",
        fontsize=13,
        weight="bold",
    )
    fig.text(
        0.055,
        0.07,
        "At t + 3, compare measured and issued rain for hours 1–3. Keep the network weights fixed for hours 4–6.",
        fontsize=12,
        color=GRAY,
    )
    save(fig, "hourly_protocol")


def event():
    """Show the first largest observed test peak, selected before reading errors."""
    data = pd.read_csv(DATA / "hourly_predictions.csv")
    data = data[data.horizon == 3].copy()
    data["time"] = pd.to_datetime(data.time_utc, utc=True)
    data = data.sort_values("time")
    peak = data.loc[data.observed_m3s.idxmax()]
    hours = (data.time - peak.time) / pd.Timedelta(hours=1)
    window = data[hours.abs() <= 15]
    x = hours.loc[window.index].to_numpy()
    fig, axes = plt.subplots(
        3, 1, figsize=(14, 9.4), sharex=True, gridspec_kw={"height_ratios": [1, 1.6, 1]}
    )
    fig.subplots_adjust(left=0.092, right=0.965, top=0.79, bottom=0.147, hspace=0.53)
    heading(
        fig,
        "Largest observed flood peak in the test period",
        f"3 h forecasts   /   Observed peak of {peak.observed_m3s:.2f} m³/s at {peak.time:%H:%M UTC on %d %b %Y}   /   ±15 hours",
    )
    # Each timestamp labels the hour just ended. Group its bar and both lower
    # panels by the issue that produced that target, even at the window edges.
    groups = pd.factorize(window.issued_at_utc)[0]
    for ax in axes:
        clean(ax)
        for group in np.unique(groups)[::2]:
            targets = x[groups == group]
            ax.axvspan(
                targets[0] - 0.5, targets[-1] + 0.5, color="#EFF4F7", lw=0, zorder=0
            )
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
        ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    rain, flow, state = axes
    for offset, key, name, color in [
        (-0.26, "observed_mm", "Observed", INK),
        (0, "forecast_mm", "Issued", BLUE),
        (0.26, "adjusted_mm", "Adjusted", RED),
    ]:
        rain.bar(x + offset, window[key], width=0.24, color=color, label=name)
    rain.set_ylabel("Rainfall (mm)")
    for key, name, style, color in [
        ("observed_m3s", "Observed", "o-", INK),
        ("fixed", "Fixed", "--", BLUE),
        ("joint", "Joint", "s-", RED),
    ]:
        top = window.loc[window[key].idxmax()]
        flow.plot(
            x,
            window[key],
            style,
            color=color,
            lw=2 if key != "joint" else 1.6,
            ms=4,
            mfc="white" if key == "joint" else color,
            label=f"{name} ({top[key]:.2f} at {top.time:%H:%M})",
        )
    flow.set_ylabel("Flow (m³/s)")
    flow.set_ylim(bottom=0)
    state.axhline(0, color=GRAY, lw=0.8)
    edges = np.r_[x - 0.5, x[-1] + 0.5]
    for key, name, color, style in [
        ("alpha", "Shape α", GREEN, "-"),
        ("beta", "Rate β", RED, "--"),
    ]:
        change = 100 * (window[key] / window[key + "0"] - 1)
        state.stairs(
            change, edges, baseline=None, color=color, lw=2, ls=style, label=name
        )
    state.set_ylabel("Change (%)")
    state.set_xticks(x[::3], window.time.dt.strftime("%d %b\n%H:%M").iloc[::3])
    for ax, title in zip(
        axes, ["a   Hourly rainfall", "b   Discharge and peaks", "c   Gamma parameters"]
    ):
        ax.set_title(title, loc="left", pad=10, fontsize=13)
        ax.legend(
            loc="lower right",
            bbox_to_anchor=(1, 1.035),
            ncol=3,
            frameon=False,
            borderaxespad=0,
            fontsize=11,
        )
    fig.text(
        0.092,
        0.035,
        "Times are UTC. Alternating bands group targets issued together. Changes are relative to the trained values of α and β.",
        color=GRAY,
        fontsize=11,
    )
    save(fig, "hourly_event")


def skill():
    """Show absolute scores and the position of the unadjusted model."""
    scores = pd.read_csv(DATA / "hourly_scores.csv").set_index(["horizon", "model"])
    variants = [
        ("persistence", "Persistence", GRAY),
        ("fixed", "Fixed", BLUE),
        ("capped", "Capped rain", ORANGE),
        ("rain_only", "Rain only", GREEN),
        ("gamma_only", "α and β only", PINK),
        ("joint", "Joint", RED),
    ]
    columns = [
        ("nse", "NSE  ↑", 5),
        ("peak_mape_pct", "Peak MAPE (%)  ↓", 2),
        ("peak_time_mae_h", "Peak-time MAE (h)  ↓", 2),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.2), sharex="col", sharey="row")
    fig.subplots_adjust(
        left=0.196, right=0.912, top=0.748, bottom=0.17, hspace=0.31, wspace=0.48
    )
    n = int(scores.loc[(3, "fixed"), "events"])
    heading(
        fig,
        "Forecast skill on the test period",
        f"NSE uses all published hours. Peak errors cover {n} observed floods. Arrows show the preferred direction.",
    )
    for row, h in enumerate((1, 3)):
        axes[row, 0].set_ylabel(f"{h} h blocks", weight="bold", labelpad=18)
        axes[row, 0].set_yticks(range(len(variants)), [name for _, name, _ in variants])
        for ax, (key, title, digits) in zip(axes[row], columns):
            if row == 0:
                ax.set_title(title, loc="left", fontsize=13)
            ax.set_ylim(len(variants) - 0.5, -0.5)
            ax.spines["left"].set_visible(False)
            ax.tick_params(axis="y", length=0, labelcolor=INK)
            ax.tick_params(axis="x", labelbottom=True)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#E5EBEF")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
            ax.margins(x=0.09)
            fixed = scores.loc[(h, "fixed"), key]
            if pd.notna(fixed):
                ax.axvline(fixed, color=BLUE, ls="--", lw=1, alpha=0.72)
            for y, (model, _, color) in enumerate(variants):
                value = scores.loc[(h, model), key]
                if pd.notna(value):
                    ax.plot([fixed, value], [y, y], color="#B6C7D3", lw=1.4)
                    ax.plot(value, y, "o", ms=8, color=color, mec="white", mew=0.7)
                ax.text(
                    1.05,
                    y,
                    f"{value:.{digits}f}" if pd.notna(value) else "—",
                    transform=ax.get_yaxis_transform(),
                    va="center",
                    fontsize=11,
                )
    fig.text(
        0.055,
        0.04,
        "Dashed lines show the fixed model. Joint combines rainfall adjustment and updates to α and β.\n"
        "At 1 h, persistence repeats the last observed flow. A peak can match in magnitude and arrive one hour late.",
        color=GRAY,
        fontsize=11,
    )
    save(fig, "hourly_skill")


if __name__ == "__main__":
    protocol()
    event()
    skill()
