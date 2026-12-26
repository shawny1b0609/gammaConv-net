"""Trace routing changes and discharge accuracy in the archived three-hour replay."""

from datetime import timezone

import numpy as np
import pandas as pd
from make_readme_figures import BLUE, DATA, GRAY, INK, RED, plt, save
from matplotlib import dates as mdates
from matplotlib.ticker import FixedLocator

TEAL = "#06796F"
RULE = "#B1BDC4"
STYLE = {
    "font.size": 7,
    "axes.labelsize": 7.5,
    "axes.titlesize": 8,
    "axes.labelpad": 3.2,
    "axes.linewidth": 0.58,
    "axes.edgecolor": "#617680",
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.major.size": 2.2,
    "ytick.major.size": 2.2,
    "xtick.major.width": 0.52,
    "ytick.major.width": 0.52,
    "xtick.major.pad": 2.5,
    "ytick.major.pad": 2.5,
    "legend.frameon": False,
    "legend.fontsize": 7,
}


def heading(ax, letter, text, x):
    ax.text(
        x,
        1.05,
        letter,
        transform=ax.transAxes,
        weight="bold",
        fontsize=9.4,
        va="bottom",
    )
    ax.text(
        0, 1.05, text, transform=ax.transAxes, weight="bold", fontsize=8, va="bottom"
    )


def weight_curve(shape, rate):
    """Apply the same 30 midpoint bins as the hourly model."""
    midpoints = np.arange(30) + 0.5
    weights = midpoints ** (shape - 1) * np.exp(-rate * midpoints)
    return weights / weights.sum()


def routing(frame):
    # Parameters and the update flag are repeated for all leads of an issue.
    issues = frame.loc[frame.lead_h.eq(1)].set_index("issued_at_utc")
    updated = issues[issues.updated]
    tau = issues.alpha / issues.beta
    base = issues.iloc[0]
    reference = base.alpha0 / base.beta0
    short = tau.loc[updated.index].idxmin()
    long = tau.loc[updated.index].idxmax()
    examples = [(short, BLUE, "o"), (long, RED, "^")]
    fig = plt.figure(figsize=np.array([183, 103]) / 25.4)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.092,
        bottom=0.12,
        top=0.897,
        right=0.962,
        height_ratios=[0.82, 1],
        hspace=0.61,
        wspace=0.34,
    )
    a, b, c = (
        fig.add_subplot(gs[0, :]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    )
    heading(a, "a", "Mean Gamma response time", -0.078)
    a.axhline(
        reference,
        color=INK,
        lw=0.75,
        ls=(0, (4, 2)),
        label=f"Trained  {reference:.2f} h",
    )
    a.plot(tau.index, tau, color="#71939A", lw=0.83)
    a.scatter(
        updated.index,
        tau.loc[updated.index],
        s=7,
        marker="o",
        edgecolors=TEAL,
        linewidths=0.6,
        facecolors="white",
        zorder=3,
        label=f"{len(updated)} rainfall updates",
    )
    a.set_ylabel("α/β (h)")
    a.set_xlim(issues.index.min(), issues.index.max() + pd.Timedelta(hours=3))
    a.set_ylim(1.99, 4.46)
    a.set_yticks([2, 2.5, 3, 3.5, 4])
    a.xaxis.set_major_locator(mdates.DayLocator(bymonthday=[1, 15], tz=timezone.utc))
    a.xaxis.set_major_formatter(mdates.DateFormatter("%d %b", tz=timezone.utc))
    a.legend(
        loc="lower right",
        bbox_to_anchor=(1, 1.006),
        borderaxespad=0,
        ncol=2,
        columnspacing=1.1,
        handlelength=2,
        handletextpad=0.45,
    )
    for time, color, marker in examples:
        offset = (0, 7) if time == long else (8, -1)
        a.annotate(
            f"{tau.at[time]:.2f} h",
            (time, tau.at[time]),
            xytext=offset,
            textcoords="offset points",
            ha="center" if time == long else "left",
            va="center",
            color=color,
            weight="bold",
            fontsize=7.4,
        )

    heading(b, "b", "Shape and rate after rainfall updates", -0.197)
    b.set(xlim=(2.45, 5.1), ylim=(0.7, 1.7), xlabel="Shape α", ylabel="Rate β (h⁻¹)")
    # Diagonals join parameter pairs with identical continuous response times.
    for mean, x in [(2, 3.15), (3, 4.75), (4, 4.88)]:
        b.plot(
            [2.45, 5.1], [2.45 / mean, 5.1 / mean], color=RULE, lw=0.7, ls=(0, (3, 2))
        )
        b.annotate(
            f"{mean} h",
            (x, x / mean),
            xytext=(-1, 3),
            textcoords="offset points",
            color=GRAY,
            ha="right",
        )
    b.scatter(
        updated.alpha,
        updated.beta,
        s=10,
        c=TEAL,
        alpha=0.6,
        edgecolors="white",
        linewidths=0.28,
    )
    b.scatter(
        base.alpha0,
        base.beta0,
        marker="X",
        s=31,
        c=INK,
        edgecolors="white",
        linewidths=0.45,
        zorder=4,
    )
    b.set_yticks([0.8, 1.0, 1.2, 1.4, 1.6])

    heading(c, "c", "Hourly routing weights", -0.182)
    k = np.arange(12)
    c.plot(
        k,
        weight_curve(base.alpha0, base.beta0)[k],
        lw=1.15,
        color=INK,
        ls=(0, (3, 2)),
        marker="X",
        ms=3.7,
        label="Trained",
    )
    for time, color, marker in examples:
        state = issues.loc[time]
        for ax, x, y in ((a, time, tau.at[time]), (b, state.alpha, state.beta)):
            ax.scatter(
                x,
                y,
                s=27,
                marker=marker,
                c=color,
                linewidths=0.45,
                edgecolors="white",
                zorder=5,
            )
        c.plot(
            k,
            weight_curve(state.alpha, state.beta)[k],
            color=color,
            lw=0.95,
            marker=marker,
            ms=3.1,
            mew=0.65,
            mfc="white",
            label=f"{time:%d %b, %H} UTC",
        )
    c.set(
        xlim=(-0.22, 11.26),
        ylim=(0, 0.405),
        xticks=np.arange(0, 12, 2),
        xlabel="Lag (h)",
        ylabel="Normalized weight",
    )
    c.legend(loc="upper right", borderaxespad=0.12, handlelength=2, handletextpad=0.58)
    for ax in (a, c):
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.45, color="#E0E8EB")
    save(fig, "hourly_routing")


def accuracy(frame):
    """Use square-root spacing for display and original flow for skill metrics."""
    fig, axes = plt.subplots(2, 3, figsize=np.array([183, 126]) / 25.4)
    fig.subplots_adjust(
        left=0.088, bottom=0.124, top=0.877, right=0.982, wspace=0.17, hspace=0.205
    )
    labels = [0, 10, 50, 100, 200]
    ticks = np.sqrt(labels)
    for col, (lead, sample) in enumerate(frame.groupby("lead_h")):
        measured = sample.observed_m3s.to_numpy()
        for row, (key, color, marker) in enumerate(
            [("fixed", BLUE, "o"), ("joint", RED, "o")]
        ):
            ax = axes[row, col]
            estimate = sample[key].to_numpy()
            residual = estimate - measured
            nse = 1 - (residual**2).sum() / ((measured - measured.mean()) ** 2).sum()
            rmse = np.sqrt((residual**2).mean())
            ax.plot(
                [0, np.sqrt(200)],
                [0, np.sqrt(200)],
                lw=0.8,
                color=RULE,
                ls=(0, (3, 2)),
                zorder=1,
            )
            ax.scatter(
                np.sqrt(measured),
                np.sqrt(estimate),
                s=7,
                color=color,
                marker=marker,
                alpha=0.63,
                edgecolors="white",
                linewidths=0.19,
                zorder=2,
            )
            ax.set_aspect("equal")
            ax.set_xlim(-0.38, 14.55)
            ax.set_ylim(-0.38, 14.55)
            ax.xaxis.set_major_locator(FixedLocator(ticks))
            ax.yaxis.set_major_locator(FixedLocator(ticks))
            ax.set_xticklabels(labels)
            ax.set_yticklabels(labels)
            ax.tick_params(labelbottom=row == 1, labelleft=col == 0)
            letter = "abcdef"[row * 3 + col]
            ax.text(
                0.015,
                0.985,
                letter,
                weight="bold",
                fontsize=9.3,
                va="top",
                transform=ax.transAxes,
            )
            ax.text(
                0.14,
                0.956,
                f"NSE    {nse:.3f}\nRMSE  {rmse:.2f}",
                transform=ax.transAxes,
                fontsize=7.1,
                va="top",
                linespacing=1.45,
            )
            if row == 0:
                ax.set_title(f"Lead +{lead} h", pad=4)
            if col == 0:
                ax.set_ylabel(
                    "Fixed (m³ s⁻¹)" if row == 0 else "Joint (m³ s⁻¹)",
                    color=color,
                    weight="bold",
                    fontsize=8,
                )
    fig.text(0.531, 0.045, "Observed discharge (m³ s⁻¹)", ha="center", fontsize=8)
    save(fig, "hourly_accuracy")


def main():
    data = pd.read_csv(
        DATA / "hourly_predictions.csv", parse_dates=["issued_at_utc", "time_utc"]
    )
    frame = data[data.horizon.eq(3)].sort_values("time_utc")
    groups = frame.groupby("issued_at_utc")
    if (
        groups.ngroups != 736
        or not groups.lead_h.apply(list).apply(lambda x: x == [1, 2, 3]).all()
        or (groups[["alpha", "beta", "updated"]].nunique() != 1).any().any()
    ):
        raise ValueError("Expected 736 three-hour issues with a common routing state.")
    with plt.rc_context(STYLE):
        routing(frame)
        accuracy(frame)


if __name__ == "__main__":
    main()
