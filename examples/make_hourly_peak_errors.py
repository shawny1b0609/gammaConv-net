"""Compare fixed and joint forecasts at a strict three-hour lead by flood."""

import numpy as np
import pandas as pd
from make_readme_figures import BLUE, DATA, GRAY, INK, RED, plt, save
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory


def paired_events():
    """Pair the same sampled peaks in the same observed event windows."""
    events = pd.read_csv(DATA / "hourly_events.csv")
    events = events[events.horizon.eq(3)]
    fixed, joint = [
        events[events.model.eq(name)].set_index("event").sort_index()
        for name in ("fixed", "joint")
    ]
    shared = ["start", "end", "endpoint_observed_time", "endpoint_observed_peak"]
    if (
        len(fixed) != 14
        or not fixed.index.is_unique
        or not fixed[shared].equals(joint[shared])
    ):
        raise ValueError("Expected 14 paired floods on the same +3 h sampling grid.")
    return fixed, joint


def paired_marks(ax, y, fixed, joint):
    """A smaller filled circle remains visible inside the square at a tie."""
    ax.hlines(y, fixed, joint, color="#95A8B5", lw=1.05)
    (a,) = ax.plot(fixed, y, "s", ms=6.2, mfc="white", mec=BLUE, mew=1, label="Fixed")
    (b,) = ax.plot(
        joint, y, "o", ms=3.75, mfc=RED, mec=RED, mew=0, label="Joint update"
    )
    return a, b


def main():
    fixed, joint = paired_events()
    y = np.arange(len(fixed))
    magnitude = "endpoint_peak_error_pct"
    timing = "endpoint_time_error_h"
    delta = joint[magnitude].abs() - fixed[magnitude].abs()
    with plt.rc_context(
        {
            "font.size": 7.7,
            "axes.titlesize": 8,
            "axes.linewidth": 0.55,
            "axes.edgecolor": "#657988",
            "xtick.labelsize": 7.4,
            "xtick.color": INK,
        }
    ):
        fig = plt.figure(figsize=np.array([183, 111]) / 25.4)
        grid = fig.add_gridspec(
            1,
            3,
            left=0.169,
            right=0.978,
            top=0.828,
            bottom=0.142,
            width_ratios=[2.1, 1.44, 1.08],
            wspace=0.19,
        )
        peak, change, time = [fig.add_subplot(cell) for cell in grid]
        for ax, title in [
            (peak, "(a)  Peak error (%)"),
            (change, "(b)  Δ absolute error (pp)"),
            (time, "(c)  Timing error (h)"),
        ]:
            ax.set_title(title, loc="left", pad=7)
            ax.set_ylim(len(y) - 0.5, -0.5)
            ax.patch.set_visible(False)
            ax.set_yticks([])
            ax.spines["left"].set_visible(False)
            ax.tick_params(length=2.4, width=0.55, pad=2.8)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#E0E7EB", lw=0.45)
            ax.axvline(0, lw=0.85, color=GRAY, zorder=1)
        peak.set(xticks=np.arange(-50, 101, 25), xlim=(-58, 106))
        time.set(xticks=[0, 3, 6], xlim=(-0.8, 6.8))
        change.set(xticks=[-30, 0, 30, 60], xlim=(-52, 90))
        handles = paired_marks(peak, y, fixed[magnitude], joint[magnitude])
        paired_marks(time, y, fixed[timing], joint[timing])
        change.barh(y, delta, height=0.47, color="#708895")
        for i, value in enumerate(delta):
            change.annotate(
                f"{value:+.1f}".replace("-", "−"),
                (value, i),
                xytext=(3 if value >= 0 else -3, 0),
                textcoords="offset points",
                ha="left" if value >= 0 else "right",
                va="center",
                fontsize=7.2,
            )

        # Event identifiers and sampled observed maxima are shared by all panels.
        fig.text(0.017, 0.85, "Event", weight="bold", va="bottom")
        fig.text(
            0.14, 0.85, "Observed\n(m³ s⁻¹)", ha="right", va="bottom", fontsize=7.1
        )
        rows = blended_transform_factory(fig.transFigure, peak.transData)
        for i, (event, observed) in enumerate(fixed.endpoint_observed_peak.items()):
            if i % 2 == 0:
                fig.add_artist(
                    Rectangle(
                        (0.01, i - 0.5),
                        0.968,
                        1,
                        transform=rows,
                        facecolor="#F1F5F7",
                        lw=0,
                        zorder=-1,
                    )
                )
            fig.text(0.017, i, event, va="center", transform=rows)
            fig.text(
                0.14, i, f"{observed:.2f}", va="center", ha="right", transform=rows
            )
        fig.text(
            0.017,
            0.959,
            "Flood peaks at a fixed +3 h lead",
            weight="bold",
            fontsize=9.5,
            va="center",
        )
        fig.legend(
            handles=handles,
            loc="center right",
            bbox_to_anchor=(0.986, 0.959),
            ncol=2,
            frameon=False,
            handlelength=1.2,
            handletextpad=0.5,
            columnspacing=1.8,
            fontsize=8.3,
        )
        fig.text(
            0.017,
            0.026,
            "Δ = |joint error| − |fixed error| in percentage points (pp). Positive timing errors indicate late peaks.",
            color=GRAY,
            fontsize=7.5,
        )
        save(fig, "hourly_peak_errors")


if __name__ == "__main__":
    main()
