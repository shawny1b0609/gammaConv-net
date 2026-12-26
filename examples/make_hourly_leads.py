"""Plot the published hourly forecasts and the subset issued three hours ahead."""

import numpy as np
import pandas as pd
from make_readme_figures import BLUE, DATA, GRAY, INK, RED, clean, heading, plt, save
from matplotlib import dates as mdates
from matplotlib.lines import Line2D

SERIES = (
    ("observed_m3s", "Observed", INK),
    ("fixed", "Fixed", BLUE),
    ("joint", "Joint", RED),
)


def targets():
    """Keep one row per target and verify the lead against the archived issue."""
    data = pd.read_csv(DATA / "hourly_predictions.csv")
    data = data.loc[data.horizon == 3].copy()
    for key in ("time_utc", "issued_at_utc"):
        data[key] = pd.to_datetime(data[key], utc=True)
    data = data.sort_values("time_utc").reset_index(drop=True)
    gap = data.time_utc - data.issued_at_utc
    if (
        data.empty
        or len(data) % 3
        or not data.time_utc.diff().iloc[1:].eq(pd.Timedelta(hours=1)).all()
        or not data.lead_h.eq(data.index % 3 + 1).all()
        or not gap.eq(pd.to_timedelta(data.lead_h, unit="h")).all()
    ):
        raise ValueError("Expected consecutive non-overlapping three-hour forecasts.")
    return data, data.loc[data.lead_h == 3]


def skill_table(ax, all_hours, endpoints):
    """Use matching observations for both the hourly and endpoint scores."""
    ax.set_axis_off()
    ax.set_title("c   Skill over the full test period", loc="left", fontsize=13)
    columns = [
        (0, "Leads"),
        (0.35, "Hours"),
        (0.4, "Model"),
        (0.70, "NSE"),
        (1, "RMSE¹"),
    ]

    def row(y, values, header=False, color=INK):
        for j, ((x, _), value) in enumerate(zip(columns, values)):
            ax.text(
                x,
                y,
                value,
                transform=ax.transAxes,
                ha="left" if j in (0, 2) else "right",
                va="center",
                color=GRAY if header else color if j == 2 else INK,
                fontsize=11 if header else 12,
                weight="bold" if header else "normal",
            )

    row(0.91, [label for _, label in columns], header=True)
    for y in (0.81, 0.47, 0.13):
        ax.plot([0, 1], [y, y], transform=ax.transAxes, color="#CFDAE0", lw=1)
    for i, (label, data) in enumerate([("+1–3 h", all_hours), ("+3 h", endpoints)]):
        observed = data.observed_m3s.to_numpy()
        for j, (key, name, color) in enumerate(SERIES[1:]):
            mse = np.mean((observed - data[key].to_numpy()) ** 2)
            nse = 1 - mse / np.var(observed)
            row(
                0.725 - 0.34 * i - 0.17 * j,
                [
                    label if j == 0 else "",
                    f"{len(data):,}" if j == 0 else "",
                    name,
                    f"{nse:.3f}",
                    f"{np.sqrt(mse):.2f}",
                ],
                color=color,
            )
    ax.text(0, 0, "¹ RMSE in m³/s", transform=ax.transAxes, fontsize=10.5, color=GRAY)


def main():
    all_hours, endpoints = targets()
    peak = endpoints.loc[endpoints.observed_m3s.idxmax()]
    zoom = endpoints[
        (endpoints.time_utc - peak.time_utc).abs() <= pd.Timedelta(hours=12)
    ]
    fig = plt.figure(figsize=(14, 8.6))
    grid = fig.add_gridspec(
        2,
        2,
        left=0.088,
        right=0.958,
        top=0.785,
        bottom=0.15,
        hspace=0.52,
        wspace=0.19,
        width_ratios=[1.55, 1],
    )
    heading(
        fig,
        "Rolling discharge forecasts and the 3-hour lead",
        "Little Sugar Creek at Archdale Drive  /  Each issue covers three consecutive hours. Only the last target has a 3 h lead.",
    )
    full = fig.add_subplot(grid[0, :])
    full.set_title(
        f"a   Rolling series   ·   {len(all_hours):,} hourly targets at +1, +2 and +3 h",
        loc="left",
        fontsize=13,
    )
    handles = []
    for (key, name, color), style in zip(SERIES, ("-", "-", "--")):
        full.plot(all_hours.time_utc, all_hours[key], color=color, lw=1.05, ls=style)
        handles.append(Line2D([], [], label=name, color=color, lw=2, ls=style))
    full.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(1, 1.035),
        ncol=3,
        frameon=False,
        borderaxespad=0,
        fontsize=11,
    )
    full.set_xlim(all_hours.issued_at_utc.min(), all_hours.time_utc.max())
    full.xaxis.set_major_locator(mdates.DayLocator(bymonthday=(1, 15)))
    full.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    full.annotate(
        f"{peak.time_utc:%d %b} peak",
        xy=(peak.time_utc, peak.observed_m3s),
        xytext=(36, -8),
        textcoords="offset points",
        arrowprops={"arrowstyle": "->", "color": GRAY},
        fontsize=11,
        va="center",
    )
    local = fig.add_subplot(grid[1, 0])
    local.set_title(
        f"b   +3 h targets near the largest observed peak   ·   {peak.time_utc:%d %b %Y}",
        loc="left",
        fontsize=13,
    )
    x = np.arange(len(zoom))
    for i, (key, _, color) in enumerate(SERIES):
        local.bar(x + (i - 1) * 0.25, zoom[key], color=color, width=0.235)
    local.set_xticks(x, zoom.time_utc.dt.strftime("%d %b\n%H:%M"), fontsize=10)
    local.set_xlim(-0.6, len(x) - 0.4)
    ceiling = max(all_hours[key].max() for key, _, _ in SERIES)
    for ax in (full, local):
        clean(ax)
        ax.set_ylabel("Flow (m³/s)")
        ax.set_ylim(0, ceiling * 1.12)
    skill_table(fig.add_subplot(grid[1, 1]), all_hours, endpoints)
    fig.text(
        0.055,
        0.038,
        f"At {peak.issued_at_utc:%H:%M} UTC on {peak.issued_at_utc:%d %b}, the +3 h forecasts for {peak.time_utc:%H:%M} were "
        f"{peak.fixed:.2f} (fixed) and {peak.joint:.2f} (joint) m³/s. Observed flow was {peak.observed_m3s:.2f} m³/s.",
        color=GRAY,
        fontsize=11,
    )
    save(fig, "hourly_leads")


if __name__ == "__main__":
    main()
