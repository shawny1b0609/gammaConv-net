"""Show empirical rainfall errors, water totals and paired event changes."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from make_readme_figures import BLUE, DATA, GRAY, GREEN, INK, RED, clean, heading, save


def main():
    df = pd.read_csv(DATA / "hourly_predictions.csv").query("horizon == 3")
    df = df.reset_index(drop=True)
    peaks = pd.read_csv(DATA / "hourly_events.csv").query("horizon == 3")
    error = peaks.pivot(index="event", columns="model", values="peak_error_pct").abs()
    change = error.joint - error.fixed
    wet = (df.observed_mm >= 0.25) | (df.forecast_mm >= 0.25)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(15.4, 6.6))
    fig.subplots_adjust(left=0.065, right=0.956, top=0.735, bottom=0.218, wspace=0.37)
    heading(
        fig,
        "Rainfall errors, accumulated depth and flood peaks",
        f"Archdale, July–September 2024. The 3 h replay covers {len(df):,} hourly forecasts and {len(error)} observed floods.",
    )
    a.set_title("a   Absolute rainfall error", loc="left")
    b.set_title("b   Accumulated rainfall", loc="left")
    c.set_title("c   Peak error by event", loc="left")
    for ax in [a, b, c]:
        clean(ax)
    for key, name, color, style in [
        ("observed_mm", "Gauges", INK, "-"),
        ("forecast_mm", "HRRR", BLUE, "--"),
        ("adjusted_mm", "Adjusted", GREEN, "-"),
    ]:
        if key != "observed_mm":
            values = np.sort(np.abs(df[key] - df.observed_mm)[wet])
            a.step(
                values,
                np.arange(1, len(values) + 1) / len(values),
                where="post",
                label=name,
                color=color,
                ls=style,
                lw=2.1,
            )
        b.plot(
            df.index,
            df[key].cumsum(),
            color=color,
            ls=style,
            lw=2.1,
            label=f"{name}  {df[key].sum():.0f} mm",
        )
    a.set_xscale("symlog", linthresh=1.0)
    a.set_xticks(
        [0, 0.5, 1, 2, 5, 10, 20, 40], ["0", "0.5", "1", "2", "5", "10", "20", "40"]
    )
    a.set_xlim(0, max(42, df.observed_mm.max() + 1, df.forecast_mm.max() + 1))
    a.set_ylim(0, 1.04)
    a.set_xlabel("Absolute error (mm)")
    a.set_ylabel(f"Fraction of {wet.sum()} wet hours")
    a.legend(loc="lower right", frameon=False)
    b.set_ylabel("Rainfall (mm)")
    b.set_xticks([0, 31 * 24, 62 * 24, 92 * 24], ["1 Jul", "1 Aug", "1 Sep", "1 Oct"])
    b.set_xlim(0, len(df))
    b.set_ylim(bottom=0)
    b.legend(loc="upper left", frameon=False, fontsize=10.8)
    c.axvline(0, color=GRAY, lw=1)
    y = np.arange(len(error))
    c.barh(y, change, color=np.where(change <= 0, GREEN, RED), height=0.58)
    c.set_yticks(y, change.index, fontsize=9.7)
    c.set_ylim(len(error) - 0.5, -0.5)
    c.set_xlabel("Joint minus fixed (percentage points)")
    c.grid(axis="y", visible=False)
    c.grid(axis="x", color="#E5EBEF")
    fig.text(
        0.055,
        0.084,
        "Wet hours have at least 0.25 mm in gauges or HRRR. Panel a uses a logarithmic scale above 1 mm.",
        color=GRAY,
        fontsize=11,
    )
    fig.text(
        0.055,
        0.041,
        "In panel c, negative values indicate a smaller absolute peak error after joint updating. Event IDs follow time order.",
        color=GRAY,
        fontsize=11,
    )
    save(fig, "hourly_uncertainty")


if __name__ == "__main__":
    main()
