"""Render the issue-time calculation using the actual 8 August update."""

import json

import numpy as np
import pandas as pd
from make_readme_figures import (
    BLUE,
    DATA,
    GRAY,
    INK,
    RED,
    arrow,
    box,
    label,
    mini,
    plt,
    save,
)

TEAL = "#007c71"
W, H = 14.0, 8.6


def kernel(a, b):
    x = np.arange(30) + 0.5
    w = x ** (a - 1) * np.exp(-b * x)
    return w / w.sum()


def panel(fig, x, y, w, h):
    a = mini(fig, x, y, w, h, W, H)
    a.tick_params(length=2.5, labelsize=10, pad=2)
    return a


def main():
    block = pd.read_csv(DATA / "hourly_predictions.csv", parse_dates=["time_utc"])
    block = block.query("horizon == 3").set_index("time_utc")
    issue = pd.Timestamp("2024-08-08 12:00", tz="UTC")
    hist, future = block.loc[:issue].tail(30), block[block.index > issue].head(3)
    last = hist.tail(3)
    run = json.loads((DATA / "hourly_run.json").read_text())
    cov = np.asarray(run["horizons"]["3"]["rain_errors"]["covariance"])
    if not pd.to_datetime(future.issued_at_utc, utc=True).eq(issue).all():
        raise ValueError("The selected forecast must be a single 3 h issue.")

    fig = plt.figure(figsize=(W, H))
    a = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(0, H))
    a.axis("off")

    def left(x, y, text, size=12, color=INK, bold=False):
        label(a, x, y, text, size, color, "bold" if bold else "normal", ha="left")

    left(0.40, 8.20, "Hourly GammaConv-Net", 22, bold=True)
    label(
        a,
        13.60,
        8.19,
        "Little Sugar Creek   /   08 Aug 2024   /   12:00 UTC issue",
        13,
        GRAY,
        ha="right",
    )
    a.plot([0.4, 13.6], [7.88, 7.88], color="#bbcbd2", lw=0.9)
    left(0.4, 7.55, "(a)   Data at issue", 14, bold=True)
    left(5.1, 7.55, "(b)   Learned responses", 14, bold=True)
    left(10.0, 7.55, "(c)   Discharge forecast", 14, bold=True)

    left(0.43, 7.09, "30 hourly flows", 12, bold=True)
    label(
        a,
        4.36,
        7.09,
        f"Latest   {hist.observed_m3s.iat[-1]:.1f} m³ s⁻¹",
        11,
        GRAY,
        ha="right",
    )
    q = panel(fig, 0.43, 6.26, 3.92, 0.61)
    q.plot(np.arange(-29, 1), hist.observed_m3s, color=INK, lw=1.8)
    q.fill_between(np.arange(-29, 1), hist.observed_m3s, color="#e3edf2")
    q.set(xlim=(-29, 0.3), ylim=(0, hist.observed_m3s.max() * 1.12))
    q.spines["left"].set_visible(False)

    left(0.43, 5.88, "Rainfall", 12, bold=True)
    label(a, 4.36, 5.88, "30 measured  +  3 forecast", 11, GRAY, ha="right")
    p = panel(fig, 0.43, 4.82, 3.92, 0.82)
    p.bar(np.arange(-29, 1), hist.observed_mm, color=BLUE, width=0.86)
    p.bar([1, 2, 3], future.adjusted_mm, color=RED, width=0.86)
    p.axvline(0.5, color=GRAY, ls=":", lw=1.2)
    p.spines["left"].set_visible(False)
    p.set(xlim=(-29.6, 3.6))
    p.set_xticks([-29, -20, -10, 0, 3], ["−29 h", "−20", "−10", "0", "+3"])
    left(0.43, 4.15, "Blend HRRR with the latest gauge depth.", 11, GRAY)

    for y, color, title, sub in [
        (6.78, INK, "Flow memory", "LSTM and recent flow changes"),
        (5.60, BLUE, "Rainfall features", "Hourly inputs and pooled features"),
        (4.42, TEAL, "Gamma routing", "30 lags with updated α and β"),
    ]:
        box(a, 5.1, y - 0.46, 3.94, 0.92, fill="white", edge="#b4c9d3", radius=0.075)
        a.plot([5.11, 5.11], [y - 0.37, y + 0.37], color=color, lw=3)
        left(5.32, y + 0.15, title, 12.7, color, True)
        left(5.32, y - 0.17, sub, 11.1)
        a.plot([9.04, 9.48], [y, y], color=GRAY, lw=1.35)
    arrow(a, [(4.40, 6.78), (5.02, 6.78)])
    arrow(a, [(4.41, 5.31), (4.72, 5.31), (4.72, 5.60), (5.02, 5.60)], BLUE)
    arrow(a, [(4.72, 5.31), (4.72, 4.42), (5.02, 4.42)], BLUE)
    a.plot([9.48, 9.48], [4.42, 6.78], color=GRAY, lw=1.35)
    arrow(a, [(9.48, 5.60), (9.95, 5.60)])

    left(10.0, 7.05, "Joint readout  ·  m³ s⁻¹", 12, bold=True)
    out = panel(fig, 10.40, 4.83, 3.12, 1.86)
    q0 = hist.observed_m3s.iat[-1]
    out.plot([-2, -1, 0], last.observed_m3s, "o-", color=INK, ms=4, lw=1.8)
    out.plot([0, 1, 2, 3], np.r_[q0, future.joint], "--", color=RED, lw=1.9)
    out.plot([1, 2, 3], future.joint, "o", mec=RED, mfc="white", mew=1.4, ms=6)
    out.axvline(0, ls=":", lw=1.0, color=GRAY)
    out.set(xlim=(-2.25, 3.33), ylim=(0, 205), yticks=[0, 50, 100, 150, 200])
    out.set_xticks(range(-2, 4), ["10", "11", "12", "13", "14", "15"])
    out.grid(axis="y", color="#e2e9ed", lw=0.65)
    left(10.02, 4.16, "10–12 UTC observed", 10.9)
    label(a, 13.55, 4.16, "13–15 forecast", 10.9, RED, ha="right")

    box(a, 0.4, 0.33, 13.2, 3.16, fill="#f2f8f7", edge="#d0e6e1", radius=0.09)
    left(
        0.62, 3.18, "(d)   Rainfall assimilation before the next issue", 14, TEAL, True
    )
    label(a, 13.38, 3.18, "Network weights stay fixed", 11.6, TEAL, ha="right")
    arrow(a, [(11.69, 3.49), (11.69, 3.72), (7.1, 3.72), (7.1, 3.92)], TEAL)

    left(0.65, 2.74, "Completed block (mm)", 11.7, bold=True)
    bar = panel(fig, 0.93, 1.04, 2.46, 1.43)
    bar.bar(np.arange(3) - 0.18, last.forecast_mm, 0.36, color=BLUE)
    bar.bar(np.arange(3) + 0.18, last.observed_mm, 0.36, color=INK)
    bar.set_xticks([0, 1, 2], ["10", "11", "12 UTC"])
    bar.set(ylim=(0, 18), yticks=[0, 8, 16])
    left(0.71, 0.56, "HRRR", 10.5, BLUE, True)
    left(1.44, 0.56, "vs.", 10.5, GRAY)
    left(1.77, 0.56, "gauges", 10.5, INK, True)

    left(3.90, 2.74, "Error covariance (mm²)", 11.7, bold=True)
    mat = panel(fig, 4.12, 1.05, 2.15, 1.42)
    mat.imshow(cov, cmap="Blues", vmin=0, vmax=6, aspect="auto")
    for i, j in np.ndindex((3, 3)):
        mat.text(
            j,
            i,
            f"{cov[i, j]:.2f}",
            ha="center",
            va="center",
            fontsize=10.6,
            color="white" if cov[i, j] > 3 else INK,
        )
    mat.set(
        xticks=[0, 1, 2],
        yticks=[0, 1, 2],
        xticklabels=["+1", "+2", "+3"],
        yticklabels=["+1", "+2", "+3"],
    )
    mat.spines[:].set_visible(False)
    mat.tick_params(length=0)
    left(3.90, 0.56, "488 validation blocks", 10.5, GRAY)
    label(a, 3.64, 1.82, "+", 18, TEAL)
    arrow(a, [(6.45, 1.8), (6.93, 1.8)], TEAL)

    left(7.10, 2.74, "Ensemble update", 11.7, bold=True)
    left(7.10, 2.25, "Route rain differences", 11.1)
    left(7.10, 1.91, "and update 64 pairs of", 11.1)
    left(7.10, 1.57, "log offsets for α and β.", 11.1)
    f = future.iloc[0]
    left(7.10, 0.93, f"α = {f.alpha:.2f}", 11.7, TEAL, True)
    left(7.10, 0.56, f"β = {f.beta:.2f} h⁻¹", 11.7, TEAL, True)
    arrow(a, [(9.64, 1.8), (10.09, 1.8)], TEAL)
    left(10.30, 2.74, "Routing weights", 11.7, bold=True)
    curve = panel(fig, 10.73, 1.04, 2.44, 1.43)
    for shape, rate, color, style in [
        (f.alpha0, f.beta0, GRAY, "--"),
        (f.alpha, f.beta, TEAL, "-"),
    ]:
        curve.plot(
            np.arange(13), kernel(shape, rate)[:13], color=color, ls=style, lw=1.85
        )
    curve.set(
        xticks=[0, 4, 8, 12], yticks=[0, 0.1, 0.2, 0.3], xlim=(0, 12), ylim=(0, 0.32)
    )
    curve.set_xticklabels(["0", "4", "8", "12 h"])
    left(10.34, 0.56, "– –   Trained", 10.5, GRAY)
    left(11.82, 0.56, "—   Updated", 10.5, TEAL, True)
    save(fig, "hourly_architecture")


if __name__ == "__main__":
    main()
