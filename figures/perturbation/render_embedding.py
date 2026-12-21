"""Regenerate the HCT116 t-SNE panel from the final plotted abundance changes."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp
import seaborn as sns

from figures.common.style import set_pub_style


def render(values, out):
    x = values["tSNE1"]
    y = values["tSNE2"]
    change = values["PRED_FC_SCALED"]
    if len(change) != 6159 or not np.isfinite(values[["tSNE1", "tSNE2", "PRED_FC_SCALED"]]).all().all():
        raise ValueError("Expected 6,159 finite coordinates and scaled abundance changes.")
    low, high = np.percentile(change, [5, 95])
    if not low < 0 < high:
        raise ValueError("The 5th–95th percentile range must span zero.")

    set_pub_style()
    fig, ax = plt.subplots(figsize=(2, 2))
    points = ax.scatter(x, y, c=change, cmap="coolwarm", norm=TwoSlopeNorm(0, low, high),
                        alpha=0.9, s=3, linewidths=0)
    ax.set_axis_off()
    ax.margins(0.02)
    ticks = [np.trunc(low * 100) / 100, 0, np.trunc(high * 100) / 100]
    colorbar = fig.colorbar(points, ax=ax, orientation="horizontal", fraction=0.04, pad=0.08,
                           aspect=20, shrink=0.6, ticks=ticks, format="%.2f")
    colorbar.set_label("Predicted change", fontsize=7, labelpad=2)
    colorbar.ax.tick_params(labelsize=6, length=2, pad=1)
    fig.tight_layout(pad=0.5)
    fig.patch.set_alpha(0)
    for ext in ("svg", "png", "pdf"):
        fig.savefig(out / f"PSME4_tsne.{ext}", dpi=300, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"Color limits (5th and 95th percentiles): {low:.12g}, {high:.12g}")


def _p_to_star(p):
    if p < 1e-3:
        return "***"
    elif p < 1e-2:
        return "**"
    elif p < 5e-2:
        return "*"
    else:
        return ""

def small_boxplot(df, aas, name, output):
    fig, ax = plt.subplots(figsize=(0.2 * len(aas), 1.2))

    plot_df = df[df["LastAA"].isin(aas)].copy()

    sns.boxplot(
        plot_df,
        x="LastAA",
        y="PRED_FC_SCALED",
        ax=ax,
        linewidth=0.5,
        fliersize=1,
        showfliers=False,
        boxprops=dict(facecolor="none", edgecolor="black", linewidth=0.5),
        whiskerprops=dict(color="black", linewidth=0.5),
        capprops=dict(color="black", linewidth=0.5),
        medianprops=dict(color="black", linewidth=0.6)
    )

    # ---- t-test + stars ----
    print(f"\n=== {name} ===")

    global_range = plot_df["PRED_FC_SCALED"].max() - plot_df["PRED_FC_SCALED"].min()

    for i, aa in enumerate(aas):
        vals = plot_df.loc[plot_df["LastAA"] == aa, "PRED_FC_SCALED"].dropna()

        if len(vals) < 2:
            print(f"{aa}: n<2, skipped")
            continue

        t_stat, p_val = ttest_1samp(vals, popmean=0)
        mean_val = vals.mean()
        direction = ">" if mean_val > 0 else "<"
        star = _p_to_star(p_val)

        print(f"{aa}: n={len(vals)}, mean={mean_val:.3f}, "
              f"t={t_stat:.2f}, p={p_val:.2e} ({direction} 0) {star}")

        if star != "":
            # IQR-based upper whisker (robust, matches boxplot)
            q1 = np.percentile(vals, 25)
            q3 = np.percentile(vals, 75)
            iqr = q3 - q1
            upper_whisker = min(vals.max(), q3 + 1.5 * iqr)

            offset = 0.04 * global_range  # tuned for compact figures

            ax.text(i, upper_whisker + offset, star,
                    ha="center", va="bottom", fontsize=6)

    # ---- styling ----
    ax.axhline(0, color="black", linestyle="--", linewidth=0.4)
    ax.set_xlabel("", fontsize=6)
    ax.set_ylabel("", fontsize=6)
    ax.tick_params(labelsize=6, length=2)

    sns.despine(ax=ax, offset=2, trim=True)
    fig.patch.set_alpha(0)

    for ext in ["svg", "png", "pdf"]:
        fig.savefig(output / f"PSME4_{name}.{ext}",
                    dpi=300, bbox_inches="tight", transparent=True)

    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--points", required=True, type=Path)
    parser.add_argument("--residues", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(pd.read_table(args.points), args.out)
    if args.residues:
        data = pd.read_table(args.residues)
        for residues, label in ((["V", "I", "L"], "VIL"), (["A", "P"], "AP"), (["F", "Y"], "FY")):
            small_boxplot(data, residues, label, args.out)
