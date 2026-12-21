"""Original manuscript spatial plotting functions."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from figures.common.style import set_pub_style

MAP_REGION_COLORS = {"HA-HD": "#762a83", "LA-HD": "#e66101", "HA-LD": "#1b9e77", "LA-LD": "#377eb8"}

def format_fdr(value: float) -> str:
    if value >= .001:
        return f"{value:.3f}"
    exponent = int(np.floor(np.log10(value)))
    mantissa = value / 10 ** exponent
    return rf"{mantissa:.1f} \times 10^{{{exponent}}}"


def render(data: pd.DataFrame, output: Path) -> None:
    set_pub_style()
    data = data[
        data.scheme.isin(["abundance_hd", "abundance_ld"])
        & data.cell_type.eq("allcells_CD8_like")
    ].copy()
    fig, axes = plt.subplots(2, 1, figsize=(1.8, 2.2), sharex=True)
    fig.subplots_adjust(left=.42, right=.98, bottom=.17, top=.89, hspace=.40)
    # The highest observed fraction is 14.4%; a 16% limit leaves legible
    # headroom without the unused 20--25% range of the earlier panel.
    xmax = .16
    for ax, stratum in zip(axes, ["HD", "LD"]):
        row = data[data.scheme.eq("abundance_" + stratum.lower())].iloc[0]
        colors = [MAP_REGION_COLORS[f"HA-{stratum}"], MAP_REGION_COLORS[f"LA-{stratum}"]]
        values = [float(row.fraction_a), float(row.fraction_b)]
        # Reserve the upper portion of this narrow panel for the paired
        # OR/FDR annotation; the two thin horizontal bars sit below it.
        y = np.array([.32, -.02])
        ax.barh(y, values, height=.18, color=colors, alpha=.82, edgecolor="none")
        ax.text(.98, .92,
                f"OR = {row.odds_ratio_a_vs_b:.2f}\nFDR = ${format_fdr(float(row.p_adj_bh))}$",
                transform=ax.transAxes, ha="right", va="top", fontsize=6)
        ax.set(title=f"{stratum} neoantigens", xlim=(0, xmax), ylim=(-.17, 1.0), yticks=y,
               yticklabels=["High", "Low"])
        ax.set_xticks([0, .05, .10, .15])
        ax.title.set_fontsize(6.5)
        ax.tick_params(axis="both", labelsize=6, length=2, pad=1)
        ax.xaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color="#d9d9d9", lw=.4)
        ax.set_axisbelow(True)
    fig.supylabel("epiVIP abundance", x=.24, fontsize=6.5)
    fig.supxlabel("CD8 T-cell fraction", x=.70, fontsize=6.5, y=.035)
    stem = output / "paper_Fig5c"
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(stem.with_suffix("." + ext), dpi=600, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"Wrote {stem}")
