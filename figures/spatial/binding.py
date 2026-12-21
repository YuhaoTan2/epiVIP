"""Original manuscript spatial plotting functions."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from figures.common.style import set_pub_style

MAP_REGION_COLORS = {"HA-HD": "#762a83", "LA-HD": "#e66101", "HA-LD": "#1b9e77", "LA-LD": "#377eb8"}

GROUPS = ["HA_Strong", "HA_Weak", "LA_Strong", "LA_Weak"]
DISPLAY = {
    "HA_Strong": "High abundance +\nstrong binder",
    "HA_Weak": "High abundance +\nweak binder",
    "LA_Strong": "Low abundance +\nstrong binder",
    "LA_Weak": "Low abundance +\nweak binder",
}
COLORS = {
    "HA_Strong": "#e7298a",
    "HA_Weak": "#a65628",
    "LA_Strong": "#66a61e",
    "LA_Weak": "#17becf",
}
MAIN_MODULES = [
    "published_module_Oliveira_2021_Progen_Ex",
    "published_module_Oliveira_2021_Terminal_Ex",
]
SUPPLEMENT_MODULES = [
    "published_module_Oliveira_2021_CD8_Mem",
    "published_module_Oliveira_2021_Em",
    "published_module_Oliveira_2021_Activated",
    "published_module_Oliveira_2021_Prolif",
]
MODULE_LABELS = {
    "published_module_Oliveira_2021_CD8_Mem": "CD8-memory score",
    "published_module_Oliveira_2021_Em": "Effector-memory score",
    "published_module_Oliveira_2021_Activated": "Activated score",
    "published_module_Oliveira_2021_Progen_Ex": "Progenitor-exhausted score",
    "published_module_Oliveira_2021_Terminal_Ex": "Terminal-exhausted score",
    "published_module_Oliveira_2021_Prolif": "Proliferating score",
}
COMPARISONS = [
    "HA_Strong_vs_HA_Weak",
    "HA_Strong_vs_LA_Strong",
    "HA_Strong_vs_LA_Weak",
    "HA_Weak_vs_LA_Strong",
    "HA_Weak_vs_LA_Weak",
    "LA_Strong_vs_LA_Weak",
]
PAIR_POSITIONS = {
    "HA_Strong_vs_HA_Weak": (.905, .678),
    "HA_Strong_vs_LA_Strong": (.905, .452),
    "HA_Strong_vs_LA_Weak": (.905, .225),
    "HA_Weak_vs_LA_Strong": (.678, .452),
    "HA_Weak_vs_LA_Weak": (.678, .225),
    "LA_Strong_vs_LA_Weak": (.452, .225),
}


def density(ax: plt.Axes, values: np.ndarray, grid: np.ndarray,
            baseline: float, color: str) -> None:
    if np.nanstd(values) > 1e-10:
        curve = gaussian_kde(values)(grid)
    else:
        width = max(np.ptp(grid) / 30, 1e-5)
        curve = np.exp(-((grid - values[0]) / width) ** 2)
    curve = curve / curve.max() * .30
    ax.fill_between(grid, baseline, baseline + curve, color=color,
                    alpha=.62, linewidth=0, zorder=2)
    ax.plot(grid, baseline + curve, color="#333333", lw=.45, zorder=3)
    median = float(np.median(values))
    ax.plot([median, median], [baseline, baseline + np.interp(median, grid, curve)],
            color="#333333", lw=.45, zorder=4)


def fdr_stars(fdr: float) -> str:
    return "***" if fdr < .001 else "**" if fdr < .01 else "*"


def comparison_line(ax: plt.Axes, x: float, lower: float,
                    upper: float, stars: str) -> None:
    ax.plot([x, x], [lower, upper], color="0.25", lw=.5,
            clip_on=False, zorder=5)
    ax.text(x + .0025, (lower + upper) / 2, "\n".join(stars),
            ha="left", va="center", fontsize=6, linespacing=.42)




def plot_module(ax: plt.Axes, values: dict[str, np.ndarray],
                pairs: pd.DataFrame, module: str, show_y: bool) -> None:
    combined = np.concatenate(list(values.values()))
    low, high = np.quantile(combined, [.001, .999])
    spread = max(high - low, .01)
    grid = np.linspace(low - .16 * spread, high + .16 * spread, 300)
    baselines = np.linspace(.76, .08, len(GROUPS))
    for group, baseline in zip(GROUPS, baselines):
        density(ax, values[group], grid, baseline, COLORS[group])

    ax.set(
        xlim=(grid.min(), grid.max() + .48 * spread),
        ylim=(.02, 1.08),
        xlabel="Gene module score",
        title=f"LD: {MODULE_LABELS[module].removesuffix(' score')}",
    )
    if show_y:
        ax.set(
            yticks=[x + .145 for x in baselines],
            yticklabels=[f"{DISPLAY[group]}\n(n = {len(values[group])})" for group in GROUPS],
        )
        ax.tick_params(axis="y", labelsize=6, length=0, pad=1)
    else:
        ax.set(yticks=[])
    ax.tick_params(axis="x", labelsize=6, length=1.5, pad=1)
    ax.title.set_fontsize(7)
    ax.xaxis.label.set_size(6.5)
    ax.spines[["left", "right", "top"]].set_visible(False)

    significant = pairs[
        pairs.module.eq(module)
        & pairs.comparison.isin(COMPARISONS)
        & pairs.p_adj_bh.lt(.05)
    ].copy()
    comparison_order = {name: index for index, name in enumerate(COMPARISONS)}
    significant["_order"] = significant.comparison.map(comparison_order)
    for line, row in enumerate(significant.sort_values("_order").itertuples(index=False)):
        lower, upper = PAIR_POSITIONS[row.comparison]
        comparison_line(
            ax,
            grid.max() + (.045 + line * .075) * spread,
            lower,
            upper,
            fdr_stars(row.p_adj_bh),
        )
