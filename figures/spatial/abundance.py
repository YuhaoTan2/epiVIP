"""Original manuscript spatial plotting functions."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from figures.common.style import set_pub_style

MAP_REGION_COLORS = {"HA-HD": "#762a83", "LA-HD": "#e66101", "HA-LD": "#1b9e77", "LA-LD": "#377eb8"}

MAIN_MODULES = [
    "published_module_Oliveira_2021_Progen_Ex",
    "published_module_Oliveira_2021_Terminal_Ex",
    "published_module_Oliveira_2021_Em",
]
SUPPLEMENT_MODULES = [
    "published_module_Oliveira_2021_CD8_Mem",
    "published_module_Oliveira_2021_Activated",
    "published_module_Oliveira_2021_Prolif",
]
MODULE_LABELS = {
    "published_module_Oliveira_2021_CD8_Mem": "CD8-memory module score",
    "published_module_Oliveira_2021_Em": "Effector-memory module score",
    "published_module_Oliveira_2021_Activated": "Activated module score",
    "published_module_Oliveira_2021_Progen_Ex": "Progenitor-exhausted module score",
    "published_module_Oliveira_2021_Terminal_Ex": "Terminal-exhausted module score",
    "published_module_Oliveira_2021_Prolif": "Proliferating module score",
}


def short(name: str) -> str:
    return MODULE_LABELS.get(name, name.removeprefix("published_module_").replace("_slash_", "/").replace("_", " "))


def panel_title(name: str) -> str:
    """Compact headings keep the fixed-height three-column panel legible."""
    return {
        "published_module_Oliveira_2021_Progen_Ex": "Progenitor-exhausted",
        "published_module_Oliveira_2021_Terminal_Ex": "Terminal-exhausted",
        "published_module_Oliveira_2021_Em": "Effector-memory",
        "published_module_Oliveira_2021_CD8_Mem": "CD8-memory",
        "published_module_Oliveira_2021_Activated": "Activated",
        "published_module_Oliveira_2021_Prolif": "Proliferating",
    }.get(name, short(name))


def fdr_label(value: float) -> str:
    if value >= .001:
        return f"FDR = {value:.3f}"
    exponent = int(np.floor(np.log10(value)))
    mantissa = value / 10 ** exponent
    return rf"FDR = ${mantissa:.1f} \times 10^{{{exponent}}}$"


def region_colors(stratum: str) -> dict[str, str]:
    """Use the exact four-class HA/LA colours in the RCC_2 region map."""
    return {"HA": MAP_REGION_COLORS[f"HA-{stratum}"], "LA": MAP_REGION_COLORS[f"LA-{stratum}"]}


def draw_density(ax: plt.Axes, values: np.ndarray, grid: np.ndarray, baseline: float, color: str, alpha: float = .76, height: float = .52) -> None:
    if np.nanstd(values) < 1e-10:
        density = np.exp(-((grid - float(values[0])) / max(np.ptp(grid) / 30, 1e-5)) ** 2)
    else:
        density = gaussian_kde(values)(grid)
    density = density / density.max() * height
    ax.fill_between(grid, baseline, baseline + density, color=color, alpha=alpha, linewidth=0, zorder=2)
    ax.plot(grid, baseline + density, color="#333333", lw=.45, zorder=3)
    median = float(np.median(values))
    height = float(np.interp(median, grid, density))
    ax.plot([median, median], [baseline, baseline + height], color="#333333", lw=.45, zorder=4)




def score_values(scores: pd.DataFrame, stratum: str, module: str) -> dict[str, np.ndarray]:
    subset = scores[(scores.scheme.eq("abundance_" + stratum.lower())) & scores.region.isin(["HA", "LA"])]
    return {region: subset.loc[subset.region.eq(region), module].dropna().to_numpy(float) for region in ["HA", "LA"]}


def grouped_density_figure(tests: pd.DataFrame, scores: pd.DataFrame, modules: list[str], stem: Path,
                           height: float, exact_canvas: bool = False, ridge_height: float = .42,
                           y_max: float = .65, row_hspace: float = .34, width: float = 4.6, left: float = .18,
                           center_xlabel_only: bool = False) -> None:
    """Three program columns and LD/HD high/low abundance density rows."""
    rows = [("LD", "HA", "LD\nHigh abundance"), ("LD", "LA", "LD\nLow abundance"),
            ("HD", "HA", "HD\nHigh abundance"), ("HD", "LA", "HD\nLow abundance")]
    fig = plt.figure(figsize=(width, height))
    grid = fig.add_gridspec(5, len(modules), height_ratios=[1, 1, .17, 1, 1],
                            left=left, right=.965, bottom=.14, top=.82, hspace=row_hspace, wspace=.10)
    axes = [[fig.add_subplot(grid[row, column]) for column in range(len(modules))]
            for row in [0, 1, 3, 4]]
    count_lookup = (scores[scores.scheme.isin(["abundance_hd", "abundance_ld"]) & scores.region.isin(["HA", "LA"])]
                    .groupby(["scheme", "region"]).size())
    for column, module in enumerate(modules):
        all_values = np.concatenate([
            score_values(scores, stratum, module)[region]
            for stratum, region, _ in rows
        ])
        low, high = np.quantile(all_values, [.001, .999])
        spread = max(high - low, .01)
        grid = np.linspace(low - .16 * spread, high + .16 * spread, 300)
        axes[0][column].set_title(panel_title(module), fontsize=6, pad=2, loc="center")
        for row_index, (stratum, region, row_label) in enumerate(rows):
            ax = axes[row_index][column]
            values = score_values(scores, stratum, module)[region]
            color = region_colors(stratum)[region]
            draw_density(ax, values, grid, .05, color, alpha=.58, height=ridge_height)
            ax.set(xlim=(grid.min(), grid.max()), ylim=(0, y_max), yticks=[])
            ax.tick_params(axis="x", labelsize=6, length=1.5, pad=1)
            ax.spines[["left", "right", "top"]].set_visible(False)
            if column == 0:
                n = int(count_lookup.loc[("abundance_" + stratum.lower(), region)])
                abundance_label = "High\nabundance" if region == "HA" else "Low\nabundance"
                ax.set_ylabel(f"{abundance_label}\n(n = {n})", fontsize=6, rotation=0,
                              ha="center", va="center", labelpad=20)
            if row_index < len(rows) - 1:
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.set_xlabel("Gene module score" if not center_xlabel_only or column == 1 else "",
                              fontsize=6.5, labelpad=1)
            if region == "HA":
                test = tests[(tests.stratum.eq(stratum)) & tests.module.eq(module)]
                if test.empty:
                    raise ValueError(f"Missing test: {stratum}, {module}")
                ax.text(.98, .92, fdr_label(float(test.iloc[0].p_adj_bh)), transform=ax.transAxes,
                        ha="right", va="top", fontsize=6)
    # LD and HD sit midway beside their respective two-row brackets.
    upper = axes[0][0].get_position()
    upper_low = axes[1][0].get_position()
    lower = axes[2][0].get_position()
    lower_low = axes[3][0].get_position()
    x = .01
    for label, top, bottom in [("LD", upper, upper_low), ("HD", lower, lower_low)]:
        y_top, y_bottom = top.y1, bottom.y0
        fig.add_artist(Line2D([x + .04, x + .04], [y_bottom, y_top], transform=fig.transFigure,
                              color="0.25", lw=.6, clip_on=False))
        fig.text(x, (y_top + y_bottom) / 2, label, ha="left", va="center", fontsize=6.5, fontweight="bold")
    for ext in ["png", "pdf", "svg"]:
        kwargs = {"dpi": 600, "transparent": True}
        if not exact_canvas:
            kwargs["bbox_inches"] = "tight"
        fig.savefig(stem.with_suffix("." + ext), **kwargs)
    plt.close(fig)
