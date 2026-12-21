"""Reproduce the public Alban portions of Figure 4 and its supplements."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

from figures.common.scoring import Scorer
from figures.common.style import set_pub_style
from figures.common.tables import write_table
from .cohorts import load_reference
from .prepare import alban_values
from .render import (compute_gridcell_fisher_p_and_or, compute_kde_fixed_grid,
                     plot_contour_ax, plot_density_ratio_ax,
                     plot_logodds_p_significance_ax, plot_panel, save)


def reproduce(source, output):
    tables = output / "tables" / "immunogenicity"
    plots = output / "plots" / "immunogenicity" / "alban"
    tables.mkdir(parents=True, exist_ok=True)
    plots.mkdir(parents=True, exist_ok=True)
    matrix = pd.read_table(Path(__file__).with_name("epitope_distance.tsv"), index_col=0)
    distances = matrix.to_numpy()
    cutoff = np.median(distances[np.triu_indices_from(distances, k=1)]) / distances.max()
    data = alban_values(Scorer("sample"), source / "immunogenicity" / "Alban", tables, load_reference(), matrix)
    data = data[["dataset", "Visibility_rank", "Dist_epidist", "RespBin"]].copy()
    data["stratum"] = np.where(data.Dist_epidist.le(cutoff), "LD", "HD")
    write_table(tables, data, "alban_values.tsv")

    set_pub_style()
    rank, dist = "Visibility_rank", "Dist_epidist"
    positive = data.loc[data.RespBin.eq("Positive")]
    negative = data.loc[data.RespBin.eq("Negative")]
    fig, axes = plt.subplots(2, 1, figsize=(1.7, 3.5))
    for ax, stratum, title in zip(axes, ("LD", "HD"), ("Low", "High")):
        plot_panel(ax, data.loc[data.stratum.eq(stratum)], rank, title=f"Alban ({title})",
                   show_ylabel=True, hide_xticks=True, pval_y=.92)
    handles = [Patch(facecolor="#629A9D", label="Non-immunogenic (NI)"),
               Patch(facecolor="#D3AD8A", label="Immunogenic (I)")]
    fig.legend(handles=handles, loc="lower center", fontsize=6, frameon=False)
    fig.subplots_adjust(bottom=.17, hspace=.45)
    save(fig, plots / "figure-4b-alban")

    fig, ax = plt.subplots(figsize=(2, 2.3), constrained_layout=True)
    _, _, p_grid, or_grid = compute_gridcell_fisher_p_and_or(positive, negative, rank, dist, dataset_name="Alban")
    plot_logodds_p_significance_ax(fig, ax, or_grid, p_grid, "Abundance", "Self-discrimination",
                                   dataset_name="Alban")
    save(fig, plots / "figure-4c-alban")

    fig, ax = plt.subplots(figsize=(1.7, 1.6))
    plot_panel(ax, data, rank, title="Alban", show_ylabel=True, hide_xticks=True, pval_y=.92)
    save(fig, plots / "supplementary-figure-4d-alban")

    x, y, pos, neg = compute_kde_fixed_grid(positive, negative, rank, dist)
    fig, ax = plt.subplots(figsize=(2.3, 2.3), constrained_layout=True)
    plot_density_ratio_ax(fig, ax, x, y, df1_density=neg, df2_density=pos,
                          xlab="Abundance", ylab="Self-discrimination", df1_name="Non-immunogenic",
                          df2_name="Immunogenic", dataset_name="Alban")
    save(fig, plots / "alban-kde-ratio")

    fig, axes = plt.subplots(2, 1, figsize=(2.3, 4.4), constrained_layout=True)
    vmin = min(pos.min(), neg.min())
    vmax = max(pos.max(), neg.max(), vmin + 1e-12)
    for ax, density, label, n in zip(axes, (neg, pos), ("Non-immunogenic", "Immunogenic"), (len(negative), len(positive))):
        plot_contour_ax(fig, ax, x, y, density, "Abundance", "Self-discrimination", title=label,
                        vmin=vmin, vmax=vmax, dataset_name="Alban", n=n)
    save(fig, plots / "supplementary-figure-5a-alban")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reproduce(args.source, args.out)
