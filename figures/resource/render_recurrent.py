"""Render recurrent-peptide correlation matrices with the manuscript clustering rule."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.metrics.pairwise import nan_euclidean_distances

from figures.common.style import set_pub_style

PROTEASOME = ("PSMB5", "PSMB6", "PSMB7", "PSMB8", "PSMB9", "PSMB10",
              "PSME1", "PSME2", "PSME3", "PSME4", "PSMF1", "PSMD12")
RESIDUES = ("V", "L", "A", "I", "Other")
RESIDUE_COLORS = ["#1B9E77", "#D95F02", "#7570B3", "#E7298A", "#66A61E"]
CATEGORY = ("pMHC assembly", "Proteasome", "Ubiquitination", "Trafficking", "Immune signaling", "Other")
CATEGORY_COLORS = ["#8DD3C7", "#FFFFB3", "#BEBADA", "#FB8072", "#80B1D3", "#FDB462"]


def cluster(matrix):
    """Compute complete linkage with Euclidean distance over pairwise observed entries."""
    if np.isfinite(matrix).all():
        return linkage(matrix, method="complete", metric="euclidean")
    distance = nan_euclidean_distances(matrix)
    if np.isnan(distance).any():
        raise ValueError("Cannot cluster profiles without shared finite observations.")
    return linkage(squareform(distance, checks=False), method="complete")


def plot(matrix, terminal_residue, category, output, stem, show_genes):
    row_tree, column_tree = cluster(matrix.to_numpy()), cluster(matrix.to_numpy().T)
    rows, columns = leaves_list(row_tree), leaves_list(column_tree)
    matrix = matrix.iloc[rows, columns]
    residue = terminal_residue.reindex(matrix.index)
    residue = residue.where(residue.isin(RESIDUES[:-1]), "Other")
    limit = np.nanmax(np.abs(matrix.to_numpy()))
    palette = LinearSegmentedColormap.from_list("pearson", ["#61AACF", "white", "#DA9599"])
    fig = plt.figure(figsize=(3.6 if show_genes else 3.8, 2.8))
    grid = fig.add_gridspec(3, 3, width_ratios=(.15, 1, .045), height_ratios=(.13, .04, 1),
                           left=.09, right=.86, top=.94, bottom=.26, wspace=.02, hspace=.02)
    rows_ax = fig.add_subplot(grid[2, 0])
    dendrogram(row_tree, ax=rows_ax, orientation="left", no_labels=True, color_threshold=0, above_threshold_color="black")
    rows_ax.invert_yaxis()
    rows_ax.set_axis_off()
    columns_ax = fig.add_subplot(grid[0, 1])
    dendrogram(column_tree, ax=columns_ax, orientation="top", no_labels=True, color_threshold=0, above_threshold_color="black")
    columns_ax.set_axis_off()
    ax = fig.add_subplot(grid[2, 1])
    image = ax.imshow(matrix, aspect="auto", cmap=palette, vmin=-limit, vmax=limit,
                      interpolation="nearest", rasterized=True)
    ax.set(yticks=[], xticks=[])
    ax.set_xlabel("Genes")
    if show_genes:
        ax.set_xticks(range(len(matrix.columns)), matrix.columns, rotation=90, fontsize=6)
    rax = fig.add_subplot(grid[2, 2])
    rax.imshow(np.array([RESIDUES.index(label) for label in residue])[:, None], aspect="auto",
               cmap=ListedColormap(RESIDUE_COLORS), vmin=0, vmax=len(RESIDUES)-1, interpolation="nearest")
    rax.set_axis_off()
    handles = [Patch(facecolor=color, label=name) for name, color in zip(RESIDUES, RESIDUE_COLORS)]
    fig.legend(handles=handles, title="C-terminus", loc="upper left", bbox_to_anchor=(.87, .88),
               frameon=False, handlelength=.7, fontsize=5, title_fontsize=6)
    if not show_genes:
        cax = fig.add_subplot(grid[1, 1])
        labels = [CATEGORY.index(category.get(column, "Other")) for column in matrix.columns]
        cax.imshow(np.array(labels)[None, :], aspect="auto", cmap=ListedColormap(CATEGORY_COLORS),
                   vmin=0, vmax=len(CATEGORY)-1, interpolation="nearest")
        cax.set_axis_off()
        labels = [Patch(facecolor=color, label=name) for name, color in zip(CATEGORY, CATEGORY_COLORS)]
        fig.legend(handles=labels, title="Regulator category", loc="upper left", bbox_to_anchor=(.87, .51),
                   frameon=False, handlelength=.7, fontsize=5, title_fontsize=6)
    colorbar = fig.colorbar(image, cax=fig.add_axes([.45, .035, .30, .025]), orientation="horizontal",
                           ticks=[-limit, 0, limit], format="%.2f")
    colorbar.ax.set_title("Pearson", fontsize=6, pad=1)
    for ext in ("svg", "png", "pdf"):
        fig.savefig(output / f"{stem}.{ext}", bbox_inches="tight", transparent=True)
    plt.close(fig)


def render(inputs, output):
    set_pub_style()
    data = pd.read_table(inputs / "lung_partial_correlations.tsv.gz")
    if "PEP_SEQ" in data:
        data = data.assign(PEPTIDE_ID=data.PEP_SEQ, C_TERMINUS=data.PEP_SEQ.str[-1])
    terminal_residue = data[["PEPTIDE_ID", "C_TERMINUS"]].drop_duplicates().set_index("PEPTIDE_ID").C_TERMINUS
    matrix = data[["PEPTIDE_ID", "GENE_NAME", "Pearson"]].drop_duplicates().pivot(
        index="PEPTIDE_ID", columns="GENE_NAME", values="Pearson")
    annotations = pd.read_table(inputs / "regulatory_gene_annotations.tsv").drop_duplicates("gene")
    categories = annotations.set_index("gene").Category.to_dict()
    plot(matrix.loc[:, list(PROTEASOME)], terminal_residue, categories, output, "figure-2i", True)
    plot(matrix, terminal_residue, categories, output, "supplementary-figure-1h", False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(args.inputs, args.out)
