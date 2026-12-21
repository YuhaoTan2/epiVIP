#!/usr/bin/env python
"""Render publication-style GSEA plots for the ICB Oliveira CD8 modules."""

from __future__ import annotations

import argparse
from pathlib import Path


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

from figures.common.style import set_pub_style


COHORTS = ["Liu", "SU2C", "Riaz"]
MODULE_LABELS = {
    "Oliveira_2021_CD8_Mem": "Memory",
    "Oliveira_2021_Em": "Effector memory",
    "Oliveira_2021_Activated": "Activated",
    "Oliveira_2021_Progen_Ex": "Progenitor exhausted",
    "Oliveira_2021_Prolif": "Proliferating",
    "Oliveira_2021_Terminal_Ex": "Terminally exhausted",
}


def stars(q: float) -> str:
    return "***" if q < 0.001 else "**" if q < 0.01 else "*" if q < 0.05 else ""


def save_all(fig: plt.Figure, stem: str, output: Path) -> None:
    for suffix in ("pdf", "svg", "png"):
        fig.savefig(output / f"{stem}.{suffix}", bbox_inches="tight", transparent=True, dpi=600)


def enrichment_curve(stats: pd.DataFrame, genes: set[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hits = stats["gene"].isin(genes).to_numpy()
    values = stats["statistic"].to_numpy(float)
    hit_weight = np.abs(values[hits])
    p_hit = np.zeros(len(stats))
    p_hit[hits] = hit_weight / hit_weight.sum()
    p_miss = np.zeros(len(stats))
    p_miss[~hits] = 1.0 / (~hits).sum()
    return np.cumsum(p_hit - p_miss), hits, values


def plot_running_enrichment(fig, outer, stats: pd.DataFrame, genes: set[str], cohort: str, result: pd.Series) -> None:
    ax_es = fig.add_subplot(outer)
    running, hits, values = enrichment_curve(stats, genes)
    x = np.arange(1, len(stats) + 1)
    peak = int(np.argmax(running)) if result["ES"] >= 0 else int(np.argmin(running))
    ax_es.plot(x, running, color="#b2182b" if result["NES"] >= 0 else "#2166ac", lw=0.8)
    ax_es.axhline(0, color="0.55", lw=0.45)
    ax_es.axvline(x[peak], color="0.55", lw=0.45, ls=":")
    ax_es.set_title(cohort, pad=2)
    ax_es.text(0.98, 0.98, f"NES={result['NES']:.2f}\nFDR={result['FDR_BH_within_cohort']:.3f}",
               ha="right", va="top", transform=ax_es.transAxes, fontsize=6)
    ax_es.scatter(x[hits], np.zeros(hits.sum()), marker="|", s=18, color="black", linewidths=0.45, zorder=3)
    ax_es.set_xlabel("Rank")
    ax_es.set_ylabel("Enrichment score")
    for side in ("top", "right"):
        ax_es.spines[side].set_visible(False)


def plot_heatmap(ax, data: pd.DataFrame, marker: str, show_ylabels: bool = True) -> None:
    modules = list(MODULE_LABELS)
    sub = data.loc[data["marker"].eq(marker)].copy()
    nes = sub.pivot(index="pathway", columns="cohort", values="NES").reindex(index=modules, columns=COHORTS)
    fdr = sub.pivot(index="pathway", columns="cohort", values="FDR_BH_within_cohort").reindex(index=modules, columns=COHORTS)
    limit = max(1.0, float(np.nanmax(np.abs(nes.to_numpy()))))
    image = ax.imshow(nes, cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0, vmin=-limit, vmax=limit), aspect="auto")
    for i in range(nes.shape[0]):
        for j in range(nes.shape[1]):
            color = "white" if abs(nes.iat[i, j]) > limit * 0.52 else "black"
            ax.text(j, i, stars(fdr.iat[i, j]), ha="center", va="center", fontsize=6, color=color)
    ax.set_xticks(range(len(COHORTS)), COHORTS)
    ax.set_yticks(range(len(modules)))
    ax.set_yticklabels([MODULE_LABELS[x] for x in modules] if show_ylabels else [])
    ax.set_title(f"{marker} High vs Low")
    for edge in np.arange(-0.5, len(COHORTS), 1):
        ax.axvline(edge, color="white", lw=0.5)
    for edge in np.arange(-0.5, len(modules), 1):
        ax.axhline(edge, color="white", lw=0.5)
    return image


def render(inputs: Path, output: Path) -> None:
    set_pub_style()
    results = pd.read_table(inputs / "icb_gsea_results.tsv")
    ranks = pd.read_table(inputs / "icb_gsea_ranks.tsv.gz")
    modules = pd.read_table(inputs / "icb_gsea_modules.tsv").set_index("module")
    pathway = "Oliveira_2021_Progen_Ex"
    genes = set(modules.loc[pathway, "genes"].split(";"))

    fig = plt.figure(figsize=(7.5, 1.75))
    grid = fig.add_gridspec(1, 3, left=0.07, right=0.995, bottom=0.23, top=0.70, wspace=0.28)
    for column, cohort in enumerate(COHORTS):
        result = results.loc[(results["marker"] == "LD-T10CA") & (results["cohort"] == cohort) & (results["pathway"] == pathway)].iloc[0]
        stat = ranks.loc[(ranks["marker"] == "LD-T10CA") & (ranks["cohort"] == cohort)].copy()
        plot_running_enrichment(fig, grid[column], stat, genes, cohort, result)
    fig.suptitle("Progenitor-exhausted program (LD-T10CA High vs Low)", y=0.86, fontsize=7)
    save_all(fig, "main_LD_T10CA_progenitor_exhausted_GSEA", output)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(6.0, 2.45), gridspec_kw={"left": 0.21, "right": 0.88, "bottom": 0.13, "top": 0.84, "wspace": 0.30})
    im_ld = plot_heatmap(axes[0], results, "LD-T10CA")
    im_hd = plot_heatmap(axes[1], results, "HD-T10CA", show_ylabels=False)
    colorbar = fig.colorbar(im_hd, ax=axes.tolist(), shrink=0.92, pad=0.03)
    colorbar.set_label("Normalized enrichment score")
    # Retain the established supplementary filename while extending its content
    # to both LD- and HD-T10CA, so downstream references continue to resolve.
    save_all(fig, "supp_LD_T10CA_all_six_Oliveira_GSEA", output)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(args.inputs, args.out)
