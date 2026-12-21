"""Render the mutation abundance ranges and point distributions from saved plotting data."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd

from figures.common.style import set_pub_style

ABUNDANCE = "epivip_abundance_visibility_ref"


def plot_combined(
    site_mutation: pd.DataFrame,
    summary: pd.DataFrame,
    slides: list[str],
    abundance_threshold: float,
    output: Path,
) -> None:
    """One grouped panel; colour encodes the fixed mutation self-score."""
    colour_map = LinearSegmentedColormap.from_list(
        "self_discrimination", ["#9e9ac8", "#6a3d9a", "#2d004b"], N=256,
    )
    norm = Normalize(summary.self_discrimination.min(), summary.self_discrimination.max())
    ordered_rows: list[tuple[float, pd.Series]] = []
    group_midpoints: dict[str, float] = {}
    y_position = 0.0
    for slide in slides:
        group = summary.loc[summary["sample"].eq(slide)].sort_values("self_discrimination")
        start = y_position
        for _, row in group.iterrows():
            ordered_rows.append((y_position, row))
            y_position += 1
        group_midpoints[slide] = (start + y_position - 1) / 2
        y_position += .65

    fig, ax = plt.subplots(figsize=(5.35, 8.15))
    fig.subplots_adjust(left=.30, right=.86, bottom=.06, top=.985)
    labels, ticks = [], []
    rng = np.random.default_rng(20260805)
    for y, row in ordered_rows:
        observed = site_mutation.loc[
            site_mutation["sample"].eq(row["sample"])
            & site_mutation.gene.eq(row.gene)
            & site_mutation.protein_change.eq(row.protein_change), ABUNDANCE
        ].to_numpy(float)
        colour = colour_map(norm(row.self_discrimination))
        ax.hlines(y, row.abundance_min, row.abundance_max, color=colour, lw=1.25, alpha=.95, zorder=1)
        ax.scatter(observed, y + rng.uniform(-.10, .10, size=len(observed)), s=8,
                   color=colour, alpha=.48, linewidths=0, rasterized=True, zorder=2)
        ax.scatter(row.abundance_median, y, s=15, color="#222222", marker="|", linewidths=.9, zorder=3)
        ticks.append(y)
        labels.append(f"{row.gene} {row.protein_change}")

    for slide, midpoint in group_midpoints.items():
        ax.text(-.39, midpoint, slide, transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=6.3, fontweight="bold", clip_on=False)
    group_starts = [min(y for y, row in ordered_rows if row["sample"] == slide) for slide in slides][1:]
    for boundary in group_starts:
        ax.axhline(boundary - .825, color="#999999", lw=.35, zorder=0)
    ax.axvline(abundance_threshold, color="black", linestyle="--", lw=.65, zorder=0)
    ax.text(abundance_threshold - .012, 1.003, "Low", transform=ax.get_xaxis_transform(),
            ha="right", va="bottom", fontsize=6)
    ax.text(abundance_threshold + .012, 1.003, "High", transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", fontsize=6)
    ax.set(yticks=ticks, yticklabels=labels, xlim=(0, 1), ylim=(-.5, y_position - .15),
           xlabel="epiVIP abundance")
    ax.invert_yaxis()
    ax.xaxis.label.set_size(6.5)
    ax.tick_params(axis="x", labelsize=6, length=1.8, pad=1)
    ax.tick_params(axis="y", labelsize=6, length=0, pad=2)
    ax.spines[["top", "right"]].set_visible(False)
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=colour_map), ax=ax,
                            fraction=.06, pad=.03, aspect=22)
    colorbar.set_label("Self-discrimination", size=6.5, labelpad=2)
    colorbar.ax.tick_params(labelsize=6, length=1.5, pad=1)
    stem = output / "top10_nine_slide_mutation_epivip_abundance_ranges_combined"
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(stem.with_suffix("." + extension), dpi=600, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"Wrote {stem}")


def plot_compact_slide_strips(
    summary: pd.DataFrame,
    slides: list[str],
    abundance_threshold: float,
    output: Path,
) -> None:
    """Compact main-figure view: unlabelled mutation ranges nested within slides."""
    colour_map = LinearSegmentedColormap.from_list(
        "self_discrimination", ["#9e9ac8", "#6a3d9a", "#2d004b"], N=256,
    )
    norm = Normalize(summary.self_discrimination.min(), summary.self_discrimination.max())
    fig, ax = plt.subplots(figsize=(3.0, 2.5))
    fig.subplots_adjust(left=.17, right=.86, bottom=.19, top=.97)
    positions = np.arange(len(slides), 0, -1)
    for position, slide in zip(positions, slides):
        rows = summary.loc[summary["sample"].eq(slide)].sort_values("self_discrimination")
        offsets = np.linspace(-.30, .30, len(rows)) if len(rows) > 1 else np.array([0.0])
        for offset, row in zip(offsets, rows.itertuples(index=False)):
            colour = colour_map(norm(row.self_discrimination))
            y = position + offset
            ax.hlines(y, row.abundance_min, row.abundance_max, color=colour, lw=1.3, alpha=.9, zorder=2)
            ax.scatter(row.abundance_median, y, s=10, color=colour, linewidths=0, zorder=3)
    for boundary in positions[:-1] - .5:
        ax.axhline(boundary, color="#9a9a9a", linestyle="--", lw=.45, alpha=.9, zorder=0)
    ax.axvline(abundance_threshold, color="black", linestyle="--", lw=.65, zorder=1)
    ax.text(abundance_threshold - .012, 1.003, "Low", transform=ax.get_xaxis_transform(),
            ha="right", va="bottom", fontsize=6)
    ax.text(abundance_threshold + .012, 1.003, "High", transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", fontsize=6)
    ax.set(xlim=(0, 1), ylim=(.4, len(slides) + .6), yticks=positions, yticklabels=slides,
           xlabel="epiVIP abundance")
    ax.xaxis.label.set_size(6.5)
    ax.tick_params(axis="x", labelsize=6, length=1.8, pad=1)
    ax.tick_params(axis="y", labelsize=6.5, length=0, pad=2)
    ax.spines[["top", "right"]].set_visible(False)
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=colour_map), ax=ax,
                            fraction=.065, pad=.035, aspect=18)
    colorbar.set_label("Self-discrimination", size=6.5, labelpad=2)
    colorbar.ax.tick_params(labelsize=6, length=1.5, pad=1)
    stem = output / "top10_nine_slide_mutation_epivip_range_strips_main_figure"
    for extension in ["png", "pdf", "svg"]:
        fig.savefig(stem.with_suffix("." + extension), dpi=600, bbox_inches="tight", transparent=True)
    plt.close(fig)
    print(f"Wrote {stem}")


def render(inputs, output):
    set_pub_style()
    summary = pd.read_table(inputs / "spatial_mutation_ranges.tsv")
    sites = pd.read_table(inputs / "spatial_mutation_points.tsv.gz")
    plot = json.loads((inputs / "spatial_mutation_config.json").read_text())
    plot_combined(sites, summary, plot["slides"], plot["threshold"], output)
    plot_compact_slide_strips(summary, plot["slides"], plot["threshold"], output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(args.inputs, args.out)
