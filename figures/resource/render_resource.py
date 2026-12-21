"""Render the manuscript resource and platform-comparison plots."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
import seaborn as sns

from figures.common.style import set_pub_style


def save(fig, output, name):
    for ext in ("svg", "png", "pdf"):
        fig.savefig(output / f"{name}.{ext}", bbox_inches="tight", transparent=True)
    plt.close(fig)


def resource_counts(data, output):
    data = data.assign(tissue_group=data.sample_type + " / " + data.tissue)
    order = data.groupby(["sample_type", "tissue_group"], sort=False).sample_profiles.sum().sort_values(ascending=False)
    groups = [label for category in ("Tumor", "Normal", "Cell line")
              for kind, label in order.index if kind == category]
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 3.2), sharex=True)
    for ax, field, title in zip(axes, ("sample_profiles", "peptide_observations"),
                                ("Sample number", "pMHC number (Log10)")):
        values = data.pivot(index="tissue_group", columns="split", values=field).reindex(groups)
        values = values.reindex(columns=["Training", "Validation", "Test"]).fillna(0)
        if field == "peptide_observations":
            values = np.log10(values.where(values.gt(0), 1))
        values.plot.bar(stacked=True, color=["#386cb0", "#ffff99", "#fdc086"], legend=ax is axes[0], ax=ax)
        ax.set_ylabel(title)
        ax.set_xlabel("")
        sns.despine(ax=ax)
    axes[0].legend(frameon=False, loc="upper center")
    axes[-1].tick_params(axis="x", labelrotation=55)
    for label in axes[-1].get_xticklabels():
        label.set_horizontalalignment("right")
    fig.tight_layout()
    save(fig, output, "figure-2b-counts")


def resource_correlations(data, output):
    fig, ax = plt.subplots(figsize=(2.8, 1.2))
    sns.violinplot(data=data, y="predictor", x="spearman", hue="predictor", inner="box",
                   cut=0, linewidth=.8, palette={"netMHCpan": "#00A59D", "Source mRNA": "#727CA3"},
                   ax=ax, legend=False)
    ax.set(title="Correlation with abundance", ylabel="", xlabel="Spearman correlation")
    fig.tight_layout()
    save(fig, output, "figure-2c")


def supplementary_platforms(inputs, output):
    data = pd.read_table(inputs / "platform_lfq_plex.tsv")
    fig, ax = plt.subplots(figsize=(2.5, 2.3))
    sns.scatterplot(data, x="Log_TMT", y="Log_PD", s=10, alpha=.6, ax=ax)
    sns.regplot(data, x="Log_TMT", y="Log_PD", scatter=False, seed=0, line_kws={"linewidth": .7, "color": "red"}, ax=ax)
    rho, p = pearsonr(data.Log_TMT, data.Log_PD)
    ax.set(xlabel="DDA-plex", ylabel="DDA-LFQ", title="Intensity (Log)")
    ax.annotate(f"r = {rho:.2f}\n$p$ = {p:.2g}", xy=(.05, .85), xycoords="axes fraction", fontsize=6)
    save(fig, output, "supplementary-figure-1a")
    data = pd.read_table(inputs / "platform_dda_dia.tsv")
    fig, ax = plt.subplots(figsize=(2.5, 2.3))
    sns.histplot(data.Pearson.dropna(), bins=10, color=sns.color_palette("pastel")[0], ax=ax)
    ax.set(xlabel="Pearson correlation", ylabel="Sample count", title="DDA-LFQ vs DIA-LFQ")
    fig.tight_layout()
    save(fig, output, "supplementary-figure-1b")
    counts = pd.read_table(inputs / "ovarian_pipeline_counts.tsv")
    counts["log10_count"] = np.log10(counts.value)
    fig, ax = plt.subplots(figsize=(2.5, 2.3))
    sns.boxplot(data=counts, x="pipeline", y="log10_count", hue="type", fliersize=1.5, ax=ax)
    ax.set(xlabel="Pipeline", ylabel="Peptide Count (Log10)")
    ax.legend(title="", loc="upper center", ncol=2, bbox_to_anchor=(.5, 1.1))
    save(fig, output, "supplementary-figure-1c")
    data = pd.read_table(inputs / "ovarian_pipeline_correlations.tsv")
    data["comparison"] = data.pipeline_a + "\n&\n" + data.pipeline_b
    fig, ax = plt.subplots(figsize=(2.5, 2.3))
    sns.boxplot(data=data, x="comparison", y="pearson", fliersize=1.5, ax=ax)
    ax.set(xlabel="Pipeline comparison", ylabel="Pearson correlation")
    save(fig, output, "supplementary-figure-1d")


def reference_normalization(inputs, output):
    data = pd.read_table(inputs / "test3_reference_normalization.tsv")
    data["Visibility_transform"] = data.Visibility_rank ** .5
    for measure, label, panel in (("PRED", "Prediction raw score", "b"),
                                  ("Visibility_transform", "Prediction percentile", "c")):
        fig, ax = plt.subplots(figsize=(2.5, 2))
        sns.kdeplot(data, x=measure, hue="SAMPLE_NAME", ax=ax)
        ax.set_xlabel(label)
        ax.get_legend().set_title("")
        save(fig, output, "supplementary-figure-4" + panel)


def counts_and_correlations(inputs, output):
    resource_counts(pd.read_table(inputs / "resource_counts_for_plot.tsv"), output)
    resource_correlations(pd.read_table(inputs / "resource_abundance_correlations.tsv"), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    options = {"resource": counts_and_correlations, "platform": supplementary_platforms,
               "reference": reference_normalization}
    parser.add_argument("--panel", choices=options, action="append")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    set_pub_style()
    for panel in args.panel or options:
        options[panel](args.inputs, args.out)
