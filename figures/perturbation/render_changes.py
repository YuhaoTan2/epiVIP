"""Render the perturbation prediction and measured-change comparisons."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
import seaborn as sns

from figures.common.style import set_pub_style


def format_p_for_plot(p, small_thresh=1e-2, sigfigs=1, use_mathrm=True):
    if p < small_thresh and p > 0:
        base, exp = f"{p:.{sigfigs}e}".split("e")
        mant = float(base)
        exp = int(exp)
        p_sym = r"\mathrm{p}" if use_mathrm else "p"
        return rf"${p_sym}={mant:.{sigfigs}f}\times10^{{{exp}}}$"
    else:
        p_sym = r"\mathrm{p}" if use_mathrm else "p"
        return rf"${p_sym}={p:.2f}$"


def _palette_for_bool():
    # Non-regulated = neutral gray; regulated = Nature-ish blue requested (#80b1d3)
    return {False: "#d9d9d9", True: "#638ECB"}


def _xticks_with_counts(kind, counts_dict):
    if kind == "Up":
        return [f"Not Up\n(n={counts_dict.get(False, 0)})",
                f"Up\n(n={counts_dict.get(True, 0)})"]
    else:
        return [f"Not Down\n(n={counts_dict.get(False, 0)})",
                f"Down\n(n={counts_dict.get(True, 0)})"]


def plot_regulation_panels_side_by_side(data, results, sample_label, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(1.5, 2.3), sharey=True, gridspec_kw={"wspace": 0.2})

    for ax, kind in zip(axes, ["Up", "Down"]):
        p = results[kind].get("p", results[kind].get("p_value", results[kind].get("pval", np.nan)))
        p_txt = format_p_for_plot(float(p)) if np.isfinite(p) else r"$\mathrm{p}\ \text{N/A}$"
        counts = results[kind].get("counts", {})

        sns.boxplot(
            data=data, x=kind, hue=kind, y="PRED_FC", ax=ax,
            palette=_palette_for_bool(), width=0.6, fliersize=1.5,
            linewidth=1.0, showfliers=False
        )

        if ax.legend_ is not None:
            ax.legend_.remove()

        # Descriptive x-axis labels
        if kind == "Up":
            xticklabels = [
                f"Not up-regulated", # \n(n={counts.get(False, 0)})
                f"Up-regulated" # \n(n={counts.get(True, 0)})
            ]
        else:
            xticklabels = [
                f"Not down-regulated", # \n(n={counts.get(False, 0)})
                f"Down-regulated" # \n(n={counts.get(True, 0)})
            ]
        ax.set_xticklabels(xticklabels)

        # Axis and spine polish
        ax.set_xlabel("")
        if kind == "Up":
            ax.set_ylabel("Predicted abundance change")
        else:
            ax.set_ylabel("")

        sns.despine(ax=ax, top=True, right=True)

        ax.set_xticklabels(
            ax.get_xticklabels(),
            rotation=25,
            ha="right",
            rotation_mode="anchor"
        )
        ax.tick_params(axis='x', which='major', pad=0.5)

        # p-value annotation further up
        ax.text(0.5, 0.98, p_txt, transform=ax.transAxes,
                ha="center", va="bottom", fontsize=6)

    # Shared title
    # fig.suptitle(f"{sample_label} effects", fontsize=9)

    plt.tight_layout()
    for ext in ("svg", "png", "pdf"):
        fig.savefig(out_path.with_suffix("." + ext), bbox_inches="tight", transparent=True)
    plt.close(fig)

def panel_a(values, output):
    # --- Prep robust-scaled prediction vs measurement ---
    df = values.copy()

    df["scaled_PRED_FC"] = df["PRED_FC"]
    df["TRUE_FC_MATCHED"] = df["TRUE_FC"]

    # --- Filter LastAA categories: require >= required peptides (same for both metrics) ---
    required = 10
    counts_lastaa = df.groupby("LastAA").size()
    keep_lastaa = counts_lastaa[counts_lastaa >= required].index
    df = df[df["LastAA"].isin(keep_lastaa)].copy()

    # --- Long format for plotting (hue = Metric) ---
    plot_df = df.melt(
        id_vars="LastAA",
        value_vars=["scaled_PRED_FC", "TRUE_FC_MATCHED"],
        var_name="Metric",
        value_name="Value"
    )

    # Friendlier hue labels
    plot_df["Metric"] = plot_df["Metric"].map({
        "scaled_PRED_FC": "Prediction",
        "TRUE_FC_MATCHED": "Measurement"
    })

    # --- Order x by median Value across both metrics (like the reference) ---
    median_order = (
        plot_df.groupby("LastAA")["Value"]
        .median()
        .sort_values()
        .index.tolist()
    )

    # --- Plot: boxplot, outside legend, y=0 line, reference-style axes ---
    plt.figure(figsize=(4, 2.5))
    ax = sns.boxplot(
        data=plot_df,
        x="LastAA", y="Value",
        hue="Metric",
        order=median_order,
        width=0.6,
        fliersize=1.5,
        linewidth=0.8,
        palette={"Prediction": "#D3AD8A", "Measurement": "#629A9D"}
    )

    ax.set_xlabel("C-terminus amino acid")
    ax.set_ylabel("Abundance change")
    # ax.set_title("Comparing prediction and measurement in A549 PSME4 KD", pad=25)

    # y=0 line and limits similar to reference
    ax.axhline(0, color="black", lw=1, ls="--")
    ax.set_ylim(-3, 3)

    # --- Single count annotation per LastAA (same for both metrics) ---
    y_top = 3.1
    for i, aa in enumerate(median_order):
        n = int(counts_lastaa.get(aa, 0))
        ax.text(i, y_top, f"n={n}", ha="center", va="bottom", fontsize=6)

    # Legend outside
    ax.legend(
        title="",
        loc="lower right",
        frameon=True
    )

    sns.despine()
    plt.tight_layout()

    for ext in ("png", "pdf", "svg"):
        plt.savefig(output / f"figure-7a.{ext}", bbox_inches="tight", transparent=True)
    plt.close()


def target_prediction(data, output):
    fig, ax = plt.subplots(figsize=(1.083, 1.847))
    fig.subplots_adjust(left=.44, right=.96, bottom=.25, top=.94)
    ax.axhline(1, color="gray", ls="--", lw=.4)
    ax.plot([0, 1], data.point, "o", color="#307bb0", markersize=3)
    affected = data.iloc[1]
    ax.errorbar([1], [affected.point], yerr=[[affected.point - affected.lower], [affected.upper - affected.point]],
                fmt="none", ecolor="#307bb0", capsize=2, lw=.7)
    ax.set_xticks([0, 1], data.condition, rotation=45, ha="right", fontsize=6)
    ax.set(xlim=(-.5, 1.5), ylim=(.985, 1.12), ylabel="Predicted relative MS intensity")
    ax.tick_params(labelsize=6, pad=1)
    ax.spines[["top", "right"]].set_visible(False)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(output / f"supplementary-figure-10c.{ext}", transparent=True)
    plt.close(fig)


def a549(inputs, output):
    values = pd.read_table(inputs / "a549_abundance_changes.tsv")
    panel_a(values, output)
    tested = values[values.p_value.notna()]
    results = {}
    for kind, tail in (("Up", "greater"), ("Down", "less")):
        flag = tested[kind].eq(True)
        result = mannwhitneyu(tested.loc[flag, "PRED_FC"], tested.loc[~flag, "PRED_FC"], alternative=tail)
        results[kind] = {"counts": flag.value_counts(), "p_value": result.pvalue}
        print(f"{kind}: n={int(flag.sum())}, p={result.pvalue:.9g}")
    plot_regulation_panels_side_by_side(tested, results, "A549 PSME4 KD", output / "supplementary-figure-10b")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--panel", choices=("a549", "hct116"), action="append")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    set_pub_style()
    if not args.panel or "a549" in args.panel:
        a549(args.inputs, args.out)
    if not args.panel or "hct116" in args.panel:
        target_prediction(pd.read_table(args.inputs / "hct116_relative_intensity.tsv"), args.out)
