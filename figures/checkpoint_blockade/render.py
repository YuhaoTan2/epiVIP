"""Render ICB response densities, log-rank comparisons and Kaplan–Meier curves."""

import argparse
from pathlib import Path
from scipy.integrate import trapezoid

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from figures.common.style import set_pub_style

COHORTS = ("Liu", "SU2C", "Riaz")
RESPONSE_COLORS = {"Responders (R)": "#D3AD8A", "Non-responders (NR)": "#629A9D"}


def save(fig, output, name):
    for suffix in ("svg", "pdf", "png"):
        fig.savefig(output / f"{name}.{suffix}", bbox_inches="tight", transparent=True)
    plt.close(fig)


def response_densities(tables, output):
    for group, strata, name in (("Clonal", ("LD", "HD"), "figure-6a"),
                                ("Clonal", ("All",), "supplementary-figure-8a"),
                                ("Subclonal", ("All",), "supplementary-figure-8b"),
                                ("Subclonal", ("LD", "HD"), "supplementary-figure-8c")):
        fig, axes = plt.subplots(len(strata), 3, figsize=(7.4, 1.9 * len(strata) - .2),
                                 squeeze=False)
        for row, stratum in enumerate(strata):
            for col, cohort in enumerate(COHORTS):
                ax = axes[row, col]
                data = tables.loc[tables.cohort.eq(cohort) & tables.clonality.eq(group) & tables.stratum.eq(stratum)]
                tail_masses = []
                for response, color in RESPONSE_COLORS.items():
                    series = data.loc[data.Response_binarized.eq(response)].sort_values("x")
                    if series.empty:
                        raise ValueError(f"No density input for {cohort}/{group}/{stratum}/{response}")
                    ax.plot(series.x, series.density, color=color, label=response, linewidth=1.5)
                    tail = series.loc[series.x.ge(.85)]
                    tail_masses.append(trapezoid(tail.density, tail.x) / trapezoid(series.density, series.x))
                ax.axvline(.85, linewidth=.6, linestyle="--", color=".35")
                label = f"$P_R-P_{{NR}}$ = {tail_masses[0] - tail_masses[1]:.2f}"
                if stratum != "All":
                    label = f"{stratum}\n" + label
                ax.text(.02, .95, label, transform=ax.transAxes, ha="left", va="top", fontsize=6)
                ax.set_title(cohort if row == 0 else "")
                ax.set_ylabel("Density" if col == 0 else "")
                ax.set_xlabel("Abundance" if row == len(strata) - 1 else "")
                sns.despine(ax=ax)
        fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(.5, -.05))
        fig.tight_layout()
        save(fig, output, name)


def survival(tests, curves, output):
    tests["negative_log10_p"] = -np.log10(tests.p)
    fig, ax = plt.subplots(figsize=(3, 2))
    sns.barplot(data=tests, x="cohort", y="negative_log10_p", hue="marker", order=COHORTS,
                hue_order=("TMB", "T10CA", "HD-T10CA", "LD-T10CA"),
                palette=["#F1957E", "#9ED9E7", "#00A59D", "#727CA3"], ax=ax)
    ax.set(xlabel="", ylabel=r"$-log_{10}(p_{mathrm{logrank}})$")
    ax.legend(title="", frameon=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    save(fig, output, "figure-6b")

    fig, axes = plt.subplots(1, 3, figsize=(4.8, 1.92))
    colors = {"Low": "#CC6825", "High": "#108686"}
    for ax, cohort in zip(axes, COHORTS):
        series = curves.loc[curves.cohort.eq(cohort)]
        for i, (group, color) in enumerate(colors.items()):
            data = series.loc[series.group.eq(group)].sort_values("months")
            ax.step(data.months, data.survival, where="post", color=color, linewidth=1.3, label=f"{group} LD-T10CA")
            ax.text(.97, .27+i*.11, f"{group} (n={data.n.iloc[0]})", color=color,
                    transform=ax.transAxes, ha="right", va="top", fontsize=6)
        ax.set(title=cohort, xlabel="Months", ylabel="Survival probability" if ax is axes[0] else "")
        ax.text(.97, .97, f"$p$ = {series.p.iloc[0]:.3g}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.5, -.07), ncol=2)
    fig.tight_layout()
    save(fig, output, "figure-6c")


def render(inputs, output):
    set_pub_style()
    response_densities(pd.read_table(inputs / "icb_response_curves.tsv.gz"), output)
    survival(pd.read_table(inputs / "icb_logrank.tsv"), pd.read_table(inputs / "icb_kaplan_meier.tsv"), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(args.inputs, args.out)
