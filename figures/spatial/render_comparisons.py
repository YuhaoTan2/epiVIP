"""Regenerate the compartment comparison panels from supplied spatial plotting values."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import abundance
from . import binding
from . import fraction
from figures.common.style import set_pub_style


def render(inputs, output):
    set_pub_style()
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8})
    fraction.render(pd.read_table(inputs / "spatial_cd8_fractions.tsv"), output)

    scores = pd.read_table(inputs / "spatial_abundance_scores.tsv.gz")
    tests = pd.read_table(inputs / "spatial_abundance_tests.tsv")
    tests = tests.assign(module=tests.outcome, stratum=tests.scheme.str[-2:].str.upper(), p_adj_bh=tests.q_six_modules)
    for modules, stem, height in ((abundance.MAIN_MODULES, "paper_Fig5d", 2.50),
                                  (abundance.SUPPLEMENT_MODULES, "paper_SuppFig7a", 3.50)):
        is_supplement = stem == "paper_SuppFig7a"
        abundance.grouped_density_figure(
            tests, scores, modules, output / stem, height=height, width=3.60 if is_supplement else 4.10,
            exact_canvas=True, ridge_height=.42, y_max=.65, left=.25 if is_supplement else .18,
            center_xlabel_only=is_supplement)


    scores = pd.read_table(inputs / "spatial_binding_scores.tsv.gz")
    pairs = pd.read_table(inputs / "spatial_binding_tests.tsv")
    pairs = pairs.assign(module="published_module_Oliveira_2021_" + pairs.module, p_adj_bh=pairs.p_BH)
    for modules, stem, size in ((binding.MAIN_MODULES, "paper_Fig5f", (4.6, 1.82)),
                               (binding.SUPPLEMENT_MODULES, "paper_SuppFig7b", (3.6, 3.5))):
        fig, axes = plt.subplots(len(modules) // 2, 2, figsize=size)
        for i, (axis, module) in enumerate(zip(np.ravel(axes), modules)):
            groups = {group: scores.loc[scores.group.eq(group), module].to_numpy() for group in binding.GROUPS}
            binding.plot_module(axis, groups, pairs, module, show_y=i % 2 == 0)
            if stem == "paper_SuppFig7b":
                axis.xaxis.set_major_locator(plt.MaxNLocator(3))
        if stem == "paper_SuppFig7b":
            fig.tight_layout(w_pad=.35, h_pad=.6, pad=.35)
        else:
            fig.tight_layout(w_pad=.5, h_pad=.55, pad=.35)
        for ext in ("png", "pdf", "svg"):
            fig.savefig(output / f"{stem}.{ext}", dpi=300, transparent=True)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(args.inputs, args.out)
