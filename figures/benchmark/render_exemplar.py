"""Plot the MDA-MB-231 pMHC percentile comparison on the eight-method benchmark set."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import seaborn as sns

from figures.common.style import set_pub_style


def rank_percentile(values):
    ranks = values.rank(method="average", na_option="keep")
    return (ranks - 0.5) / ranks.count()


def format_p(p):
    if 0 < p < 1e-2:
        mantissa, exponent = f"{p:.2e}".split("e")
        return rf"$\mathrm{{p}} = {float(mantissa):.2f} \times 10^{{{int(exponent)}}}$"
    return rf"$\mathrm{{p}} = {p:.2f}$"


def render(epivip_file, linear_file, out):
    key = ["Sample_name", "PEP_SEQ", "HLA_MIN"]
    columns = {"PRED": "epiVIP", "LINEAR": "Linear", "PEP_RAW": "Truth",
               "HLA_MIN_RANK": "netMHCpan", "TPM_ORI": "mRNA"}
    measurements = pd.read_table(epivip_file, usecols=key + ["PRED", "PEP_RAW", "HLA_MIN_RANK", "TPM_ORI"])
    linear = pd.read_table(linear_file, usecols=key + ["PRED"]).rename(columns={"PRED": "LINEAR"})
    sample = measurements.loc[measurements["Sample_name"] == "mdamb231"].merge(
        linear, on=key, how="outer", validate="one_to_one", indicator=True)
    if sample.empty or not sample["_merge"].eq("both").all():
        raise ValueError("epiVIP and Linear must have the same MDA-MB-231 pMHC keys.")
    if not np.isfinite(sample[list(columns)].to_numpy()).all():
        raise ValueError("Every plotted pMHC must have finite values for all four methods.")
    sample["HLA_MIN_RANK"] = 1 / sample["HLA_MIN_RANK"]
    percentiles = pd.DataFrame({label: rank_percentile(sample[name]) for name, label in columns.items()})
    pd.concat([sample[key], percentiles], axis=1).to_csv(out / "figure-3e-percentiles.tsv", sep="\t", index=False)

    set_pub_style()
    figure, axes = plt.subplots(1, 4, figsize=(7.7, 2.3))
    for i, (axis, method) in enumerate(zip(axes, ("epiVIP", "Linear", "netMHCpan", "mRNA"))):
        matched = percentiles[[method, "Truth"]].dropna()
        if matched.empty:
            raise ValueError(f"No matched measurements for {method}.")
        sns.regplot(data=matched, x=method, y="Truth", ax=axis, seed=0,
                    scatter_kws={"s": 5, "alpha": 0.6}, line_kws={"color": "red"})
        rho, p = spearmanr(matched[method], matched["Truth"])
        axis.text(0.95, 0.05, f"Spearman $\\rho$ = {rho:.2f}\n{format_p(p)}",
                  transform=axis.transAxes, ha="right", va="bottom", fontsize=6,
                  bbox={"facecolor": "white", "edgecolor": "gray", "alpha": 0.6})
        axis.set_xlabel(f"{method} (Percentile)")
        axis.set_ylabel("Truth (Percentile)" if i == 0 else "")
        print(f"{method}: n={len(matched)}, Spearman rho={rho:.6f}, p={p:.6g}")
    figure.suptitle("Unseen pMHCs in an unseen MDA-MB-231 cell line", fontsize=7, y=0.9)
    figure.tight_layout()
    for ext in ("svg", "png", "pdf"):
        figure.savefig(out / f"figure-3e.{ext}", bbox_inches="tight", transparent=True, dpi=300)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epivip", required=True, type=Path)
    parser.add_argument("--linear", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(args.epivip, args.linear, args.out)
