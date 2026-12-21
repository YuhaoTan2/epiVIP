"""Regenerate position-specific amino-acid effects using the manuscript regression."""

import argparse
from pathlib import Path
import re

import logomaker
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from patsy import dmatrices
import statsmodels.api as sm

from figures.common.style import set_pub_style

common_aa = list("ACDEFGHIKLMNPQRSTVWY")

aa_color_dict = {
    # Polar
    "G": "#69BD52", "S": "#69BD52", "T": "#69BD52", "Y": "#69BD52", "C": "#69BD52",

    # Neutral
    "Q": "#8B2F95", "N": "#8B2F95",

    # Basic
    "K": "#4176B8", "R": "#4176B8", "H": "#4176B8",

    # Acidic
    "D": "#EA4646", "E": "#EA4646",

    # Hydrophobic
    "A": "#ADADAD", "V": "#ADADAD", "L": "#ADADAD", "I": "#ADADAD",
    "P": "#ADADAD", "W": "#ADADAD", "F": "#ADADAD", "M": "#ADADAD",
}

def z_normalize(x):
    x = np.asarray(x, dtype=float)
    mu = x.mean()
    sigma = x.std()
    if sigma == 0 or np.isnan(sigma):
        return np.zeros_like(x)
    return (x - mu) / sigma

def compute_effect_sizes_categorical_sum(
    pep_v2_allele,
    min_freq_threshold=5.0,
    colname="PEP_SEQ",
    response_col="PEP_resid_TPM",
    z_normalize_response=True
):
    """
    Computes deviation-coded AA effects per position.

    Response pipeline:
      1) Take `response_col` (default: PEP_resid_TPM)
      2) Optionally z-normalize
      3) Internally compute global mean
      4) Center: y_centered = y - mean(y)

    Then fits, per position:
        y_centered ~ 1 + C(AA, Sum)

    Returns:
        effect_sizes, variances, frequencies
    """

    # ---- Extract sequence matrix ----
    seqs = np.array([list(s) for s in pep_v2_allele[colname].values])
    seq_len = seqs.shape[1]

    # ---- Response column ----
    y_raw = pep_v2_allele[response_col].astype(float).values

    if z_normalize_response:
        y = z_normalize(y_raw)
    else:
        y = y_raw

    # ---- Global mean computed internally ----
    global_mean_all = np.nanmean(y)
    y_centered = y - global_mean_all

    effect_sizes = np.full((seq_len, len(common_aa)), np.nan)
    variances    = np.full((seq_len, len(common_aa)), np.nan)
    frequencies  = np.zeros((seq_len, len(common_aa)), dtype=int)

    for pos in range(seq_len):
        aa_col = seqs[:, pos]

        df_pos = pd.DataFrame({
            "AA": aa_col,
            "y_centered": y_centered
        }).dropna()

        if df_pos.empty:
            continue

        # Avoid degenerate regressions
        if df_pos["y_centered"].nunique() <= 1:
            continue

        counts = np.array([(df_pos["AA"] == aa).sum() for aa in common_aa])
        frequencies[pos, :] = counts
        n_total = int(df_pos.shape[0])

        cat_levels = [aa for aa in common_aa if (df_pos["AA"] == aa).any()]
        K = len(cat_levels)

        if K < 2 or n_total <= K:
            continue

        # Build design matrix using Sum coding
        try:
            y_mat, X_mat = dmatrices(
                "y_centered ~ 1 + C(AA, Sum, levels=cat_levels)",
                data=df_pos,
                return_type="dataframe"
            )
        except Exception:
            continue

        # Fit model
        try:
            res = sm.OLS(y_mat, X_mat).fit(cov_type="HC3")
        except Exception:
            continue

        param_names = list(res.params.index)
        cov = res.cov_params().values

        if not np.all(np.isfinite(cov)):
            continue

        pat = re.compile(r"^C\(AA,\s*Sum.*\)\[S\.(.+)\]$")

        dev_params = []
        dev_to_level = {}

        for p in param_names:
            m = pat.match(p)
            if m:
                lvl = m.group(1)
                dev_params.append(p)
                dev_to_level[lvl] = p

        for aa_idx, aa in enumerate(common_aa):
            freq = counts[aa_idx]
            perc = (freq / n_total) * 100.0

            if perc < min_freq_threshold:
                continue

            L = np.zeros(len(param_names))

            # Intercept
            if "Intercept" in param_names:
                j0 = param_names.index("Intercept")
                L[j0] = 1.0

            if aa in dev_to_level:
                j = param_names.index(dev_to_level[aa])
                L[j] += 1.0
            else:
                # omitted category → -sum of deviations
                for p in dev_params:
                    j = param_names.index(p)
                    L[j] -= 1.0

            beta = res.params.values

            try:
                eff = float(np.dot(L, beta))
                var = float(L @ cov @ L)
            except Exception:
                continue

            if np.isfinite(var) and var > 0:
                effect_sizes[pos, aa_idx] = eff
                variances[pos, aa_idx] = var

    return effect_sizes, variances, frequencies

def render(inputs, output):
    set_pub_style()
    data = pd.read_table(inputs / "c1r_nine_mer_motif_inputs.tsv")
    for (allele, measure), subset in data.groupby(["allele", "measure"], sort=False):
        effects, _, _ = compute_effect_sizes_categorical_sum(subset, colname="peptide", response_col="value")
        matrix = pd.DataFrame(effects, index=range(1, 10), columns=common_aa).fillna(0)
        panel = output / (allele.replace(":", "") + "_" + measure)
        matrix.to_csv(panel.with_suffix(".tsv"), sep="\t", index_label="position")
        fig, ax = plt.subplots(figsize=(1.65, 2))
        logo = logomaker.Logo(matrix, ax=ax, flip_below=False)
        logo.style_glyphs(color_scheme=aa_color_dict)
        logo.style_spines(visible=False)
        logo.style_spines(spines=["left", "bottom"], visible=True)
        ax.set_xticks(range(1, 10))
        labels = {"abundance": "abundance", "stability": "transformed Tm", "binding": "predicted binding"}
        ax.set_ylabel("Effect on " + labels[measure], labelpad=1)
        ax.set_xlabel("Position")
        ax.set_title(f"{allele} peptides\n({len(subset)} 9-mers)")
        for ext in ("svg", "png", "pdf"):
            fig.savefig(panel.with_suffix("." + ext), bbox_inches="tight", transparent=True)
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(args.inputs, args.out)
