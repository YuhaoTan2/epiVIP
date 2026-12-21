"""Rebuild pooled spatial comparisons from regional counts and scored CD8 nuclei."""

from itertools import combinations

import warnings

import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, hstack
from scipy.stats import fisher_exact, mannwhitneyu, norm, t
from statsmodels.api import GLM, families
from statsmodels.tools.sm_exceptions import PerfectSeparationWarning
from statsmodels.regression.quantile_regression import hall_sheather
from statsmodels.stats.multitest import multipletests

from figures.common.tables import read, write_table

MODULES = ("CD8_Mem", "Em", "Activated", "Progen_Ex", "Prolif", "Terminal_Ex")
SCORES = tuple("published_module_Oliveira_2021_" + module for module in MODULES)
GROUPS = ("HA_Strong", "HA_Weak", "LA_Strong", "LA_Weak")
REGIONS = ("HA", "LA")
BINOMIAL = "allcells_CD8_like"


def adjust(records, keys, column):
    records[column] = records.groupby(keys).p.transform(
        lambda p: multipletests(p.fillna(1), method="fdr_bh")[1]
    ).where(records.p.notna())
    return records


def comparisons(source, output):
    counts = read(source / "regional_cell_counts.tsv.gz")
    score_data = read(source / "regional_cd8_scores.tsv.gz")
    binding = read(source / "ld_intersection_cd8_scores.tsv.gz")

    fractions = []
    for (scheme, cell_type), group in counts.groupby(["scheme", "cell_type"]):
        totals = group.groupby("region")[["count", "total"]].sum().loc[list(REGIONS)]
        test = fisher_exact(np.column_stack([totals["count"], totals.total - totals["count"]]))
        fractions.append(dict(scheme=scheme, cell_type=cell_type, fraction_a=totals.iloc[0]["count"] / totals.total.iloc[0],
                              fraction_b=totals.iloc[1]["count"] / totals.total.iloc[1],
                              odds_ratio_a_vs_b=test.statistic, p=test.pvalue))
    fractions = adjust(pd.DataFrame(fractions), "scheme", "p_adj_bh")
    write_table(output, fractions.loc[fractions.cell_type.eq(BINOMIAL)], "spatial_cd8_fractions.tsv")

    tests = []
    for scheme, scores in score_data.groupby("scheme"):
        ha = scores.region.eq("HA")
        for module in SCORES:
            p = mannwhitneyu(scores.loc[ha, module], scores.loc[~ha, module], alternative="two-sided").pvalue
            tests.append(dict(scheme=scheme, outcome=module, p=p))
    write_table(output, score_data[["scheme", "region", *SCORES]], "spatial_abundance_scores.tsv.gz")
    cell_tests = fractions.loc[fractions.cell_type.eq(BINOMIAL), ["scheme", "p"]].assign(outcome="CD8_fraction")
    write_table(output, pd.concat([cell_tests, adjust(pd.DataFrame(tests), "scheme", "q_six_modules")],
                                 ignore_index=True), "spatial_abundance_tests.tsv")

    pairs = []
    for left, right in combinations(GROUPS, 2):
        for module, column in zip(MODULES, SCORES):
            p = mannwhitneyu(binding.loc[binding.group.eq(left), column], binding.loc[binding.group.eq(right), column],
                             alternative="two-sided").pvalue
            pairs.append(dict(module=module, comparison=f"{left}_vs_{right}", p=p))
    write_table(output, binding[["group", *SCORES]], "spatial_binding_scores.tsv.gz")
    write_table(output, adjust(pd.DataFrame(pairs), "comparison", "p_BH"), "spatial_binding_tests.tsv")


def interval(beta, se, df=np.inf):
    distribution = norm if np.isinf(df) else t(df)
    half_width = distribution.ppf(.975) * se
    return dict(effect=beta, CI_low=beta - half_width, CI_high=beta + half_width,
                p=2 * distribution.sf(abs(beta / se)))


def median_effect(scores, design):
    n, k = design.shape
    slack = eye(n, format="csr")
    loss = linprog(np.r_[np.zeros(k), np.full(2 * n, .5)],
                   A_eq=hstack([csr_matrix(design), slack, -slack], format="csr"),
                   b_eq=scores, bounds=[(None, None)] * k + [(0, None)] * (2 * n),
                   method="highs", options={"primal_feasibility_tolerance": 1e-9,
                                            "dual_feasibility_tolerance": 1e-9})
    if not loss.success:
        raise ValueError(f"Median fit failed: {loss.message}")
    beta = loss.x[:k]
    residual = scores - design @ beta
    if np.mean(abs(residual) < 1e-9) > .1:
        return dict(effect=beta[1], CI_low=np.nan, CI_high=np.nan, p=np.nan)
    hh = hall_sheather(n, .5)
    band = min(np.std(scores), np.subtract(*np.percentile(residual, [75, 25])) / 1.34)
    band *= norm.ppf(.5 + hh) - norm.ppf(.5 - hh)
    density = np.maximum(1 - (residual / band)**2, 0).sum() * .75 / (n * band)
    covariance = .25 * np.linalg.inv(design.T @ design) / density**2
    return interval(beta[1], np.sqrt(covariance[1, 1]), n - k)


def design(frame, exposed):
    return np.column_stack([np.ones(len(frame)), exposed, frame.IFN])


def ifn(source, output):
    counts = read(source / "regional_cell_counts.tsv.gz")
    score_data = read(source / "regional_cd8_scores.tsv.gz")
    binding = read(source / "ld_intersection_cd8_scores.tsv.gz")

    abundance = []
    for (scheme, cell_type), group in counts.groupby(["scheme", "cell_type"]):
        x = design(group, group.region.eq("HA"))
        response = np.column_stack([group["count"], group.total - group["count"]])
        effect = dict(effect=np.nan, CI_low=np.nan, CI_high=np.nan, p=1.)
        # The study retained unestimable contrasts in its planned FDR family.
        if response.sum(axis=0).min() > 0:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", category=RuntimeWarning)
                warnings.simplefilter("ignore", category=PerfectSeparationWarning)
                fit = GLM(response, x, family=families.Binomial()).fit(tol=1e-12, maxiter=100)
            if not fit.converged:
                raise ValueError(f"The {scheme} {cell_type} binomial fit did not converge.")
            information = -fit.model.hessian(fit.params, observed=False)
            if np.linalg.cond(information) <= 1e10:
                effect = interval(fit.params[1], np.sqrt(np.linalg.inv(information)[1, 1]))
        abundance.append(dict(scheme=scheme, outcome=cell_type, **effect))
    cd8 = adjust(pd.DataFrame(abundance), "scheme", "p_BH").loc[lambda d: d.outcome.eq(BINOMIAL)]
    cd8 = cd8.assign(outcome="CD8_fraction")

    modules = []
    for scheme, scores in score_data.groupby("scheme"):
        x = design(scores, scores.region.eq("HA"))
        for module in SCORES:
            modules.append(dict(scheme=scheme, outcome=module, **median_effect(scores[module].to_numpy(), x)))
    write_table(output, pd.concat([cd8, adjust(pd.DataFrame(modules), "scheme", "p_BH")],
                ignore_index=True), "spatial_ifn_abundance_effects.tsv")

    pairs = []
    for left, right in combinations(GROUPS, 2):
        pairscores = binding.loc[binding.group.isin((left, right))]
        x = design(pairscores, pairscores.group.eq(left))
        for module, column in zip(MODULES, SCORES):
            pairs.append(dict(module=module, comparison=f"{left}_vs_{right}",
                              **median_effect(pairscores[column].to_numpy(), x)))
    write_table(output, adjust(pd.DataFrame(pairs), "comparison", "p_BH"), "spatial_ifn_binding_effects.tsv")
