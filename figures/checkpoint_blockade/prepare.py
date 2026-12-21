"""Rebuild response densities and survival curves from per-epitope and clinical tables."""

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter
from lifelines.statistics import logrank_test
from scipy.stats import gaussian_kde

from figures.common.tables import read, write_table
from .study_data import COHORTS
SELF_DISCRIMINATION_CUTOFF = 0.49440346873734387
MARKERS = {
    "TMB": "Mutation_Load_Log",
    "T10CA": "Visibility_ref_Top10Mean_clonal",
    "HD-T10CA": "Visibility_ref_Top10Mean_High_quality_clonal_q50",
    "LD-T10CA": "Visibility_ref_Top10Mean_Low_quality_clonal_q50",
}


def _prep_topN_by_stratum_then_topN(
    df: pd.DataFrame,
    tri: np.ndarray,
    group: str,
    rank_type: str,
    dist_type: str,
    sample_col: str,
    resp_col: str,
    n_top: int,
    resp_order: list[str],
    response_map: dict[str, str] | None,
):
    dist_thr = float(np.median(tri))

    d = df.copy() if group == "All" else df.loc[df["clonal"] == group].copy()

    d["dist_strata"] = np.where(
        d[dist_type] > dist_thr,
        "HD",
        "LD",
    )

    if response_map is not None:
        d[resp_col] = d[resp_col].map(response_map)

    d = d.loc[d[resp_col].isin(resp_order)].copy()

    d = d.sort_values(rank_type, ascending=False)
    d = (
        d.groupby([sample_col, "dist_strata"], sort=False, group_keys=False)
        .head(n_top)
        .copy()
    )

    d["dist_strata"] = pd.Categorical(
        d["dist_strata"],
        categories=["LD", "HD"],
        ordered=True,
    )
    d[resp_col] = pd.Categorical(d[resp_col], categories=resp_order, ordered=True)
    return d, dist_thr


def _prep_topN_no_stratum(
    df: pd.DataFrame,
    group: str,
    rank_type: str,
    sample_col: str,
    resp_col: str,
    n_top: int,
    resp_order: list[str],
    response_map: dict[str, str] | None,
):
    d = df.copy() if group == "All" else df.loc[df["clonal"] == group].copy()

    if response_map is not None:
        d[resp_col] = d[resp_col].map(response_map)

    d = d.loc[d[resp_col].isin(resp_order)].copy()

    d = d.sort_values(rank_type, ascending=False)
    d = d.groupby([sample_col], sort=False, group_keys=False).head(n_top).copy()

    d[resp_col] = pd.Categorical(d[resp_col], categories=resp_order, ordered=True)
    return d


def _compute_kde_df(
    df_sub: pd.DataFrame,
    x_grid: np.ndarray,
    rank_type: str,
    sample_col: str,
    resp_col: str,
    bw_method: str | float,
    kde_eps: float,
):
    rows = []
    for (s, r), g in df_sub.groupby([sample_col, resp_col], dropna=False):
        x = g[rank_type].dropna().to_numpy(dtype=float)
        x = x[np.isfinite(x)]
        if x.size < 2:
            continue

        try:
            kde = gaussian_kde(x, bw_method=bw_method)
            dens = kde.evaluate(x_grid) + kde_eps
        except Exception:
            continue

        rows.append(pd.DataFrame({"x": x_grid, "density": dens, sample_col: s, resp_col: r}))

    if not rows:
        return pd.DataFrame(columns=["x", "density", sample_col, resp_col])
    return pd.concat(rows, ignore_index=True)


def _mean_kde_by_response(kde_df: pd.DataFrame, resp_col: str):
    if kde_df.empty:
        return pd.DataFrame(columns=[resp_col, "x", "density"])
    return (
        kde_df.groupby([resp_col, "x"], as_index=False)["density"]
        .mean()
        .sort_values([resp_col, "x"])
    )


def kde_tables(cohorts, output):
    tri = np.array([SELF_DISCRIMINATION_CUTOFF])
    response = {"Response": "Responders (R)", "No response": "Non-responders (NR)"}
    grid = np.linspace(0, 1, 400)
    rows = []
    for cohort, (frame, clinical) in cohorts.items():
        frame = frame.merge(clinical[["Sample", "Response_binarized"]], on="Sample", validate="many_to_one")
        for group in ("Clonal", "Subclonal"):
            common = dict(df=frame, group=group, rank_type="Visibility_ref", sample_col="Sample",
                          resp_col="Response_binarized", resp_order=list(response.values()),
                          response_map=response, n_top=10)
            by_stratum, _ = _prep_topN_by_stratum_then_topN(**common, tri=tri, dist_type="Dist_epidist")
            overall = _prep_topN_no_stratum(**common)
            for stratum, data in (("All", overall), ("LD", by_stratum.loc[by_stratum.dist_strata.eq("LD")]),
                                   ("HD", by_stratum.loc[by_stratum.dist_strata.eq("HD")])):
                kde = _compute_kde_df(data, grid, "Visibility_ref", "Sample", "Response_binarized", "scott", 1e-12)
                mean = _mean_kde_by_response(kde, "Response_binarized")
                assert len(mean) == 800, (cohort, group, stratum)
                rows.append(mean.assign(cohort=cohort, clonality=group, stratum=stratum))
    write_table(output, pd.concat(rows, ignore_index=True), "icb_response_curves.tsv.gz")


def optimal_split(data, marker):
    events = data.Status
    outcomes = data.Months
    maximum, best = -np.inf, None
    for value in np.sort(data[marker].unique()):
        high = data[marker].gt(value)
        if min(high.sum(), (~high).sum()) < len(data) * 0.30 or min(events[high].sum(), events[~high].sum()) < 1:
            continue
        test = logrank_test(outcomes[high], outcomes[~high], event_observed_A=events[high], event_observed_B=events[~high])
        if test.test_statistic > maximum:
            maximum = test.test_statistic
            best = (high, float(test.p_value))
    if best is None:
        raise ValueError("No eligible original threshold.")
    return best


def abundance_markers(frame, clinical):
    from .analyses import BURDENS

    clonal = frame.loc[frame.clonal.eq("Clonal")].sort_values("Visibility_ref", ascending=False)
    groups = {
        "T10CA": clonal,
        "HD-T10CA": clonal.loc[clonal.Dist_epidist.gt(SELF_DISCRIMINATION_CUTOFF)],
        "LD-T10CA": clonal.loc[clonal.Dist_epidist.le(SELF_DISCRIMINATION_CUTOFF)],
    }
    data = clinical.set_index("Sample", verify_integrity=True).copy()
    for marker, peptides in groups.items():
        top_ten = peptides.groupby("Sample", sort=False).head(10)
        means = top_ten.groupby("Sample").Visibility_ref.mean()
        data[MARKERS[marker]] = means.reindex(data.index, fill_value=0)
        counts = peptides.groupby("Sample", sort=False).size().reindex(data.index, fill_value=0)
        data[BURDENS[marker]] = np.log10(counts + 1)
    return data


def survival_tables(cohorts, output):
    summary = []
    rows = []
    for cohort, (frame, clinical) in cohorts.items():
        data = abundance_markers(frame, clinical)
        for name, marker in MARKERS.items():
            columns = list(dict.fromkeys(["Months", "Status", marker, MARKERS["TMB"]]))
            _, p = optimal_split(data[columns].dropna(), marker)
            summary.append(dict(cohort=cohort, marker=name, p=p))
        ld = MARKERS["LD-T10CA"]
        data = data[["Months", "Status", ld]].dropna()
        # The KM call uses the original LD marker without covariate missingness.
        selected, p = optimal_split(data, ld)
        for group, matched in (("High", data[selected]), ("Low", data[~selected])):
            fit = KaplanMeierFitter().fit(matched.Months, matched.Status)
            survival = fit.survival_function_.reset_index()
            survival.columns = ["months", "survival"]
            rows.append(survival.assign(cohort=cohort, group=group, n=len(matched), p=p))
    write_table(output, pd.DataFrame(summary), "icb_logrank.tsv")
    write_table(output, pd.concat(rows, ignore_index=True), "icb_kaplan_meier.tsv")


def load_cohorts(root):
    from figures.common.scoring import Scorer
    from .study_data import clinical_data
    from .target_data import score_original_inputs

    scorer = Scorer("sample")
    cohorts = {}
    for cohort in COHORTS:
        directory = root / "icb" / cohort
        old_input = directory / "peptides.tsv"
        clinical_path = directory / "clinical.tsv"
        if old_input.is_file() and clinical_path.is_file():
            frame = scorer.score_study(directory)
            clinical = read(clinical_path, ["Sample", "Response_binarized", "Status", "Months", "Mutation_Load_Log"])
        else:
            clinical = clinical_data(directory, cohort)
            frame = score_original_inputs(directory, cohort, scorer, clinical.Sample)
        frame = frame[["Sample", "clonal", "Dist_epidist", "Visibility_ref"]].dropna(subset="Dist_epidist")
        clinical = clinical.loc[clinical.Sample.isin(frame.Sample)]
        cohorts[cohort] = (frame, clinical)
    return cohorts


def prepare(root, output):
    cohorts = load_cohorts(root)
    survival_tables(cohorts, output)
    kde_tables(cohorts, output)


def prepare_analyses(root, output, *, enrichment=False, covariates=False, cohorts=None):
    from .analyses import covariate_inputs, enrichment_inputs
    from .study_data import expression_data

    cohorts = load_cohorts(root) if cohorts is None else cohorts
    rows = []
    for cohort, (frame, clinical) in cohorts.items():
        directory = root / "icb" / cohort
        markers = abundance_markers(frame, clinical)
        expression = np.log2(expression_data(directory, cohort, markers.index.tolist()) + 1)
        if enrichment:
            enrichment_inputs(cohort, markers, expression, output / "enrichment_inputs")
        if covariates:
            rows.extend(covariate_inputs(directory, cohort, markers, expression))
    if covariates:
        write_table(output, pd.DataFrame(rows), "icb_covariate_forest.tsv")


def prepare_workflow(root, output, groups, rscript, env=None):
    """Run model inference once for the requested Figure 6 and ICB supplement panels."""
    import subprocess
    from pathlib import Path

    output.mkdir(parents=True, exist_ok=True)
    cohorts = load_cohorts(root)
    if "checkpoint-blockade" in groups:
        survival_tables(cohorts, output)
        kde_tables(cohorts, output)
    enrichment = "checkpoint-enrichment" in groups
    covariates = "checkpoint-covariates" in groups
    if enrichment or covariates:
        prepare_analyses(root, output, enrichment=enrichment, covariates=covariates, cohorts=cohorts)
    if enrichment:
        here = Path(__file__).resolve().parent
        subprocess.run(
            [rscript, "--vanilla", here / "prepare_enrichment.R",
             output / "enrichment_inputs", here / "modules.tsv", output],
            check=True, env=env,
        )
