"""Compute immunogenicity and vaccine figure tables from cohort annotations and ranks."""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

from figures.common.tables import write_table

from .cohorts import load_reference, prepare_harmonized, prepare_vaccine

FEATURES = [
    "HLA_MIN_RANK", "mut_Rank_Stab", "bestWTMatchOverlap_I", "TPM",
    "DAI_NetStab", "TAP_score", "DAI_NetMHC", "mut_netchop_score_ct", "Dist_epidist", "R",
]


def distance(mutations, matrix, original_index, aggregation):
    if pd.isna(mutations):
        return np.nan
    parts = mutations.split(",")
    if any(len(mutation) <= original_index for mutation in parts):
        return np.nan
    pairs = {(mutation[original_index], mutation[-1]) for mutation in parts}
    if any(before not in matrix.index or after not in matrix.columns for before, after in pairs):
        return np.nan
    scores = [matrix.loc[before, after] for before, after in sorted(pairs)]
    return np.mean(scores) if aggregation == "mean" else sum(scores)


def make_strata(series: pd.Series) -> pd.Categorical:
    values = pd.to_numeric(series, errors="coerce")
    try:
        bins = pd.qcut(values, q=2, duplicates="drop")
        if bins.cat.categories.size >= 2:
            return bins
    except (TypeError, ValueError):
        pass
    median = np.nanmedian(values)
    labels = np.where(values <= median, f"≤ median ({median:.3g})", f"> median ({median:.3g})")
    return pd.Categorical(labels)


def encode_response(response: pd.Series) -> pd.Series:
    encoded = response.map({"negative": 0, "CD8": 1})
    if encoded.isna().any():
        raise ValueError("response_type must be exactly 'negative' or 'CD8'.")
    return encoded.astype(int)


def scan_interactions(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cohort in ["NCI", "TESLA"]:
        cohort_data = data[data["dataset"].eq(cohort)].copy()
        cohort_data["y"] = encode_response(cohort_data["response_type"])
        for feature in FEATURES:
            work = cohort_data[["y", "Visibility_rank", feature]].copy()
            work["strata"] = make_strata(work[feature])
            work = work.dropna(subset=["y", "Visibility_rank", "strata"]).copy()
            work["strata"] = work["strata"].astype("category")
            if work["strata"].cat.categories.size < 2 or work["y"].nunique() < 2:
                continue
            fit = smf.glm(
                "y ~ scale(Visibility_rank) + C(strata) + scale(Visibility_rank):C(strata)",
                data=work,
                family=sm.families.Binomial(),
            ).fit()
            prefix = "scale(Visibility_rank):C(strata)[T."
            terms = [term for term in fit.params.index if term.startswith(prefix)]
            for term in terms:
                ci_low, ci_high = fit.conf_int().loc[term]
                rows.append(
                    {
                        "dataset": cohort,
                        "stratify_by": feature,
                        "stratum": term[len(prefix):-1],
                        "coef": fit.params[term],
                        "se": fit.bse[term],
                        "p_two_sided": fit.pvalues[term],
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                        "n": len(work),
                    }
                )
    results = pd.DataFrame(rows)
    results["fdr_by_dataset"] = np.nan
    for cohort, index in results.groupby("dataset").groups.items():
        results.loc[index, "fdr_by_dataset"] = multipletests(
            results.loc[index, "p_two_sided"], method="fdr_bh"
        )[1]
    return results


def score_study(scorer, inputs):
    targets, rna, references = inputs
    targets = scorer.score(targets, rna, preserve_tpm=True)
    refs = scorer.score(references, rna, preserve_tpm=True)
    targets["Visibility_rank"] = np.nan
    for sample, indexes in targets.groupby("SAMPLE_NAME").groups.items():
        observed_ref = refs.loc[refs.SAMPLE_NAME.eq(sample), "PRED"].sort_values()
        if observed_ref.empty:
            raise ValueError("A required reference distribution was empty.")
        targets.loc[indexes, "Visibility_rank"] = (
            np.searchsorted(observed_ref, targets.loc[indexes, "PRED"], side="right")
            / len(observed_ref)
        )
    return targets


def alban_values(scorer, source, output, reference, matrix):
    alban = score_study(scorer, prepare_vaccine("Alban", source, output, reference))
    alban = alban.dropna(subset=["AAChange", "tetramer"])
    alban = alban.loc[alban.tetramer.isin(["TETRAMER+", "TETRAMER-"])].copy()
    alban["Dist_epidist"] = alban.AAChange.map(lambda mutation: distance(mutation, matrix, 2, "mean")) / matrix.to_numpy().max()
    alban = alban.dropna(subset=["Dist_epidist"])
    return alban.assign(dataset="Alban", RespBin=np.where(alban.tetramer.eq("TETRAMER+"), "Positive", "Negative"))


def prepare(root, output):
    from figures.common.scoring import Scorer

    scorer = Scorer("sample")
    source = root / "immunogenicity"
    reference = load_reference()

    master = score_study(scorer, prepare_harmonized(source, reference, output))
    master = master.loc[master.HLA_MIN_RANK.lt(2) & master.dataset.isin(["NCI", "TESLA"])
                        & master.response_type.isin(["CD8", "negative"])].copy()
    matrix = pd.read_table(Path(__file__).with_name("epitope_distance.tsv"), index_col=0)
    values = matrix.to_numpy()
    maximum = values.max()
    cutoff = np.median(values[np.triu_indices_from(values, k=1)]) / maximum
    master["Dist_epidist"] = master.Ref_Pos_Alt.map(
        lambda change: distance(change, matrix, 0, "sum")) / maximum
    scan = master.copy()
    scan["Dist_epidist"] *= maximum
    master["RespBin"] = np.where(master.response_type.eq("CD8"), "Positive", "Negative")
    alban = alban_values(scorer, source / "Alban", output, reference, matrix)

    braun = score_study(scorer, prepare_vaccine("Braun", source / "Braun", output, reference)).drop_duplicates()
    reactivity = braun.loc[braun.Variant_Type.eq("SNV") & braun.AAChange.notna()].copy()
    reactivity["Dist_epidist"] = reactivity.AAChange.map(
        lambda mutation: distance(mutation, matrix, 2, "mean")) / maximum
    braun_subset = reactivity.loc[reactivity.PeptideStim.notna()].copy()
    braun_subset = braun_subset.assign(dataset="Braun", RespBin=np.where(braun_subset.PeptideStim.astype(bool), "Positive", "Negative"))
    values = pd.concat([master, alban, braun_subset], ignore_index=True)[["dataset", "Visibility_rank", "Dist_epidist", "RespBin"]]
    values["stratum"] = np.select(
        [values.Dist_epidist.le(cutoff), values.Dist_epidist.gt(cutoff)], ["LD", "HD"], default="")
    write_table(output, values, "immunogenicity_values.tsv.gz")
    write_table(output, scan_interactions(scan), "immunogenicity_interactions.tsv")

    reactivity = reactivity.loc[reactivity.TumorStim_Diff.notna()].copy()
    reactivity["stratum"] = np.select([reactivity.Dist_epidist.le(cutoff), reactivity.Dist_epidist.gt(cutoff)],
                                    ["LD", "HD"], default="")
    write_table(output, reactivity[["Visibility_rank", "HLA_MIN_RANK", "TPM", "TumorStim_Diff", "stratum"]], "braun_tumor_reactivity.tsv")
    braun = braun.loc[braun.PeptideStim.notna()].copy()
    braun["positive"] = braun.PeptideStim.astype(bool)
    counts = braun.groupby("SAMPLE_NAME").size()
    rows = []
    for k in range(1, 9):
        slots = counts.clip(upper=k).sum()
        values = {"k": k, "baseline": braun.positive.mean()}
        for name, column, higher in (("epiVIP", "Visibility_rank", True), ("NetMHCpan", "HLA_MIN_RANK", False),
                                      ("mRNA", "TPM", True)):
            selected = braun.dropna(subset=[column]).sort_values(column, ascending=not higher, kind="stable")
            values[name] = selected.groupby("SAMPLE_NAME", sort=False).head(k).positive.sum() / slots
        rows.append(values)
    write_table(output, pd.DataFrame(rows), "braun_topk.tsv")
