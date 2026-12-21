"""Rebuild A549 and HCT116 panels from proteomics, RNA and the model checkpoints."""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import scipy.stats as st
from scipy.spatial.distance import cdist
from sklearn.cross_decomposition import PLSRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from statsmodels.stats.multitest import multipletests

from figures.common.tables import read, write_table
from figures.perturbation.hct116_inputs import PERTURB_SEQ, peptide_embedding, pseudobulk_cpm

EDGE_MODEL = Path(__file__).resolve().parents[2] / "model/edge_intensity_calibration.npz"


def differential_test(peptides, cols1, cols2, mean_centered=False, norm=None, true_fc_colname="TRUE_FC"):
    """
    Differential testing between cols1 vs cols2.

    mean_centered:
      If True, globally mean-center arr2 by dividing by global mean fold-change.

    norm:
      None (default): keep original behavior; mean_diff is log2FC-like and is used for Up/Down.
      "rankpct": compute additional percentile-difference based TRUE_FC using _within_rankpct,
                 stored in `true_fc_colname`. DOES NOT affect mean_diff nor Up/Down.

    Returns peptides_filtered with:
      t_stat, p_value, mean_diff, pval_adj, Up, Down
      and optionally TRUE_FC (rankpct diff) if norm=="rankpct".
    """
    peptides_filtered = peptides.copy()

    peptides_filtered[cols1] = peptides_filtered[cols1].replace(0, np.nan)
    peptides_filtered[cols2] = peptides_filtered[cols2].replace(0, np.nan)

    arr1 = peptides_filtered[cols1].values.astype(float)
    arr2 = peptides_filtered[cols2].values.astype(float)

    if mean_centered:
        mean1 = np.nanmean(arr1, axis=1)
        mean2 = np.nanmean(arr2, axis=1)
        ratio = (mean2 + 1.0) / (mean1 + 1.0)
        global_mean_fc = np.nanmean(ratio)
        if not np.isnan(global_mean_fc) and (global_mean_fc != 0):
            arr2 /= global_mean_fc
        else:
            global_mean_fc = np.nan

    n_rows = arr1.shape[0]
    t_stats = np.empty(n_rows)
    p_values = np.empty(n_rows)
    mean_diffs = np.empty(n_rows)

    for i in range(n_rows):
        clean_vals1 = arr1[i, ~np.isnan(arr1[i, :])]
        clean_vals2 = arr2[i, ~np.isnan(arr2[i, :])]

        if len(clean_vals1) >= 2 and len(clean_vals2) >= 2:
            t_stat, p_val = st.ttest_ind(
                np.log2(clean_vals1 + 1),
                np.log2(clean_vals2 + 1),
                equal_var=True
            )
        else:
            t_stat, p_val = np.nan, np.nan

        if len(clean_vals1) > 0 and len(clean_vals2) > 0:
            diff = np.log2((np.nanmean(clean_vals2) + 1.0) / (np.nanmean(clean_vals1) + 1.0))
        else:
            diff = np.nan

        t_stats[i] = t_stat
        p_values[i] = p_val
        mean_diffs[i] = diff

    peptides_filtered["t_stat"] = t_stats
    peptides_filtered["p_value"] = p_values
    peptides_filtered["mean_diff"] = mean_diffs

    mask_non_nan = ~np.isnan(p_values)
    if mask_non_nan.any():
        adj_pvals = multipletests(p_values[mask_non_nan], method="fdr_bh")[1]
        pval_adj = np.full(n_rows, np.nan)
        pval_adj[mask_non_nan] = adj_pvals
        peptides_filtered["pval_adj"] = pval_adj
    else:
        peptides_filtered["pval_adj"] = np.nan

    # Up/Down logic MUST remain based on mean_diff and p_value (unchanged)
    peptides_filtered["Up"] = False
    peptides_filtered.loc[
        (peptides_filtered["mean_diff"] > 0) & (peptides_filtered["p_value"] < 0.05),
        "Up"
    ] = True
    peptides_filtered["Up"] = peptides_filtered["Up"].astype("boolean").mask(peptides_filtered["p_value"].isna())

    peptides_filtered["Down"] = False
    peptides_filtered.loc[
        (peptides_filtered["mean_diff"] < 0) & (peptides_filtered["p_value"] < 0.05),
        "Down"
    ] = True
    peptides_filtered["Down"] = peptides_filtered["Down"].astype("boolean").mask(peptides_filtered["p_value"].isna())

    # ---- NEW: rankpct-based TRUE_FC (does NOT affect Up/Down) ----
    if norm == "rankpct":
        # Define a single intensity per peptide per group (mean across replicates),
        # then do within-column rankpct over peptides.
        m1 = peptides_filtered[cols1].mean(axis=1, skipna=True)
        m2 = peptides_filtered[cols2].mean(axis=1, skipna=True)

        p1 = _within_rankpct(m1)
        p2 = _within_rankpct(m2)

        peptides_filtered[true_fc_colname] = p2 - p1

    return peptides_filtered

def _robust_std(series):
    series = pd.Series(series).dropna()
    if series.empty:
        return np.nan
    median = series.median()
    mad = np.median(np.abs(series - median))
    robust_std = 1.4826 * mad
    if np.isnan(robust_std) or robust_std == 0:
        robust_std = series.std(ddof=0)
    return robust_std


def fit_pred_to_true_scaler(pred_fc, true_fc):
    pred_fc = pd.Series(pred_fc)
    true_fc = pd.Series(true_fc)
    pred_median = pred_fc.median()
    true_median = true_fc.median()
    pred_robust_std = _robust_std(pred_fc)
    true_robust_std = _robust_std(true_fc)

    if np.isnan(pred_robust_std) or np.isnan(true_robust_std) or pred_robust_std == 0 or true_robust_std == 0:
        scale_factor = np.nan
    else:
        scale_factor = true_robust_std / pred_robust_std

    return {
        "pred_median": pred_median,
        "true_median": true_median,
        "pred_robust_std": pred_robust_std,
        "true_robust_std": true_robust_std,
        "scale_factor": scale_factor,
    }


def apply_pred_to_true_scaler(pred_fc, scaler):
    pred_fc = pd.Series(pred_fc)
    pred_median = scaler["pred_median"]
    true_median = scaler["true_median"]
    scale_factor = scaler["scale_factor"]

    if np.isnan(scale_factor):
        return pred_fc - pred_median + true_median
    return ((pred_fc - pred_median) * scale_factor) + true_median

def rescale_percentiles(percentiles, target_median, target_mad):
    values = np.asarray(percentiles, dtype=float)
    finite = values[np.isfinite(values)]
    if len(finite) == 0 or not np.isfinite(target_median) or not np.isfinite(target_mad):
        raise ValueError('Missing percentile distribution or target statistics')
    if target_mad <= 0:
        raise ValueError('Predicted target MAD must be positive for intensity rescaling')
    center = np.median(finite)
    mad = np.median(np.abs(finite - center))
    if mad > 0:
        return target_median + (values - center) * target_mad / mad
    std = finite.std(ddof=0)
    if std > 0:
        return target_median + (values - center) * (1.4826 * target_mad) / std
    return values - center + target_median

def a549(root, output):
    source = root / "data/PSME"
    measured = read(source / "a549_replicate_measurements.tsv.gz")
    intensities = [c for c in measured if c.endswith("Intensity") and "MaxLFQ" not in c]
    control = [c for c in intensities if c.startswith("A549_CTRL")]
    treated = [c for c in intensities if c.startswith("A549_PSME4KD")]
    measurements = differential_test(measured, control, treated, mean_centered=False)
    from figures.common.scoring import Scorer

    inputs = pd.concat([read(source / "processed" / f"A549_{condition}_peptides_fp.tsv")
                        for condition in ("CTRL", "PSME4KD")], ignore_index=True)
    scores = Scorer("cell_line").score(inputs, source / "PSME_genename_nolog.tsv", preserve_tpm=True)
    scores["SOURCE_NAME"] = scores.GENE_NAME
    names = ["PSME_A549_CTRL", "PSME_A549_PSME4KD"]
    scores = scores.loc[scores.SAMPLE_NAME.isin(names)]
    pivot = scores.pivot(index=["PEP_SEQ", "HLA_MIN"], columns="SAMPLE_NAME",
                         values=["PRED","TPM","HLA_MIN_RANK","PEP_RAW","SOURCE_NAME"])
    pivot = pivot.drop(columns=("SOURCE_NAME", names[0])).dropna()
    true = pivot["PEP_RAW"][names[1]] - pivot["PEP_RAW"][names[0]]
    prediction = pivot["PRED"][names[1]] - pivot["PRED"][names[0]]
    pairs = pivot.reset_index()
    pairs.columns = ["_".join(col).rstrip("_") for col in pairs.columns]
    pairs["SOURCE_NAME"] = pairs.pop("SOURCE_NAME_" + names[1])
    pairs["PRED_FC"] = apply_pred_to_true_scaler(prediction.reset_index(drop=True),
                        fit_pred_to_true_scaler(prediction, true))
    pairs["TRUE_FC"] = true.to_numpy()
    matched = pairs.merge(measurements, on=["PEP_SEQ", "HLA_MIN"], validate="one_to_one")
    matched["LastAA"] = matched.PEP_SEQ.str[-1]
    if len(matched) != 2249 or int(matched.p_value.notna().sum()) != 1734:
        raise ValueError("A549 inputs differ from the archived measurement/prediction match")
    write_table(output, matched[["LastAA","PRED_FC","TRUE_FC","p_value","Up","Down"]],
                "a549_abundance_changes.tsv")


def fit_predict(x, y, targets):
    """Fit the selected separate median and MAD models on the supplied EDGE RNA."""
    estimates = []
    for value, estimator in zip(y.T, [
        SVR(C=13.574988410664888, epsilon=0.0010635940215046663, gamma=2.9957014962566875e-05, max_iter=20000),
        PLSRegression(n_components=8, scale=False, max_iter=1000, tol=1e-6),
    ]):
        xscale = StandardScaler().fit(x)
        yscale = StandardScaler().fit(value[:, None])
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            estimator.fit(xscale.transform(x), yscale.transform(value[:, None]).ravel())
        scores = np.asarray(estimator.predict(xscale.transform(targets))).reshape(-1, 1)
        estimates.append(yscale.inverse_transform(scores).ravel())
    return np.column_stack(estimates)


def predict_edge_scale(model, targets):
    median_x = (targets - model["median_x_mean"]) / model["median_x_scale"]
    kernel = np.exp(-model["median_gamma"] * cdist(median_x, model["median_support_vectors"], "sqeuclidean"))
    median = kernel @ model["median_dual"] + model["median_intercept"]

    mad_x = (targets - model["mad_x_mean"]) / model["mad_x_scale"]
    mad = (mad_x - model["mad_center"]) @ model["mad_coefficients"] + model["mad_intercept"]
    median = median * model["median_y_scale"] + model["median_y_mean"]
    mad = mad * model["mad_y_scale"] + model["mad_y_mean"]
    return np.column_stack([median, mad])


def hct116_percentiles(root, rna):
    from figures.common.scoring import Scorer

    keys = ["PEP_SEQ", "SOURCE_NAME", "HLA_MIN", "HLA_MIN_RANK"]
    source = root / "data/sysmhc5_cell_line/processed/HCT116_peptides_fp.tsv"
    peptides = read(source, keys).dropna().copy()
    peptides["GENE_NAME"] = peptides.SOURCE_NAME.str.replace(", ", ";", regex=False)
    scorer = Scorer("cell_line")
    ranks = []
    for condition, name in [("PSME4", "PRED_pct"), ("Non-Targeting", "PRED_pct_NT")]:
        scored = scorer.score(peptides.assign(SAMPLE_NAME=condition, RNALIST_INDEX=condition), rna)
        percentile = (scored.PRED.rank(method="average") - .5) / scored.PRED.notna().sum()
        ranks.append(scored[keys].assign(**{name: percentile}))
    return ranks[0].merge(ranks[1], on=keys, validate="one_to_one")


def edge_calibration_inputs(root, features):
    source = root / "data/EDGE"
    samples = read(source / "summary_data_split_fp.tsv", ["Sample"]).Sample
    training = pd.concat(
        [
            read(
                source / "processed" / f"{sample}_peptides_fp.tsv",
                ["RNALIST_INDEX", "HLA_MIN", "PEP_RAW"],
            )
            for sample in samples
        ],
        ignore_index=True,
    )
    training = training.loc[training.HLA_MIN.ne("HLA-C03:01")]
    summaries = training.groupby("RNALIST_INDEX").PEP_RAW.agg(
        median="median", mad=lambda v: np.median(np.abs(v - np.median(v)))
    )
    if len(summaries) != 72 or len(samples) != 72 or len(features) != 472:
        raise ValueError("Expected the study's 72 EDGE profiles and 472 ordered features")
    rna = pd.read_table(source / "EDGE_genename_nolog.tsv", index_col=0)
    predictors = np.log2(rna.loc[summaries.index, features] + 1)
    return predictors, summaries[["median", "mad"]].to_numpy()


def hct116(root, output, draws=2000):
    with np.load(EDGE_MODEL, allow_pickle=False) as bundle:
        artifact = {key: bundle[key] for key in bundle.files}
    source = root / "hct116"
    predictors, y = edge_calibration_inputs(root, artifact["features"])
    rna = pseudobulk_cpm(source / PERTURB_SEQ)
    target_rna = rna.reindex(columns=predictors.columns, fill_value=0)
    targets = np.log2(target_rna + 1).to_numpy()
    x = predictors.to_numpy()
    if not (np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(targets).all()):
        raise ValueError("Missing paired RNA or intensity values")
    pairs = hct116_percentiles(root, rna)
    estimate = predict_edge_scale(artifact, targets)
    def rescale(stats):
        base = rescale_percentiles(pairs.PRED_pct_NT, *stats[0])
        kd = rescale_percentiles(pairs.PRED_pct, *stats[1])
        return kd - base
    change = rescale(estimate)
    candidate = pairs.PEP_SEQ.eq("EVDPIGHLY") & pairs.HLA_MIN.eq("HLA-A01:01")
    if candidate.sum() != 1:
        raise ValueError("Expected one measured MAGEA3 peptide–HLA candidate")
    point = float(np.exp2(change[candidate][0]))
    rng = np.random.default_rng(20261214)
    bootstrap = []
    for _ in range(draws):
        sampled = rng.integers(0, len(x), len(x))
        stats = fit_predict(x[sampled], y[sampled], targets)
        bootstrap.append(float(np.exp2(rescale(stats)[candidate][0])))
    lo, median, hi = np.quantile(bootstrap, [.025, .5, .975])
    pairs["PRED_FC_SCALED"] = change
    pairs["LastAA"] = pairs.PEP_SEQ.str[-1]
    write_table(output, pairs[["LastAA","PRED_FC_SCALED"]], "hct116_residue_changes.tsv.gz")
    nine_mers = pairs.loc[pairs.PEP_SEQ.str.len().eq(9)]
    coordinates = peptide_embedding(nine_mers.PEP_SEQ)
    t_sne = nine_mers.merge(coordinates, on="PEP_SEQ", validate="many_to_one")
    if len(t_sne) != 6159:
        raise ValueError(f"The HCT116 nine-mer coordinate join returned {len(t_sne)} rows")
    # The t-SNE uses the nine-mer subset for both percentile distributions.
    t_sne["PRED_FC_SCALED"] = (rescale_percentiles(t_sne.PRED_pct, *estimate[1])
                              - rescale_percentiles(t_sne.PRED_pct_NT, *estimate[0]))
    write_table(output, t_sne[["tSNE1","tSNE2","PRED_FC_SCALED"]], "hct116_tsne.tsv.gz")
    write_table(output, pd.DataFrame({"condition": ["Control","PSME4 KD"], "point": [1.,point],
                                     "lower": [1.,lo], "upper": [1.,hi],
                                     "bootstrap_median": [np.nan,median]}), "hct116_relative_intensity.tsv")
