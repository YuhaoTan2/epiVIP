"""Compute manuscript benchmark statistics from per-pMHC predictions and measurements."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from figures.common.tables import write_table

from .directed_auc import directed_auc
from .inputs import KEY
from .ranking_metrics import cindex, spearman

UNIVERSE = "strict_unseen_all8_common"
BENCHMARK = Path(__file__).resolve().parent


def prepare(root, output):
    from .comparators import score_external
    from .inference import score_profiles
    from .inputs import load_benchmark

    data, meta, reference = load_benchmark(root)
    models = [row["id"] for row in json.loads((BENCHMARK / "benchmark_method_order.json").read_text())["methods"]]
    scores = data.loc[~data.PEP_SEQ.isin(reference)].reset_index(drop=True)
    scores["epiVIP"] = score_profiles(root, scores, meta)
    scores["Linear_all_lengths"] = score_profiles(root, scores, meta, "linear")
    scores["expression"] = scores.TPM_ORI
    scores["NetMHCpan_EL_inverse_rank"] = 1 / scores.HLA_MIN_RANK
    external = score_external(scores, root, output)
    if not scores.index.equals(external.index):
        raise ValueError("The comparator rows differ from the planned benchmark input rows.")
    scores = pd.concat([scores, external], axis=1)
    scores = scores.loc[np.isfinite(scores[models]).all(axis=1)].copy()
    display_alleles = sorted(scores.HLA_MIN.unique())
    metrics = []
    strata = []
    for key, subset in scores.groupby(KEY):
        meta_row = meta.loc[key]
        common = dict(zip(KEY, key))
        common["universe"] = UNIVERSE
        y = subset.PEP_NORMSET5.to_numpy()
        quartiles = 1 + (y[:, None] > np.quantile(y, [.25, .5, .75])[None, :]).sum(axis=1)
        for method in models:
            score = subset[method].to_numpy()
            rho = spearman(y.tolist(), score.tolist())
            record = dict(common, Method=method, n=len(y))
            metrics.append(dict(record, Metric="Spearman", Diff_min=np.nan, value=rho))
            for gap in (.5, 2.):
                concordance, n = cindex(y.tolist(), score.tolist(), gap)
                auc, n_auc = directed_auc(y, score, gap)
                if n != n_auc:
                    raise ValueError(f"Pair counts differ for {key}, {method}, gap {gap}")
                metrics.extend([dict(record, Metric="C_index", Diff_min=gap, value=concordance),
                                dict(record, Metric="pairwise_AUC", Diff_min=gap, value=auc)])
            identity = meta_row.sample_identity
            strata.append(("acquisition", meta_row.Category, method, identity, len(y), rho))
            if pd.notna(meta_row.tissue_group) and meta_row.tissue_group:
                strata.append(("tissue", meta_row.tissue_group, method, identity, len(y), rho))
            segments = [("quartile", f"Q{q}", quartiles == q) for q in range(1, 5)]
            segments.extend(("hla", allele, subset.HLA_MIN.eq(allele).to_numpy()) for allele in display_alleles)
            for family, label, mask in segments:
                size = int(mask.sum())
                if size == 0 or (family == "hla" and size < 20):
                    continue
                value = spearman(y[mask].tolist(), score[mask].tolist())
                strata.append((family, label, method, identity, size, value))
    metrics = pd.DataFrame(metrics)
    counts = metrics.loc[metrics.Method.eq("epiVIP") & metrics.Metric.eq("Spearman")].groupby("Test_set").n.sum().to_dict()
    expected = json.loads((BENCHMARK/"render_counts.json").read_text())
    if counts != expected:
        raise ValueError(f"Benchmark input mismatch. Expected {expected}, found {counts}")
    write_table(output, metrics, "benchmark_metrics.tsv.gz")
    data = pd.DataFrame(strata, columns=["family", "group", "Method", "identity", "n", "value"])
    aggregate = data.groupby(["family","group","Method"], as_index=False).agg(
        mean=("value","mean"), N_biological_samples=("identity","nunique"),
        N_profiles=("n","size"), pMHCs=("n","sum"))
    aggregate["display"] = ~aggregate.family.isin(["hla","tissue"]) | aggregate.N_biological_samples.ge(4)
    aggregate.insert(0,"universe",UNIVERSE)
    write_table(output, aggregate, "benchmark_strata.tsv")
    (output / "benchmark_verification.json").write_text(json.dumps({
        "passed": True, "source": "Zenodo measurements, epiVIP inference, and external predictor scores",
    }, indent=2) + "\n")
