"""Recompute motif, cohort and feature-ablation figure values from prediction rows."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_rel

from figures.common.tables import write_table

from .ablation_models import VARIANTS
from .inference import score_profiles
from .inputs import load_benchmark

from .inputs import KEY


def motif_components(reference, test):
    peptides = sorted(reference | test)
    index = {peptide: i for i, peptide in enumerate(peptides)}
    parent, size = list(range(len(peptides))), [1] * len(peptides)

    def root(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    owner = {}
    for i, sequence in enumerate(peptides):
        for start in range(len(sequence) - 7):
            word = sequence[start:start+8]
            first = owner.setdefault(word, i)
            a, b = root(i), root(first)
            if a == b:
                continue
            if size[a] < size[b]:
                a, b = b, a
            parent[b] = a
            size[a] += size[b]
    ref_roots = {root(index[sequence]) for sequence in reference}
    return {sequence for sequence in test if root(index[sequence]) not in ref_roots}


def motif_overlap(reference, scores, output):
    novel = motif_components(reference, set(scores.PEP_SEQ))
    rows = []
    for key, batch in scores.loc[~scores.PEP_SEQ.isin(reference)].groupby(KEY):
        retained = batch.loc[batch.PEP_SEQ.isin(novel)]
        if len(retained) < 20:
            continue
        r = spearmanr(retained.PEP_NORMSET5, retained.PRED).statistic
        if np.isfinite(r):
            rows.append(dict(zip(KEY,key), pMHC=len(retained), base_unseen_pMHC=len(batch), Spearman=r,
                             base_Spearman=spearmanr(batch.PEP_NORMSET5,batch.PRED).statistic))
    frame = pd.DataFrame(rows).sort_values(KEY)
    assert len(frame) == 44 and int(frame.pMHC.sum()) == 22569
    frame["plot_order"] = frame.groupby("Test_set").cumcount()
    write_table(output, frame.drop(columns=["Dataset_name","Sample_name"]), "motif_overlap_values.tsv")


def ablation_scores(root, scores, metadata, reference, output):
    unseen = scores.loc[~scores.PEP_SEQ.isin(reference)].copy()
    rows = []
    for variant in VARIANTS:
        prediction = unseen.PRED if variant == "full" else score_profiles(root, unseen, metadata, variant)
        for key, subset in unseen.assign(prediction=prediction).groupby(KEY):
            rho = spearmanr(subset.PEP_NORMSET5, subset.prediction).statistic
            rows.append(dict(zip(KEY, key), model=variant, value=rho, pMHC_measurements=len(subset)))
    frame = pd.DataFrame(rows)
    matched = frame.pivot(index=KEY, columns="model", values="value")
    if matched.shape != (45, 5) or not np.isfinite(matched).all().all():
        raise ValueError("Expected five finite correlations for each of the 45 benchmark profiles.")
    stats = [{"model": variant, "paired_t_p": ttest_rel(matched[variant], matched.full).pvalue}
             for variant in VARIANTS if variant != "full"]
    order = frame.groupby("model", as_index=False).value.mean().rename(columns={"value": "mean"})
    write_table(output, frame[["model", "value", "pMHC_measurements"]], "ablation_values.tsv")
    write_table(output, order.sort_values("mean", ascending=False), "ablation_order.tsv")
    write_table(output, pd.DataFrame(stats), "ablation_pvalues.tsv")


def prepare(root, output):
    from .loco import prepare as prepare_loco

    scores, metadata, reference = load_benchmark(root)
    scores["PRED"] = score_profiles(root, scores, metadata)
    motif_overlap(reference, scores, output)
    ablation_scores(root, scores, metadata, reference, output)
    prepare_loco(root, output)
