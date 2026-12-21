"""Run the released benchmark weights on measurements from the cohort archive."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from figures.common.scoring import Scorer
from .inputs import KEY, PMHC_KEY, load_benchmark

MODELS = Path("model/benchmark")


def from_state(state_file, *, peptide_length=None, variant=None):
    """Build the original architecture from inference-only tensors."""
    import torch
    from model.models import Linear_reg_pmhc, WholeCompare_v3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state = torch.load(state_file, map_location="cpu", weights_only=True)
    features = state["rna_scaler.mean"].numel()
    norms = (features, 0., 1., np.zeros(features), np.ones(features))
    if peptide_length is not None:
        model = Linear_reg_pmhc(*norms, pep_len=peptide_length)
    elif variant is not None:
        from .ablation_models import ControlledFeatureModel

        model = ControlledFeatureModel(*norms, variant=variant)
    else:
        model = WholeCompare_v3(*norms)
    model.load_state_dict(state)
    return model.to(device).eval()


def score_profiles(root, data, meta, checkpoint="epiVIP"):
    """Score by measured condition with the historical tissue/cell-line routing."""
    results, scorers = [], {}
    for key, part in data.groupby(KEY, sort=False):
        cohort = key[1]
        kind = meta.loc[key].Sample_type
        branch = "sample" if kind in {"Tumor", "Normal", "PDX"} else "cell_line"
        if branch not in scorers:
            if checkpoint == "epiVIP":
                scorers[branch] = Scorer(branch)
            elif checkpoint == "linear":
                model = from_state(root / MODELS / f"linear_{branch}.pt", peptide_length=11)
                scorers[branch] = Scorer(branch, model=model)
            else:
                model = from_state(root / MODELS / "ablation" / f"{checkpoint}_{branch}.pt", variant=checkpoint)
                scorers[branch] = Scorer(branch, model=model)
        rna = root / "data" / cohort / f"{cohort}_genename_nolog.tsv"
        if not rna.is_file():
            raise FileNotFoundError(f"Required gene-level expression is missing for {cohort}. See figures/README.md.")
        part = part.copy()
        if cohort == "lung":
            part["RNALIST_INDEX"] = part.SAMPLE_NAME
        output = scorers[branch].score(part, rna, preserve_tpm=True)
        results.append(pd.Series(output.PRED.to_numpy(), index=part.index))
    return pd.concat(results).reindex(data.index)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cohort", action="append", help="Limit inference to the named benchmark cohort (repeatable)")
    parser.add_argument("--exclude-cohort", action="append", default=[],
                        help="Exclude a cohort whose expression data are unavailable (repeatable)")
    args = parser.parse_args()

    data, metadata, reference = load_benchmark(args.source)
    selected = ~data.PEP_SEQ.isin(reference)
    if args.cohort:
        selected &= data.Dataset_name.isin(args.cohort)
    selected &= ~data.Dataset_name.isin(args.exclude_cohort)
    rows = data.loc[selected]
    if rows.empty:
        parser.error("No strictly unseen benchmark rows match the requested cohort.")
    prediction = score_profiles(args.source, rows, metadata)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rows[PMHC_KEY + ["PEP_NORMSET5"]].assign(PRED=prediction).to_csv(args.out, sep="\t", index=False)


if __name__ == "__main__":
    main()
