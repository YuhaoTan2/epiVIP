"""Evaluate the published leave-one-cohort-out checkpoints on deposited data."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from application.epivip_predict import predict_single
from figures.benchmark.ranking_metrics import spearman
from model import data
from model.models import WholeCompare_v3
from .inference import MODELS

HERE = Path(__file__).resolve().parent

WEIGHTS = MODELS / "loco"
PEPTIDE_COLUMNS = ["SAMPLE_NAME", "RNALIST_INDEX", "PEP_SEQ", "HLA_MIN", "TPM_ORI", "PEP_NORMSET5"]


def cohort_directory(source):
    for candidate in (source / "data", source / "training_open_access", source):
        if (candidate / "lung").is_dir():
            return candidate
    raise FileNotFoundError("Extract the Zenodo cohort archive before running LOCO.")


def load_profiles(cohorts):
    """Read the exact baseline profiles and restore the fixed grouped split."""
    manifest = pd.read_table(HERE / "loco_profiles.tsv")
    frames = []
    for (cohort, filename, suffix), expected in manifest.groupby(
        ["dataset", "summary_filename", "peptide_suffix"], sort=False
    ):
        folder = cohorts / cohort
        samples = pd.read_table(folder / filename, usecols=["Sample", "Sample_type"], dtype={"Sample": str})
        samples["profile"] = [
            sha256(f"{cohort}:{sample}".encode()).hexdigest() for sample in samples.Sample
        ]
        rows = expected.merge(samples, on="profile", validate="one_to_one")
        if len(rows) != len(expected):
            raise ValueError(f"The deposited {cohort} metadata omit one or more LOCO baseline profiles.")
        for row in rows.itertuples(index=False):
            peptide = folder / "processed" / f"{row.Sample}_peptides_{suffix}.tsv"
            measurements = pd.read_table(peptide, usecols=PEPTIDE_COLUMNS)
            if len(measurements) != row.rows:
                raise ValueError(f"The deposited {cohort} peptide row count differs from the LOCO input.")
            if cohort == "lung":
                measurements["RNALIST_INDEX"] = measurements.SAMPLE_NAME
            measurements.rename(columns={"TPM_ORI": "TPM"}, inplace=True)
            supported = (
                measurements.HLA_MIN.isin(data.hla_seq_dict)
                & measurements.PEP_SEQ.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]{8,11}", na=False)
                & np.isfinite(measurements[["TPM", "PEP_NORMSET5"]]).all(axis=1)
            )
            route = "cell_line" if row.Sample_type in {"Cell_line", "CDX"} else "sample"
            frames.append(measurements.loc[supported].assign(
                cohort=cohort, group=row.validation_group, validation=row.inner_validation, route=route
            ))
    groups = manifest.groupby("dataset").validation_group.agg(set).to_dict()
    return pd.concat(frames, ignore_index=True), groups


def unseen_peptides(measurements, cohort, groups):
    held = measurements.cohort.eq(cohort)
    # Validation overlap removal leaves the union of training and validation sequences unchanged.
    reference = measurements.loc[
        ~held & ~measurements.group.isin(groups[cohort])
        & (measurements.validation | measurements.HLA_MIN.ne("HLA-C03:01")),
        "PEP_SEQ",
    ]
    return measurements.loc[held & ~measurements.PEP_SEQ.isin(set(reference))]


def load_rna(filename):
    feature_list, _ = data.get_ensembl_id_fn("filtered")
    genes = Path(feature_list).read_text().splitlines()
    rna = np.log2(pd.read_table(filename, index_col=0) + 1)
    return rna.reindex(columns=genes, fill_value=0).fillna(0)


def load_checkpoint(weights, cohort, route, device):
    state = torch.load(weights / cohort / f"{route}.pt", map_location="cpu", weights_only=True)
    n_features = state["rna_scaler.mean"].numel()
    model = WholeCompare_v3(
        rna_input_size=n_features, mean_rna_tpm=0, std_rna_tpm=1,
        mean_whole_rna=np.zeros(n_features), std_whole_rna=np.ones(n_features),
        max_len=11 + data.hla_length,
    )
    model.load_state_dict(state)
    return model.to(device).eval()


def predict(held, rna, weights, cohort, device):
    chunks = []
    for route, part in held.groupby("route", sort=False):
        model = load_checkpoint(weights, cohort, route, device)
        for start in range(0, len(part), 8192):
            batch = part.iloc[start:start + 8192].reset_index(drop=True)
            chunks.append(predict_single(model, batch, rna, use_rna=True, use_flank=0))
    return pd.concat(chunks, ignore_index=True)


def prepare(source, output, lung_rna=None, device=None):
    """Write the panel's sample Spearman values and cohort labels/counts."""
    source, output = Path(source), Path(output)
    cohorts = cohort_directory(source)
    lung_rna = Path(lung_rna) if lung_rna else cohorts / "lung" / "lung_genename_nolog.tsv"
    if not lung_rna.is_file():
        raise FileNotFoundError(
            "Supply the matching lung expression matrix as an unlogged gene TPM TSV "
            "with RNA profile identifiers in the first column. The source RNA study is "
            "EGA EGAS00001006298. Pass the prepared matrix filename as --lung-rna."
        )
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    measurements, groups = load_profiles(cohorts)
    folds = pd.read_table(HERE / "loco_folds.tsv")
    values, summaries = [], []
    for fold in folds.itertuples(index=False):
        cohort = fold.cohort
        cohort_rows = measurements.loc[measurements.cohort.eq(cohort), "SAMPLE_NAME"]
        cohort_profiles = cohort_rows.drop_duplicates().sort_values()
        held = unseen_peptides(measurements, cohort, groups)
        counts = (len(cohort_rows), len(cohort_profiles), len(held))
        expected = (fold.held_pMHC_measurements, fold.N_sample_conditions, fold.strict_unseen_pMHC)
        if counts != expected:
            raise ValueError(f"The deposited data produced unexpected {cohort} LOCO split counts.")
        rna_path = lung_rna if cohort == "lung" else cohorts / cohort / f"{cohort}_genename_nolog.tsv"
        rna = load_rna(rna_path)
        if not rna.index.is_unique or not held.RNALIST_INDEX.isin(rna.index).all():
            raise ValueError(f"The {cohort} expression matrix does not match the held-out profiles.")
        scored = predict(held, rna, source / WEIGHTS, cohort, device)
        if not np.isfinite(scored.PRED).all():
            raise ValueError(f"The {cohort} LOCO checkpoint returned non-finite predictions.")
        correlations = {
            profile: spearman(group.PEP_NORMSET5.tolist(), group.PRED.tolist())
            for profile, group in scored.groupby("SAMPLE_NAME") if len(group) > 1
        }
        correlations = cohort_profiles.map(correlations)
        values.append(pd.DataFrame({"cohort": cohort, "value": correlations.to_numpy()}))
        if correlations.count() != fold.N_finite:
            raise ValueError(f"The {cohort} LOCO evaluation gave an unexpected number of finite correlations.")
        summaries.append({
            "cohort": cohort, "cohort_label": fold.cohort_label,
            "N_sample_conditions": fold.N_sample_conditions, "mean_Spearman": correlations.mean(),
        })
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).sort_values("mean_Spearman", ascending=False).to_csv(
        output / "loco_summary.tsv", sep="\t", index=False
    )
    pd.concat(values, ignore_index=True).to_csv(output / "loco_values.tsv", sep="\t", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lung-rna", type=Path)
    parser.add_argument("--device", choices=["cpu", "cuda"])
    args = parser.parse_args()
    prepare(args.source, args.output, args.lung_rna, args.device)
