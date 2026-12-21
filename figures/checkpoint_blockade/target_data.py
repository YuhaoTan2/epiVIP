"""Adapt the original annotated peptide exports to the epiVIP inference inputs."""

from pathlib import Path
import re

import numpy as np
import pandas as pd

from .study_data import SU2C_WORKBOOK, expression_data

CLONALITY = {"Liu": ("ccf_hat", .8), "SU2C": ("CCF_hat_cluster", .85), "Riaz": ("CI95", .95)}
BOUND_EXPORTS = {
    "Liu": "neoantigen_bound_visibility_ref_v3ba.tsv",
    "SU2C": "neoantigen_bound_visibility_ref_v3ba.tsv",
    "Riaz": "pre_neoantigen_bound_visibility_ref_v3ba.tsv",
}
COMMON = Path(__file__).resolve().parents[1] / "common"
DISTANCE_MATRIX = COMMON.parent / "immunogenicity/epitope_distance.tsv"


def target_input(directory, cohort, matched_clinical_ids):
    """Reuse annotated bindings and clonality, and always recompute epiVIP scores."""
    column, threshold = CLONALITY[cohort]
    columns = ["SAMPLE_NAME", "RNALIST_INDEX", "GENE_NAME", "PEP_SEQ", "HLA_MIN", "HLA_MIN_RANK",
               "HGVSp_Short", "TPM", column]
    targets = pd.read_table(directory / BOUND_EXPORTS[cohort], usecols=columns,
                            dtype={"SAMPLE_NAME": str, "RNALIST_INDEX": str})
    targets = targets.loc[targets.SAMPLE_NAME.isin(matched_clinical_ids)].copy()
    retained = targets[column].notna()
    targets["clonal"] = pd.Series(pd.NA, index=targets.index, dtype="string")
    targets.loc[retained, "clonal"] = np.where(targets.loc[retained, column].ge(threshold),
                                               "Clonal", "Subclonal")

    matrix = pd.read_table(DISTANCE_MATRIX, index_col=0)
    maximum = matrix.to_numpy().max()
    scores = {}
    for mutation in targets.HGVSp_Short.dropna().unique():
        parts = mutation.split(",")
        if any(len(part) < 3 for part in parts):
            continue
        substitutions = {(part[2], part[-1]) for part in parts}
        if all(before in matrix.index and after in matrix.columns for before, after in substitutions):
            scores[mutation] = np.mean([matrix.loc[before, after] for before, after in substitutions]) / maximum
    targets["Dist_epidist"] = targets.HGVSp_Short.map(scores)
    return targets.dropna(subset="Dist_epidist").assign(Sample=lambda frame: frame.SAMPLE_NAME)


def _polysolver_alleles(names):
    alleles = []
    for value in names:
        _, gene, first, second, *_ = value.split("_")
        alleles.append(f"HLA-{gene.upper()}{first}:{second}")
    return list(dict.fromkeys(alleles))


def liu_hla_calls(path, samples):
    table = pd.read_table(path, usecols=["Sample", "HLA"], dtype=str).set_index("Sample", verify_integrity=True)
    missing = set(samples) - set(table.index)
    if missing:
        raise ValueError(f"{path.name} lacks HLA calls for {len(missing)} analyzed Liu profiles.")
    calls = {}
    for sample in samples:
        value = table.at[sample, "HLA"]
        alleles = []
        for allele in value.split(",") if pd.notna(value) else []:
            match = re.fullmatch(r"(?:HLA-)?([ABC])\*?(\d{2}):(\d{2})", allele.strip())
            if not match:
                raise ValueError(f"Expected two-field class I HLA alleles in {path.name}.")
            alleles.append(f"HLA-{match[1]}{match[2]}:{match[3]}")
        if {allele[4] for allele in alleles} != {"A", "B", "C"}:
            raise ValueError(f"Each analyzed sample in {path.name} needs calls for HLA-A, HLA-B and HLA-C.")
        calls[sample] = list(dict.fromkeys(alleles))
    return calls


def hla_calls(directory, cohort, samples):
    if cohort == "Liu":
        return liu_hla_calls(directory / "hla.tsv", samples)
    if cohort == "Riaz":
        data = pd.read_table(directory / "optitype/hlatype.tsv", index_col=0)
        return {sample: list(dict.fromkeys(value.strip().replace("*", "")
                                           for value in data.at[sample, "HLA"].split(",")))
                for sample in samples}
    data = pd.read_excel(directory / SU2C_WORKBOOK, sheet_name="Table_S9_Polysolver_HLA_Results", index_col=0)
    missing = set(samples) - set(data.index)
    if missing:
        raise ValueError(f"Missing HLA calls for {len(missing)} analyzed {cohort} profiles.")
    return {sample: _polysolver_alleles(data.loc[sample].dropna().tolist()) for sample in samples}


def reference_input(scorer, matrix, alleles, sample, profile, rna):
    ref = scorer.app.process_ref_v3(alleles, matrix)
    # The original study joined raw TPM by gene and summed it within each peptide.
    values = ref[["PEP_SEQ", "GENE_NAME"]].assign(GENE_NAME=lambda frame: frame.GENE_NAME.str.split(";"))
    values = values.explode("GENE_NAME").merge(rna.loc[profile].rename("TPM"), left_on="GENE_NAME",
                                              right_index=True, how="left")
    total = values.groupby("PEP_SEQ").TPM.sum()
    return ref.assign(SAMPLE_NAME=sample, RNALIST_INDEX=profile,
                      TPM=np.log2(ref.PEP_SEQ.map(total) + 1))


def score_original_inputs(directory, cohort, scorer, matched_clinical_ids):
    targets = target_input(directory, cohort, matched_clinical_ids)
    if targets.empty:
        raise ValueError(f"No {cohort} peptide measurements matched the clinical cohort.")
    profiles = targets[["SAMPLE_NAME", "RNALIST_INDEX"]].drop_duplicates()
    if profiles.SAMPLE_NAME.duplicated().any() or profiles.RNALIST_INDEX.duplicated().any():
        raise ValueError(f"Expected one RNA profile per {cohort} sample.")
    genes = expression_data(directory, cohort, profiles.RNALIST_INDEX.tolist(), collapse=False)
    if not profiles.RNALIST_INDEX.isin(genes.columns).all():
        raise ValueError(f"The original {cohort} RNA table is missing an analyzed RNA profile.")
    all_rna = genes.T.rename_axis(index="RNALIST_INDEX", columns="GENE_NAME")
    model_rna = all_rna.loc[:, ~all_rna.columns.duplicated()].copy()
    genotypes = hla_calls(directory, cohort, profiles.SAMPLE_NAME.tolist())
    rank_matrix = pd.read_table(COMMON / "ref3_el_ranks.tsv.gz", index_col=0)
    chunks = []
    for sample, profile in profiles.itertuples(index=False):
        if not set(genotypes[sample]).issubset(rank_matrix.columns):
            raise ValueError(f"The reference matrix lacks an HLA call in {cohort}.")
        ref = reference_input(scorer, rank_matrix, genotypes[sample], sample, profile, all_rna)
        chunks.append(scorer.score(targets.loc[targets.SAMPLE_NAME.eq(sample)], model_rna.loc[[profile]],
                                   reference=ref, preserve_tpm=True))
    return pd.concat(chunks, ignore_index=True)
