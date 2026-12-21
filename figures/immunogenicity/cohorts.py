"""Recover immunogenicity model inputs from the original cohort source files."""

from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from figures.benchmark.comparators import executable
from figures.common.tables import read

from .recognition import recognition

HERE = Path(__file__).resolve().parent
PMHC = ["PEP_SEQ", "GENE_NAME", "HLA_MIN", "HLA_MIN_RANK"]


def alleles(text):
    compact = [re.sub(r"HLA-|[:*\s]", "", part.upper()) for part in text.split(",")]
    if any(not re.fullmatch("[ABC][0-9]{4}", token) for token in compact):
        raise ValueError("The cohort HLA table contains an unsupported class I allele.")
    return list(dict.fromkeys(f"HLA-{token[:3]}:{token[3:]}" for token in compact))


def bind(peptides, hla, scratch):
    """Assign the lowest NetMHCpan 4.1 EL rank in the supplied allele order."""
    with TemporaryDirectory(dir=scratch) as directory:
        directory = Path(directory)
        inputs, output = directory / "peptides.txt", directory / "scores.xls"
        inputs.write_text("\n".join(sorted(set(peptides))) + "\n")
        subprocess.run([executable("EPIVIP_NETMHCPAN", "netMHCpan"), "-p", str(inputs),
                        "-xls", "-a", ",".join(hla), "-xlsfile", str(output)],
                       stdout=subprocess.DEVNULL, check=True)
        if not output.is_file():
            raise RuntimeError("NetMHCpan did not write the expected EL rank output.")
        frame = pd.read_table(output, header=[0, 1])
    rank_indices = [i for i, (_, metric) in enumerate(frame.columns) if metric == "EL_Rank"]
    scores = frame.iloc[:, rank_indices].set_axis(hla, axis=1)
    result = pd.DataFrame({"PEP_SEQ": frame.iloc[:, 1], "HLA_MIN_RANK": scores.min(axis=1),
                           "HLA_MIN": scores.idxmin(axis=1)})
    if set(result.PEP_SEQ) != set(peptides) or result.PEP_SEQ.duplicated().any():
        raise ValueError("NetMHCpan returned unexpected peptide rows.")
    return result


def assign_rna(frame, sample, expression):
    # The historical pipeline first adds source-gene expression by peptide, then logs it.
    mapped = frame.GENE_NAME.str.split(";").explode().map(expression)
    per_row = mapped.groupby(level=0).sum().reindex(frame.index)
    per_peptide = per_row.groupby(frame.PEP_SEQ).sum()
    return frame.assign(SAMPLE_NAME=sample, RNALIST_INDEX=sample,
                        TPM=np.log2(frame.PEP_SEQ.map(per_peptide) + 1))


def load_reference():
    matrix = pd.read_table(HERE.parent / "common/ref3_el_ranks.tsv.gz", index_col=0)
    matrix.index.name = "entry"
    matrix.columns.name = "HLA_MIN"
    binders = matrix.where(matrix.lt(2)).stack().rename("HLA_MIN_RANK").reset_index()
    binders[["PEP_SEQ", "GENE_NAME"]] = binders.pop("entry").str.split("_", n=1, expand=True)
    return binders[PMHC]


def ref_pmhc(reference, hla):
    rank_order = {allele: position for position, allele in enumerate(hla)}
    candidates = reference.loc[reference.HLA_MIN.isin(hla)].copy()
    candidates["tie"] = candidates.HLA_MIN.map(rank_order)
    candidates = (candidates.sort_values(["HLA_MIN_RANK", "tie"], kind="stable")
                  .drop_duplicates(["PEP_SEQ", "GENE_NAME"]))
    grouping = ["PEP_SEQ", "HLA_MIN", "HLA_MIN_RANK"]
    return candidates.groupby(grouping, as_index=False).GENE_NAME.agg(";".join)[PMHC]


def load_alban_rna(workbook):
    counts = pd.read_excel(workbook, sheet_name="CountTableBMS153", index_col=0)
    lengths = read(HERE / "gencode45_gene_lengths.tsv.gz")
    joined = counts.merge(lengths, left_index=True, right_on="Geneid").set_index("Geneid")
    rpk = joined.drop(columns="Length").div(joined.Length, axis=0) * 1000
    return rpk.div(rpk.sum() / 1e6).T


def load_alban(folder):
    rna = load_alban_rna(folder / "rna.xlsx")
    assay = pd.read_excel(folder / "immunogenicity.xlsx", sheet_name="maf", usecols=[
        "patient", "HLAI", "MT.Peptide.x", "WT.Peptide", "Hugo_Symbol", "AAChange", "tetramer",
    ])
    assay = (assay.rename(columns={"MT.Peptide.x": "PEP_SEQ",
                                   "Hugo_Symbol": "GENE_NAME"})
             .dropna(subset=["PEP_SEQ"]))
    profiles = set(rna.index.str.removesuffix("_pre")) & set(rna.index.str.removesuffix("_on"))
    assay = assay.loc[assay.patient.isin(profiles)]
    hla = assay[["patient", "HLAI"]].drop_duplicates().set_index("patient").HLAI.map(alleles)
    if not hla.index.is_unique:
        raise ValueError("Alban input contains conflicting HLA profiles.")
    return assay, hla, rna


def braun_response(assay, label, treated_prefix, control_prefix, replicates):
    treated, control = (assay[[f"{prefix}_Replicate{i:02d}" for i in range(1, replicates + 1)]]
                        for prefix in (treated_prefix, control_prefix))
    test = ttest_ind(treated, control, axis=1, nan_policy="omit", equal_var=False)
    treated_median, control_median = treated.median(axis=1), control.median(axis=1)
    fold_change = (treated_median + 1) / (control_median + 1)
    assay[label] = fold_change.gt(3) & (test.pvalue < .05)
    assay[f"{label}_Diff"] = treated_median - control_median


def load_braun(folder):
    assay = pd.read_excel(folder / "immunogenicity.xlsx", sheet_name="In Vitro")
    braun_response(assay, "PeptideStim", "InVitro_PeptideStim", "InVitro_NoStim", 3)
    braun_response(assay, "TumorStim", "VaccineExpanded_TumorStim", "VaccineExpanded_NoStim", 6)
    assay["AAChange"] = assay.Gene_and_Protein_Change.str.split("|", regex=False).str[1]
    keys = ["Patient_ID", "Short_Epitope", "Hugo_Symbol", "AAChange", "Variant_Type"]
    assay = (assay.groupby(keys, as_index=False)
             .agg(PeptideStim=("PeptideStim", "any"), TumorStim_Diff=("TumorStim_Diff", "max"))
             .rename(columns=dict(zip(keys[:3], ["patient", "PEP_SEQ", "GENE_NAME"]))))
    assay["patient"] = assay.patient.astype(str)
    hla = read(folder / "hlatype.tsv").assign(Patient=lambda d: d.Patient.astype(str)).set_index("Patient").HLA.map(alleles)
    rna = pd.read_table(folder / "braun_genename_nolog.tsv", index_col=0)
    rna.index = rna.index.astype(str)
    assay = assay.loc[assay.patient.isin(hla.index.intersection(rna.index))]
    return assay, hla, rna


def prepare_vaccine(cohort, source, output, reference):
    assay, hla, rna = (load_alban if cohort == "Alban" else load_braun)(source)
    annotated, references = [], []
    # The paper's Braun reference used the same fixed HLA library for all RNA samples.
    # Its source notebook takes the last profile from the sorted assay roster.
    braun_alleles = sorted(hla.loc[max(assay.patient)]) if cohort == "Braun" else None
    for patient, group in assay.groupby("patient", sort=True):
        target = patient + "_pre" if cohort == "Alban" else patient
        reference_sample = patient + "_on" if cohort == "Alban" else patient
        genotype = sorted(hla.loc[patient])
        group = group.loc[group.PEP_SEQ.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]{8,11}", na=False)]
        if group.empty:
            raise ValueError(f"No supported target peptides remained for a {cohort} profile.")
        binding = bind(group.PEP_SEQ, genotype, output)
        target_cols = ["PEP_SEQ", "GENE_NAME"]
        if cohort == "Alban":
            target_cols.append("WT.Peptide")
            group = group.assign(**{"WT.Peptide": group["WT.Peptide"].fillna("")})
        targets = group[target_cols].merge(binding, validate="many_to_one")
        targets = assign_rna(targets, target, rna.loc[target])
        targets = targets.drop(columns="WT.Peptide", errors="ignore")
        annotations = group.drop(columns=[c for c in ("patient", "HLAI", "WT.Peptide") if c in group])
        annotated.append(targets.merge(annotations, on=["PEP_SEQ", "GENE_NAME"]))
        ref = ref_pmhc(reference, braun_alleles or genotype)
        references.append(assign_rna(ref, reference_sample, rna.loc[reference_sample])
                          .assign(SAMPLE_NAME=target))
    return pd.concat(annotated, ignore_index=True), rna, pd.concat(references, ignore_index=True)


NCI_NUMERIC = ["TPM", "mut_Rank_Stab", "bestWTMatchOverlap_I", "DAI_NetStab",
               "TAP_score", "DAI_NetMHC", "mut_netchop_score_ct"]


def harmonized_targets(source):
    """Apply the historical Müller pMHC grouping and WT row matching."""
    rename = {"patient": "SAMPLE_NAME", "mutant_seq": "PEP_SEQ", "gene": "GENE_NAME",
              "mutant_best_alleles_netMHCpan": "HLA_MIN", "mutant_rank_netMHCpan": "HLA_MIN_RANK",
              "rnaseq_TPM": "TPM"}
    cols = [*rename, "dataset", "response_type", "seq_len", "wt_seq", "wt_best_alleles_netMHCpan",
            "protein_coord", "aa_wt", "aa_mutant", *NCI_NUMERIC[1:]]
    parts = []
    for chunk in pd.read_table(source / "Neopep_data_org.txt", usecols=cols,
                               dtype={"patient": str}, chunksize=100_000):
        relevant = (chunk.dataset.isin(["NCI", "TESLA"]) & chunk.response_type.ne("not_tested")
                    & chunk.seq_len.between(8, 11))
        parts.append(chunk.loc[relevant])
    data = pd.concat(parts, ignore_index=True).rename(columns=rename)
    data["TPM"] = np.log2(data.TPM.fillna(0) + 1)
    data["Ref_Pos_Alt"] = data.aa_wt + "_" + data.protein_coord.astype(int).astype(str) + "_" + data.aa_mutant
    hla = data.HLA_MIN
    data["HLA_MIN"] = "HLA-" + hla.str[:3] + ":" + hla.str[3:5]
    keys = ["SAMPLE_NAME", "dataset", "response_type", "PEP_SEQ", "HLA_MIN", "HLA_MIN_RANK",
            "wt_seq", "wt_best_alleles_netMHCpan"]
    combine = {"GENE_NAME": lambda values: ";".join(pd.unique(values)),
               "Ref_Pos_Alt": lambda values: ",".join(pd.unique(values))}
    targets = data.loc[data.HLA_MIN_RANK.lt(2)].groupby(keys, dropna=False, as_index=False).agg(
        {**combine, **dict.fromkeys(NCI_NUMERIC, "mean")})
    match = ["SAMPLE_NAME", "PEP_SEQ", "HLA_MIN", "GENE_NAME"]
    # The historical WT predictions were joined only by sample and the mutant antigen key.
    candidate_wt = data.merge(targets[match[:-1]].drop_duplicates(), on=match[:-1], how="inner")
    wt = candidate_wt.groupby([*keys, "TPM"], dropna=False, as_index=False).agg(
        {"GENE_NAME": combine["GENE_NAME"]})
    return targets.merge(wt[match], on=match, how="inner").assign(RNALIST_INDEX=lambda d: d.SAMPLE_NAME)


def harmonized_hla(folder):
    nci = pd.read_excel(folder / "NCI_HLA.xlsx", sheet_name="HLA-I alleles", skiprows=3,
                        dtype={"Patient": str})
    tesla = read(folder / "TESLA_hla.tsv")
    nci = nci.set_index("Patient")["This paper class I alleles"].map(alleles)
    tesla = tesla.set_index("Sample")[["A1", "A2", "B1", "B2", "C1", "C2"]].agg(",".join, axis=1).map(alleles)
    return pd.concat([nci, tesla])


def prepare_harmonized(source, reference, output):
    neos = harmonized_targets(source)
    hla = harmonized_hla(source)
    rna = pd.read_table(source / "NCI_TESLA_genename_nolog.tsv", index_col=0).T
    rna = rna.loc[:, ~rna.columns.duplicated()]
    references = [assign_rna(ref_pmhc(reference, hla.loc[sample]), sample, rna.loc[sample])
                  for sample in neos.SAMPLE_NAME.unique()]
    neos["R"] = neos.PEP_SEQ.map(recognition(neos.PEP_SEQ, source / "iedb.fasta", output))
    invalid_wt = neos.wt_seq.fillna("").str.contains("X")
    eligible = (~invalid_wt).groupby([neos.SAMPLE_NAME, neos.PEP_SEQ]).transform("any")
    neos.loc[~eligible, "R"] = np.nan
    return neos, rna, pd.concat(references, ignore_index=True)
