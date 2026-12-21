"""Build Figure 6 candidate inputs from pVACseq results and original clonality data."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from .study_data import COHORTS, SU2C_WORKBOOK, clinical_data, expression_data

PVAC_FOLDERS = {"Liu": "pvacseq_ba", "SU2C": "pvacseq_ba", "Riaz": "pre_vacseq_ba"}
LIU_MAF = "all_muts_12_1_2020_ref_alt_counts_added.maf"
RIAZ_PYCLONE = "bms038_analysis/data/pyclone/pre"
VARIANT_COLUMNS = ["Chromosome", "Start_position", "End_position", "Reference_Allele",
                   "Tumor_Seq_Allele1", "Tumor_Seq_Allele2"]
RESULT_COLUMNS = ["SAMPLE_NAME", "RNALIST_INDEX", "GENE_NAME", "PEP_SEQ", "HLA_MIN", "HLA_MIN_RANK",
                  "HGVSp_Short", "TPM"]
CLONALITY = {"Liu": "ccf_hat", "SU2C": "CCF_hat_cluster", "Riaz": "CI95"}
MUTANT = "MT Epitope Seq"
WILDTYPE = "WT Epitope Seq"
PHENOTYPE = "Best MT Percentile"


def variant_keys(sample, chromosome, coordinate, reference, alternate):
    fields = (sample, chromosome, coordinate, reference, alternate)
    key = fields[0].astype(str)
    for field in fields[1:]:
        key = key.str.cat(field.astype(str), sep="_")
    return key


def alternate_alleles(frame):
    """Use both original ALT alleles, sorted, as in the Liu MAF conversion."""
    return [",".join(sorted({first, second} - {ref})) or "."
            for ref, first, second in frame[["Reference_Allele", "Tumor_Seq_Allele1",
                                            "Tumor_Seq_Allele2"]].itertuples(index=False, name=None)]


def liu_variant_rows(directory, patients):
    fields = ["Variant_Classification", "Patient", "Hugo_Symbol", "ccf_hat", *VARIANT_COLUMNS]
    path = directory / LIU_MAF
    if not path.is_file():
        path = directory / "schadendorf-pd1-master/data/addData" / LIU_MAF
    frame = pd.read_table(path, usecols=fields, dtype={"Chromosome": str})
    frame = frame.loc[frame.Variant_Classification.eq("Missense_Mutation") & frame.Patient.isin(patients)].copy()
    frame["Alternate"] = alternate_alleles(frame)
    return frame


def liu_mutations(directory, patients):
    frame = liu_variant_rows(directory, patients)
    frame["VariantID"] = variant_keys(frame.Patient, frame.Chromosome, frame.End_position,
                                     frame.Reference_Allele, frame.Alternate)
    start_keys = variant_keys(frame.Patient, frame.Chromosome, frame.Start_position,
                              frame.Reference_Allele, frame.Alternate)
    genes = pd.DataFrame({"VariantID": start_keys, "Gene Name": frame.Hugo_Symbol}).drop_duplicates()
    return frame[["Patient", "VariantID", "ccf_hat"]].drop_duplicates(), genes


def _filter_su2c_sheet(sheet, patient_column, patients, wanted):
    cells = sheet.values
    header = list(next(cells))
    patient_index = header.index(patient_column)
    select = [header.index(column) for column in wanted]
    if "Variant_Classification" in header:
        variant_index = header.index("Variant_Classification")
        eligible = (row for row in cells
                    if row[patient_index] in patients and row[variant_index] == "Missense_Mutation")
    else:
        eligible = (row for row in cells if row[patient_index] in patients)
    return pd.DataFrame.from_records(
        ([row[i] for i in select] for row in eligible), columns=wanted)


def su2c_variant_rows(directory, patients):
    patients = set(patients)
    workbook = load_workbook(directory / SU2C_WORKBOOK, read_only=True, data_only=True)
    try:
        absolute = _filter_su2c_sheet(
            workbook["Table_S2_Absolute_Maf"], "Tumor_Sample_Barcode", patients,
            [*VARIANT_COLUMNS, "Tumor_Sample_Barcode"],
        )
        phylogic = _filter_su2c_sheet(
            workbook["Table_S3_Phylogic_Maf"], "tumor_id", patients,
            [*VARIANT_COLUMNS, "tumor_id", "CCF_hat"],
        ).rename(columns={"tumor_id": "Tumor_Sample_Barcode", "CCF_hat": "CCF_hat_cluster"})
    finally:
        workbook.close()
    return absolute.merge(phylogic, on=[*VARIANT_COLUMNS, "Tumor_Sample_Barcode"])


def su2c_mutations(directory, patients):
    frame = su2c_variant_rows(directory, patients)
    alternate = pd.Series(alternate_alleles(frame), index=frame.index)
    if not alternate.str.fullmatch("[ACGT]+").all():
        raise ValueError("Unexpected SU2C alternate alleles in matched missense calls.")
    frame["VariantID"] = variant_keys(frame.Tumor_Sample_Barcode, frame.Chromosome, frame.End_position,
                                     frame.Reference_Allele, alternate)
    return frame[["Tumor_Sample_Barcode", "VariantID", "CCF_hat_cluster"]].rename(
        columns={"Tumor_Sample_Barcode": "Patient"}).drop_duplicates(), None


def riaz_mutations(directory, patients):
    parts = []
    for path in sorted((directory / RIAZ_PYCLONE).glob("*.tsv")):
        patient = path.name.split("_")[0]
        if patient not in patients:
            continue
        frame = pd.read_table(path, usecols=["mutation_id.1", "CI95"])
        ids = frame["mutation_id.1"].str.split(":").str[2].str[3:]
        parts.append(pd.DataFrame({"Patient": patient, "VariantID": patient + "_" + ids, "CI95": frame.CI95}))
    if not parts:
        raise ValueError("No pretreatment Riaz PyClone exports match the source pVACseq reports.")
    return pd.concat(parts, ignore_index=True).drop_duplicates(), None


def read_pvac_report(path, sample, genes):
    variant = ["Chromosome", "Stop", "Reference", "Variant"]
    match = ["Protein Position", "Mutation", "HLA Allele", MUTANT, WILDTYPE, PHENOTYPE]
    read_cols = variant + match if genes is not None else [*variant, *match, "Gene Name"]
    raw = pd.read_table(path, usecols=read_cols, dtype={"Chromosome": str, "Protein Position": str,
                                                       "Gene Name": str}, na_values="NA")
    raw["VariantID"] = variant_keys(pd.Series(sample, index=raw.index), raw.Chromosome, raw.Stop,
                                   raw.Reference, raw.Variant)
    raw = raw.loc[raw["Protein Position"].notna() & ~raw["Protein Position"].str.contains("-", na=False)].copy()
    mutation = raw.Mutation.str.split("/")
    raw["HGVSp_Short"] = "p." + mutation.str[0] + raw["Protein Position"] + mutation.str[1]
    columns = ["VariantID", "HGVSp_Short", "HLA Allele", MUTANT, WILDTYPE, PHENOTYPE]
    if genes is not None:
        raw = raw[columns].drop_duplicates().merge(genes, on="VariantID", how="left")
    else:
        raw = raw[[*columns, "Gene Name"]]
    grouped = ["VariantID", "HGVSp_Short", MUTANT, WILDTYPE, "Gene Name"]
    raw = raw.dropna(subset=[*grouped, PHENOTYPE])
    best_index = raw.groupby(grouped)[PHENOTYPE].idxmin()
    best = raw.loc[best_index].rename(
        columns={"Gene Name": "GENE_NAME", "HLA Allele": "HLA_MIN", MUTANT: "PEP_SEQ",
                 WILDTYPE: "Wildtype peptide", PHENOTYPE: "HLA_MIN_RANK"})
    best["HLA_MIN"] = best.HLA_MIN.str.replace("*", "", regex=False)
    return best.groupby(["VariantID", "PEP_SEQ", "HLA_MIN_RANK", "HLA_MIN"], as_index=False).agg(
        {"Wildtype peptide": lambda x: ",".join(x.unique()),
         "GENE_NAME": lambda x: ";".join(x.unique()),
         "HGVSp_Short": lambda x: ",".join(x.unique())})


def bind_annotated_candidates(peptides, variants, rna, sample):
    # Historical TPM was summed by peptide over every reported variant, including nonbinders.
    sources = peptides[["PEP_SEQ", "GENE_NAME"]].assign(
        GENE_NAME=lambda table: table.GENE_NAME.str.split(";")).explode("GENE_NAME")
    sources = sources.merge(rna.rename("raw_tpm"), left_on="GENE_NAME", right_index=True, how="left")
    tpm = np.log2(sources.groupby("PEP_SEQ").raw_tpm.sum() + 1)
    peptide_scores = peptides[["GENE_NAME", "PEP_SEQ", "HLA_MIN", "HLA_MIN_RANK"]].assign(
        TPM=lambda frame: frame.PEP_SEQ.map(tpm)).drop_duplicates()
    # pVACseq annotations were rejoined by peptide in the original notebook.
    annotations = peptides[["VariantID", "HGVSp_Short", "PEP_SEQ", "Wildtype peptide"]]
    bound = peptide_scores.loc[peptide_scores.HLA_MIN_RANK.lt(2)]
    return (bound.merge(annotations, on="PEP_SEQ").merge(variants.drop(columns="Patient"), on="VariantID")
            .drop_duplicates().assign(SAMPLE_NAME=sample, RNALIST_INDEX=sample))


def build_cohort(directory, cohort, output):
    from .analyses import COUNTS
    from .target_data import BOUND_EXPORTS

    target = output / BOUND_EXPORTS[cohort]
    if target.exists():
        raise FileExistsError(target)
    clinical = clinical_data(directory, cohort)
    folder = directory / PVAC_FOLDERS[cohort]
    files = sorted(folder.glob("*/MHC_Class_I/*.all_epitopes.tsv"))
    reports = {path.name.removesuffix(".all_epitopes.tsv"): path for path in files}
    samples = sorted(set(clinical.Sample).intersection(reports))
    if not samples:
        raise FileNotFoundError(f"No {cohort} pVACseq all-epitopes reports at {folder}.")
    loaders = {"Liu": liu_mutations, "SU2C": su2c_mutations, "Riaz": riaz_mutations}
    variants, genes = loaders[cohort](directory, samples)
    rna = expression_data(directory, cohort, samples, collapse=False)
    parts = []
    for sample in samples:
        if sample not in rna.columns:
            continue
        mutations = variants.loc[variants.Patient.eq(sample)]
        sample_genes = None if genes is None else genes.loc[genes.VariantID.str.startswith(sample + "_")]
        peptides = read_pvac_report(reports[sample], sample, sample_genes)
        parts.append(bind_annotated_candidates(peptides, mutations, rna[sample], sample))
    if not parts:
        raise ValueError(f"No {cohort} candidates matched RNA and clonality inputs.")
    candidates = pd.concat(parts, ignore_index=True)
    observed = candidates.SAMPLE_NAME.nunique()
    if observed != COUNTS[cohort]:
        raise ValueError(f"Expected {COUNTS[cohort]} {cohort} profiles with annotated bound candidates, found {observed}.")
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="icb-candidates-", dir=output) as work:
        path = Path(work) / target.name
        candidates[[*RESULT_COLUMNS, CLONALITY[cohort]]].to_csv(path, sep="\t", index=False)
        target.hardlink_to(path)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Study input root containing icb/{Liu,SU2C,Riaz}.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for candidate tables, organized by cohort.")
    parser.add_argument("--cohort", choices=COHORTS, action="append", help="Select cohorts. Defaults to all.")
    args = parser.parse_args()
    for cohort in args.cohort or COHORTS:
        build_cohort(args.source / "icb" / cohort, cohort, args.output / cohort)


if __name__ == "__main__":
    main()
