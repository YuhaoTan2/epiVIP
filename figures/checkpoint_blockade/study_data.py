"""Read the clinical and expression measurements used by the three ICB cohorts."""

import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

COHORTS = ("Liu", "SU2C", "Riaz")
LIU_CLINICAL = "41591_2019_654_MOESM4_ESM.xlsx"
LIU_GENOMIC = "41591_2019_654_MOESM2_ESM.xlsx"
SU2C_WORKBOOK = "41588_2023_1355_MOESM3_ESM.xlsx"
RIAZ_CLINICAL = "1-s2.0-S0092867417311224-mmc2.xlsx"
SU2C_SAMPLE = "Harmonized_SU2C_WES_Tumor_Sample_ID_v2"


def clinical_data(directory: Path, cohort: str):
    if cohort == "Liu":
        frame = pd.read_excel(directory / LIU_CLINICAL, sheet_name="Supplemental Table 1", skiprows=2)
        frame = frame.rename(columns={"Unnamed: 0": "Sample", "dead": "Status", "OS": "Days",
                                      "total_muts": "Mutation_Load", "BR": "Response"})
    elif cohort == "SU2C":
        source = directory / SU2C_WORKBOOK
        frame = pd.read_excel(source, sheet_name="Table_S1_Clinical_Annotations", skiprows=2)
        frame = frame.rename(columns={SU2C_SAMPLE: "Sample", "Harmonized_OS_Event": "Status",
                                      "Harmonized_OS_Days": "Days", "Harmonized_Confirmed_BOR": "Response"})
        tmb = pd.read_excel(source, sheet_name="Table_S5_Mutation_Burden",
                            usecols=[SU2C_SAMPLE, "TMB"]).rename(
                                columns={SU2C_SAMPLE: "Sample", "TMB": "Mutation_Load"})
        frame = frame.dropna(subset=["Sample", "Days", "Status", "Response"]).merge(
            tmb.dropna(subset="Sample"), on="Sample", how="left", validate="one_to_one")
    elif cohort == "Riaz":
        frame = pd.read_excel(directory / RIAZ_CLINICAL, skiprows=2)
        frame = frame.rename(columns={"Patient": "Sample", "Dead/Alive\n(Dead = True)": "Status",
                                      "Time to Death\n(weeks)": "Weeks", "Mutation Load": "Mutation_Load"})
        frame["Days"] = frame["Weeks"] * 7
    else:
        raise ValueError(f"Unrecognized ICB cohort {cohort}")
    response = {"PR": "Response", "CR": "Response", "SD": "No response", "PD": "No response"}
    frame["Response_binarized"] = frame["Response"].map(response)
    frame["Months"] = frame["Days"] / (365 / 12)
    frame["Mutation_Load_Log"] = np.log10(frame["Mutation_Load"] + 1)
    frame = frame.dropna(subset=["Sample", "Response_binarized"])
    return frame[["Sample", "Response_binarized", "Status", "Months", "Mutation_Load_Log"]]



def riaz_expression(directory, phase="Pre"):
    """Reconstruct the original Riaz transcriptome matrix from the GEO downloads."""
    annotation = pd.read_table(directory / "Human.GRCh38.p13.annot.tsv.gz",
                               usecols=["GeneID", "Symbol"]).set_index("GeneID")["Symbol"]
    metadata = {}
    with gzip.open(directory / "GSE91061_series_matrix.txt.gz", mode="rt") as stream:
        for line in stream:
            key, *values = line.rstrip("\r\n").split("\t")
            if key in {"!Sample_title", "!Sample_geo_accession"}:
                metadata[key] = [value.strip('"') for value in values]
            if len(metadata) == 2:
                break
    samples = {}
    for geo, title in zip(metadata["!Sample_geo_accession"], metadata["!Sample_title"]):
        patient, visit, *_ = title.split("_")
        if visit == phase:
            samples[geo] = patient
    filename = directory / "GSE91061_norm_counts_TPM_GRCh38.p13_NCBI.tsv.gz"
    if not filename.is_file():
        filename = filename.with_suffix("")
    tpm = pd.read_table(filename, index_col=0)
    tpm = tpm.loc[:, list(samples)].rename(columns=samples)
    tpm.index = tpm.index.map(annotation)
    return tpm.groupby(level=0).sum()


def expression_data(directory, cohort, samples, *, collapse=True):
    if cohort == "Liu":
        raw = pd.read_table(directory / "TPM.txt", index_col=0).T
    elif cohort == "Riaz":
        raw = riaz_expression(directory)
    else:
        # Stream the large supplementary workbook and retain only matched patients.
        book = load_workbook(directory / SU2C_WORKBOOK, read_only=True, data_only=True)
        try:
            rows = book["Table_S13_RNA_TPM"].values
            next(rows)
            next(rows)
            header = next(rows)
            if header[:2] != ("Name", "Description"):
                raise ValueError("Unexpected Table_S13_RNA_TPM header.")
            indices = [i for i, label in enumerate(header) if label in samples]
            selected = [header[i] for i in indices]
            if not selected:
                raise ValueError("No requested samples in Table_S13_RNA_TPM.")
            genes, values = [], []
            for row in rows:
                if row[1] is not None and str(row[1]).strip():
                    genes.append(row[1])
                    values.append([row[i] or 0.0 for i in indices])
            dtype = np.float32 if collapse else np.float64
            raw = pd.DataFrame(np.asarray(values, dtype=dtype), index=genes, columns=selected)
        finally:
            book.close()
    raw = raw.loc[raw.index.notna(), raw.columns.intersection(samples, sort=False)]
    raw.index = raw.index.astype(str).str.strip()
    raw = raw.loc[raw.index != ""].apply(pd.to_numeric, errors="coerce").fillna(0)
    return raw.groupby(level=0, sort=False).median() if collapse else raw


def presentation_annotations(directory, cohort, samples):
    if cohort == "Liu":
        genes = ["HLA-A", "HLA-B", "HLA-C", "B2M"]
        cna = pd.read_excel(directory / LIU_GENOMIC, sheet_name="Gene CNAs", skiprows=4,
                            usecols=lambda col: col == "Gene" or col in samples, index_col="Gene")
        cna = cna.loc[genes, samples].T
        if cna.isna().any().any():
            raise ValueError("Missing Liu HLA or B2M copy-number annotation.")
        return pd.DataFrame({"B2M_LOH": cna["B2M"].eq("LOH").astype(int),
                             "HLA_gene_LOH": cna[genes[:3]].eq("LOH").any(axis=1).astype(int)})
    if cohort == "SU2C":
        columns = ["B2M_altered", "HLA_LOH_present"]
        annotations = pd.read_excel(directory / SU2C_WORKBOOK, sheet_name="Table_S10_Antigen_Presentation",
                                    usecols=[SU2C_SAMPLE, *columns]).dropna(subset=SU2C_SAMPLE)
        return annotations.set_index(SU2C_SAMPLE, verify_integrity=True).loc[samples, columns]
    return pd.DataFrame(index=samples)
