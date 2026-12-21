"""Build NCI and TESLA RNA and HLA inputs from the original per-library exports."""

import argparse
from pathlib import Path

import pandas as pd

from .braun_rna import GENE_MAP, run_tpm


def gene_tpm(values, annotation):
    return annotation.merge(values.rename("TPM"), on="ENSEMBL_ID").groupby("GENE_NAME").TPM.sum()


def build(source, output):
    fields = ["submitted_subject_id", "Assay Type", "Run"]
    nci = pd.read_csv(source / "NCI_SraRunTable.csv", usecols=fields, dtype={"submitted_subject_id": str})
    metadata = pd.read_table(source / "Neopep_data_org.txt", usecols=["dataset", "patient"], dtype={"patient": str})
    subjects = set(metadata.loc[metadata.dataset.eq("NCI"), "patient"])
    nci = nci.loc[nci["Assay Type"].eq("RNA-Seq") & nci.submitted_subject_id.isin(subjects)
                  & nci.Run.ne("SRR13444308")]
    tesla = pd.read_table(source / "TESLA_rna_metadata.tsv", usecols=["name", "patientId"])
    tesla["basename"] = tesla.name.str.split(".").str[0]
    tesla = tesla.loc[tesla.basename.str.endswith("1")]

    annotation = pd.read_table(GENE_MAP, usecols=["ENSEMBL_ID", "GENE_NAME"])
    nci_rna, tesla_rna, calls = {}, {}, []
    for sample, rows in nci.groupby("submitted_subject_id"):
        counts = [run_tpm(source / "NCI" / f"{run}_1" / "Aligned.out.reverse.txt") for run in rows.Run]
        nci_rna[sample] = gene_tpm(pd.concat(counts, axis=1).mean(axis=1), annotation)
    for row in tesla.itertuples(index=False):
        sample, basename = f"TESLA{row.patientId}", row.basename
        counts = source / "TESLA" / basename / "Aligned.out.reverse.txt"
        if not counts.is_file():
            counts = source / "TESLA" / f"{basename}.fq" / counts.name
        tesla_rna[sample] = gene_tpm(run_tpm(counts), annotation)
        calls.append(pd.read_table(source / "TESLA/optitype" / f"{basename[:-2]}_result.tsv")
                     .assign(Sample=sample))
    rna = pd.concat([pd.DataFrame(nci_rna).fillna(0), pd.DataFrame(tesla_rna).fillna(0)], axis=1)
    output.mkdir(parents=True, exist_ok=True)
    rna.to_csv(output / "NCI_TESLA_genename_nolog.tsv", sep="\t")
    pd.concat(calls, ignore_index=True).to_csv(output / "TESLA_hla.tsv", sep="\t", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.source, args.out)
