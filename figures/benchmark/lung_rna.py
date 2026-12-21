"""Convert the lung study's gene quantifications into the original benchmark TPM matrix."""

import argparse
from pathlib import Path

import pandas as pd

ANNOTATION = Path(__file__).with_name("ensembl_gene_symbols.tsv.gz")


def prepare(quantifications, output):
    source = pd.read_table(quantifications, usecols=lambda name: name == "ENSEMBL_ID" or name.startswith("TPM"))
    samples = source.columns.drop("ENSEMBL_ID")
    if samples.empty:
        raise ValueError("Expected the study's All_Samples_Quantifications.txt with TPM columns.")
    source["ENSEMBL_ID"] = source.ENSEMBL_ID.str.split(".").str[0]
    tpm = source.groupby("ENSEMBL_ID", as_index=False)[samples].sum()
    mapping = pd.read_table(ANNOTATION, usecols=["ENSEMBL_ID", "GENE_NAME"])
    tpm = mapping.merge(tpm, on="ENSEMBL_ID", how="right")
    matrix = tpm.groupby("GENE_NAME")[samples].sum().T
    names = []
    for column in matrix.index:
        patient, region, fraction = column[4:].split("-")[:3]
        fraction = "04_05" if fraction == "45" else fraction
        names.append(f"lung_{patient}-{region}_{fraction}")
    matrix.index = names
    matrix.to_csv(output, sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quantifications", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.quantifications, args.output)
