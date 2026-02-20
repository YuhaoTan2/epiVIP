import argparse
from functools import reduce

import pandas as pd

try:
    from preprocess.utils import parse_netmhcpan
except ModuleNotFoundError:
    from utils import parse_netmhcpan


def parse_args():
    parser = argparse.ArgumentParser(
        description="Combine multiple netMHCpan xls files into one reusable reference matrix with HLA allele columns."
    )
    parser.add_argument("--peptide-file", required=True, help="Reference peptide file with columns PEP_SEQ and GENE_NAME.")
    parser.add_argument(
        "--netmhcpan-files",
        required=True,
        help="Comma-separated list of netMHCpan .xls files (e.g., generated for different HLA batches).",
    )
    parser.add_argument(
        "--output-file",
        required=True,
        help="Output TSV matrix with index PEP_SEQ_GENE_NAME and columns HLA-* alleles.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    peptide_df = pd.read_table(args.peptide_file)
    if "PEP_SEQ" not in peptide_df.columns or "GENE_NAME" not in peptide_df.columns:
        raise ValueError("peptide-file must contain PEP_SEQ and GENE_NAME columns.")

    peptide_gene = peptide_df[["PEP_SEQ", "GENE_NAME"]].drop_duplicates().copy()
    peptide_gene["PEP_SEQ"] = peptide_gene["PEP_SEQ"].astype(str)
    peptide_gene["GENE_NAME"] = peptide_gene["GENE_NAME"].astype(str)
    peptide_gene["GENE_NAME"] = peptide_gene.groupby("PEP_SEQ")["GENE_NAME"].transform(
        lambda x: ";".join(sorted(set(x)))
    )
    peptide_gene = peptide_gene.drop_duplicates()

    xls_files = [x.strip() for x in args.netmhcpan_files.split(",") if x.strip()]
    if not xls_files:
        raise ValueError("No netmhcpan files provided.")

    parsed = [parse_netmhcpan(fn, require_binding=False) for fn in xls_files]
    parsed = [df for df in parsed if not df.empty]
    if not parsed:
        raise ValueError("No valid netMHCpan rows parsed from provided files.")

    merged = reduce(lambda l, r: pd.merge(l, r, on="PEP_SEQ", how="outer"), parsed)
    merged = merged.loc[:, ~merged.columns.duplicated()]
    merged = pd.merge(peptide_gene, merged, on="PEP_SEQ", how="inner")
    merged["REF_ID"] = merged["PEP_SEQ"] + "_" + merged["GENE_NAME"]

    hla_cols = [c for c in merged.columns if str(c).startswith("HLA-")]
    if not hla_cols:
        raise ValueError("No HLA-* columns found after combining netMHCpan files.")

    out = merged[["REF_ID"] + hla_cols].copy()
    for col in hla_cols:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = out.drop_duplicates(subset=["REF_ID"]).set_index("REF_ID")
    out.to_csv(args.output_file, sep="\t")


if __name__ == "__main__":
    main()
