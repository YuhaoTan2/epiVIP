import argparse
import re
from pathlib import Path

import pandas as pd
from Bio import SeqIO


def parse_args():
    parser = argparse.ArgumentParser(description="Build reference peptides from a protein FASTA.")
    default_gene_list = Path(__file__).resolve().parents[1] / "data" / "reference" / "ref3_gene.txt"
    parser.add_argument(
        "--gene-list",
        default=str(default_gene_list),
        help="Text file with one gene symbol per line (default: data/reference/ref3_gene.txt).",
    )
    parser.add_argument("--fasta", required=True, help="Protein FASTA file.")
    parser.add_argument("--output-file", required=True, help="Output peptide table.")
    parser.add_argument("--min-length", type=int, default=8, help="Minimum peptide length.")
    parser.add_argument("--max-length", type=int, default=11, help="Maximum peptide length.")
    parser.add_argument("--flank-length", type=int, default=15, help="Flank length for START_FLANK/END_FLANK.")
    parser.add_argument(
        "--gene-field-regex",
        default=None,
        help="Optional custom regex to extract gene symbol from FASTA header.",
    )
    return parser.parse_args()


def extract_gene_name(description: str, custom_regex: str | None) -> str | None:
    patterns = []
    if custom_regex:
        patterns.append(custom_regex)
    # Ensembl headers commonly use gene_symbol:TP53
    patterns.append(r"gene_symbol:([^\s]+)")
    # UniProt headers commonly use GN=TP53
    patterns.append(r"\bGN=([^\s]+)")

    for regex in patterns:
        match = re.search(regex, description)
        if match:
            return match.group(1).strip()
    return None


def build_peptides(sequence: str, min_len: int, max_len: int, flank_len: int):
    peptides = []
    for length in range(min_len, max_len + 1):
        for start in range(0, len(sequence) - length + 1):
            pep = sequence[start : start + length]
            start_flank = sequence[max(0, start - flank_len) : start]
            end_flank = sequence[start + length : start + length + flank_len]
            start_flank = start_flank.rjust(flank_len, "-")
            end_flank = end_flank.ljust(flank_len, "-")
            peptides.append((pep, start_flank, end_flank))
    return peptides


def main():
    args = parse_args()
    gene_list = pd.read_table(args.gene_list, header=None)[0].astype(str).str.strip().tolist()
    gene_set = set(gene_list)
    print(f"Loaded {len(gene_set)} genes from {args.gene_list}")

    rows = []
    total_records = 0
    matched_records = 0
    missing_gene_name = 0
    for record in SeqIO.parse(args.fasta, "fasta"):
        total_records += 1
        gene_name = extract_gene_name(record.description, args.gene_field_regex)
        if not gene_name:
            missing_gene_name += 1
            continue
        if gene_name not in gene_set:
            continue
        matched_records += 1
        peptides = build_peptides(str(record.seq), args.min_length, args.max_length, args.flank_length)
        for pep, start_flank, end_flank in peptides:
            rows.append(
                {
                    "PEP_SEQ": pep,
                    "GENE_NAME": gene_name,
                    "START_FLANK": start_flank,
                    "END_FLANK": end_flank,
                }
            )

    df = pd.DataFrame(rows).drop_duplicates()
    print(
        f"FASTA records={total_records}, matched_genes={matched_records}, "
        f"missing_gene_symbol={missing_gene_name}, output_rows={df.shape[0]}"
    )
    if df.empty:
        raise ValueError(
            "No peptides generated. Check that FASTA headers contain gene symbols "
            "(e.g., gene_symbol:TP53 or GN=TP53) and overlap with --gene-list."
        )
    df.to_csv(args.output_file, sep="\t", index=False)


if __name__ == "__main__":
    main()
