import argparse
import shutil
import subprocess
import tempfile
from pathlib import Path

import pandas as pd


def parse_args():
    parser = argparse.ArgumentParser(description="Run netMHCpan for a peptide list.")
    parser.add_argument("--netmhcpan-bin", required=True, help="Path to the netMHCpan executable.")
    parser.add_argument("--peptide-file", required=True, help="Input peptide table.")
    parser.add_argument("--output-file", required=True, help="Output .xls file path.")
    parser.add_argument("--hla", required=True, help="Comma-separated HLA alleles (e.g., HLA-A02:01,HLA-B07:02).")
    parser.add_argument("--peptide-column", default="PEP_SEQ", help="Column name for peptide sequences.")
    parser.add_argument("--lengths", default="8,9,10,11", help="Comma-separated peptide lengths.")
    parser.add_argument(
        "--input-type",
        default="peptide",
        choices=["peptide", "fasta"],
        help="Input mode for netMHCpan. Use 'peptide' for one peptide per line; 'fasta' for FASTA records.",
    )
    parser.add_argument("--keep-tmp", action="store_true", help="Keep temporary input files for debugging.")
    parser.add_argument("--extra-args", default="", help="Extra arguments to pass to netMHCpan.")
    return parser.parse_args()


def main():
    args = parse_args()
    peptides = pd.read_table(args.peptide_file)
    if args.peptide_column not in peptides.columns:
        raise ValueError(f"Missing peptide column: {args.peptide_column}")

    tmp_dir = Path(tempfile.mkdtemp(prefix="netmhcpan_input_"))
    try:
        tmp_path = tmp_dir / "peptides.txt"
        peptides[args.peptide_column].dropna().astype(str).to_csv(tmp_path, index=False, header=False)

        cmd = [
            args.netmhcpan_bin,
            "-a",
            args.hla,
            "-l",
            args.lengths,
            "-f",
            str(tmp_path),
            "-xls",
            "-xlsfile",
            str(Path(args.output_file).resolve()),
        ]
        if args.input_type == "peptide":
            cmd.append("-p")
        if args.extra_args:
            cmd.extend(args.extra_args.split())

        subprocess.run(cmd, check=True)
    finally:
        if args.keep_tmp:
            print(f"# Kept temporary directory: {tmp_dir}")
        else:
            shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
