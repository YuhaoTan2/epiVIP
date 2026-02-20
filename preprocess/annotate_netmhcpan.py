import argparse

import pandas as pd

try:
    from preprocess.utils import netmhcpan_qc
except ModuleNotFoundError:
    # Allows direct execution: `python preprocess/annotate_netmhcpan.py`
    from utils import netmhcpan_qc


def parse_args():
    parser = argparse.ArgumentParser(description="Annotate peptides with netMHCpan binding columns.")
    parser.add_argument("--peptide-file", required=True, help="Peptide input file with PEP_SEQ.")
    parser.add_argument("--netmhcpan-file", required=True, help="netMHCpan output .xls file.")
    parser.add_argument("--output-file", required=True, help="Output file with HLA columns.")
    parser.add_argument("--multiple", action="store_true", help="Allow multiple HLA hits per peptide.")
    parser.add_argument("--require-binding", action="store_true", help="Filter by netMHCpan NB flag.")
    return parser.parse_args()


def main():
    args = parse_args()
    peptides = pd.read_table(args.peptide_file)
    if "PEP_SEQ" not in peptides.columns:
        raise ValueError("PEP_SEQ column is required in the peptide file.")

    annotated = netmhcpan_qc(
        peptides,
        args.netmhcpan_file,
        multiple=args.multiple,
        require_binding=args.require_binding,
    )

    annotated.to_csv(args.output_file, sep="\t", index=False)


if __name__ == "__main__":
    main()
