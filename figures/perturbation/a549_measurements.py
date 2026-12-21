"""Recover the six A549 replicate measurements and binding assignments from FragPipe."""

import argparse
from pathlib import Path
import subprocess

import pandas as pd

from figures.benchmark.comparators import executable, run_logged

FILES = (
    ("Seq4911_QE2.raw", "A549_CTRL", 0),
    ("Seq4912_QE2.raw", "A549_CTRL", 1),
    ("Seq4913_QE2.raw", "A549_CTRL", 2),
    ("Seq4915_QE2.raw", "A549_PSME4KD", 3),
    ("Seq4916_QE2.raw", "A549_PSME4KD", 4),
    ("Seq4918_QE2.raw", "A549_PSME4KD", 5),
)
INTENSITY = [f"{group}_{replicate} Intensity" for _, group, replicate in FILES]
HLA = ("HLA-A25:01", "HLA-A30:01", "HLA-B18:01", "HLA-B44:03", "HLA-C12:03")


def run_fragpipe(raw, fasta, work, threads, ram):
    workflow = Path(__file__).with_name("a549_fragpipe.workflow")
    paths = [(raw / filename, group, replicate) for filename, group, replicate in FILES]
    for path in [fasta, *(path for path, _, _ in paths)]:
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path.name}")
    configuration = work / "a549.workflow"
    configuration.write_text(workflow.read_text() + f"database.db-path={fasta}\n")
    manifest = work / "a549.fp-manifest"
    manifest.write_text("".join(f"{path}\t{group}\t{replicate}\tDDA\n" for path, group, replicate in paths))
    results = work / "fragpipe"
    subprocess.run([
        executable("EPIVIP_FRAGPIPE", "fragpipe"), "--headless", "--workflow", str(configuration),
        "--manifest", str(manifest), "--workdir", str(results), "--threads", str(threads), "--ram", str(ram),
    ], check=True)
    return results / "combined_peptide.tsv"


def prepare(combined, work, out):
    columns = ["Peptide Sequence", "Protein", *INTENSITY]
    data = pd.read_table(combined, usecols=columns).rename(columns={"Peptide Sequence": "PEP_SEQ"})
    eligible = data.PEP_SEQ.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]{8,11}", na=False)
    peptides = work / "a549_peptides.txt"
    ranks = work / "a549_netmhcpan.xls"
    peptides.write_text("\n".join(sorted(data.loc[eligible, "PEP_SEQ"].unique())) + "\n")
    run_logged([executable("EPIVIP_NETMHCPAN", "netMHCpan"), "-p", str(peptides), "-a", ",".join(HLA),
                "-xls", "-xlsfile", str(ranks)], work / "a549_netmhcpan.log")
    binding = pd.read_table(ranks, header=[0, 1])
    scores = pd.DataFrame({label[0]: binding.iloc[:, i + 3]
                           for i, label in enumerate(binding.columns) if label[1] == "core"})
    if set(scores) != set(HLA):
        raise ValueError("NetMHCpan output did not contain the A549 study alleles.")
    mhc = pd.DataFrame({"PEP_SEQ": binding.iloc[:, 1], "HLA_MIN": scores.idxmin(axis=1),
                        "HLA_MIN_RANK": scores.min(axis=1)})
    mhc = mhc.loc[mhc.HLA_MIN_RANK.lt(2)]
    measured = data.loc[~data.Protein.str.startswith("contam_", na=False), ["PEP_SEQ", *INTENSITY]]
    merged = mhc.merge(measured, on="PEP_SEQ", validate="one_to_one")
    if len(merged) != 3266:
        raise ValueError(f"Expected 3,266 original A549 replicate measurements, found {len(merged)}.")
    out.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out, sep="\t", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--raw", type=Path, help="Directory containing the six study RAW files")
    start.add_argument("--combined-peptide", type=Path, help="Start from the original FragPipe combined_peptide.tsv")
    parser.add_argument("--search-fasta", type=Path)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--ram", type=int, default=96, help="FragPipe memory in GB")
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if args.raw and not args.search_fasta:
        parser.error("--raw requires the original --search-fasta")
    combined = args.combined_peptide
    if args.raw:
        combined = run_fragpipe(args.raw.resolve(), args.search_fasta.resolve(), work, args.threads, args.ram)
    prepare(combined, work, args.out)


if __name__ == "__main__":
    main()
