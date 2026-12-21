"""Run the released epiVIP checkpoints on a manifest of matched input profiles."""

import argparse
import csv
from pathlib import Path
import subprocess
import sys

REPOSITORY = Path(__file__).resolve().parents[2]
ROUTING = {"Tumor": "sample", "Normal": "sample", "PDX": "sample",
           "Cell_line": "cell_line", "CDX": "cell_line", "Perturbation": "cell_line"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = args.manifest.resolve(strict=True)
    with manifest.open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if not rows:
        raise ValueError("The scoring manifest contains no profiles")
    profiles = [entry["profile"] for entry in rows]
    if len(profiles) != len(set(profiles)) or any(Path(p).name != p or p in {"", ".", ".."} for p in profiles):
        raise ValueError("Each profile must be a unique filename stem")
    args.out.mkdir(parents=True, exist_ok=True)
    for row in rows:
        profile = row["profile"]
        if row["sample_type"] not in ROUTING:
            raise ValueError(f"Unsupported checkpoint routing for {profile}")
        result = args.out / f"{profile}.tsv"
        if result.exists():
            raise FileExistsError(result)
        command = [sys.executable, REPOSITORY / "application/epivip_predict.py", "--base-dir", REPOSITORY,
                   "--input-file", (manifest.parent / row["peptides"]).resolve(strict=True),
                   "--rna-matrix", (manifest.parent / row["rna_tpm"]).resolve(strict=True),
                   "--output-file", result, "--use-rna", "--sample-type", ROUTING[row["sample_type"]]]
        if row.get("reference"):
            command.extend(["--reference-file", (manifest.parent / row["reference"]).resolve(strict=True)])
        else:
            command.append("--skip-reference-normalization")
        subprocess.run(command, cwd=REPOSITORY, check=True)


if __name__ == "__main__":
    main()
