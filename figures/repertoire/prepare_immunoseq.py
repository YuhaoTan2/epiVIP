"""Prepare the published Riaz ImmunoSEQ exports for repertoire embedding."""

import argparse
from io import BytesIO
from pathlib import Path
import re
import tarfile

import pandas as pd


FIELDS = ["aminoAcid", "vMaxResolved", "frequencyCount (%)"]
ORPHAN_V_GENES = {str(i) for i in (1, 2, 9, *range(13, 20), 26, 27, 28, 30)}


def standardize_v_genes(frame):
    frame = frame.loc[frame.vMaxResolved.notna() & frame.vMaxResolved.ne("")].copy()
    genes = (frame.vMaxResolved.str.replace(r"TCRBV0?", "TRBV", regex=True)
             .str.split("/", n=1).str[0].str.split(",", n=1).str[0]
             .str.replace("-0", "-", regex=False))
    lacks_allele = ~genes.str.contains("*", regex=False)
    genes.loc[lacks_allele] += "*01"
    numbers = (genes.str.replace("TRBV", "", regex=False)
               .str.replace(r"\*.+", "", regex=True).str.replace(r"-.+", "", regex=True))
    orphan = numbers.isin(ORPHAN_V_GENES)
    genes.loc[orphan] = genes.loc[orphan].str.replace("-1", "", regex=False)
    has_hyphen = genes.str.contains("-", regex=False)
    # Preserve the original repertoire preparation's orphan/non-orphan rules.
    if (~orphan & has_hyphen).any():
        unfinished = ~orphan & ~has_hyphen
        genes.loc[unfinished] = genes.loc[unfinished].str.replace("*01", "-1*01", regex=False)
    return frame.assign(vMaxResolved=genes)


def prepare_clonotypes(frame, filename):
    amino = frame.aminoAcid
    valid = (amino.str.fullmatch(r"C[^*X]+[FV]", na=False)
             & amino.str.len().between(10, 24)
             & frame.vMaxResolved.ne("unresolved") & frame.vMaxResolved.notna())
    # R's original decreasing order preserves input order for tied frequencies.
    selected = frame.loc[valid, FIELDS].sort_values("frequencyCount (%)", ascending=False,
                                                    kind="stable").head(10000)
    selected = standardize_v_genes(selected).rename(columns={"frequencyCount (%)": "frequencyCount...."})
    selected["RANK"] = selected["frequencyCount...."].rank(method="average") / len(selected)
    selected["Info"] = filename
    return selected


def prepare(archive, output):
    output.mkdir(parents=True, exist_ok=True)
    seen = set()
    # The published tarball embeds absolute historical paths and macOS metadata.
    # Read only named repertoire TSVs and write their basenames into the output.
    with tarfile.open(archive, mode="r|gz") as bundle:
        for member in bundle:
            name = Path(member.name).name
            if not member.isfile() or not re.fullmatch(r"Pt\d+_(pre|on)\.tsv", name):
                continue
            if name in seen:
                raise ValueError(f"Duplicate repertoire member {name}.")
            seen.add(name)
            with bundle.extractfile(member) as stream:
                raw = pd.read_table(BytesIO(stream.read()), usecols=FIELDS)
            processed = prepare_clonotypes(raw, name)
            processed.to_csv(output / f"TestReal-{name}", sep="\t", index=False)
    if not seen:
        raise ValueError("The archive contains no Riaz pre/on repertoire TSVs.")
    print(f"Prepared {len(seen)} repertoire exports.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.archive, args.out)
