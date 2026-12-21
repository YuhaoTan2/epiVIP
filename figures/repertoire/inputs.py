"""Recover the original repertoire cohorts and run the GIANA sequence embedding."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits

from figures.checkpoint_blockade.study_data import riaz_expression

CLONE_FIELDS = {"aminoAcid": "CDR3AA", "vMaxResolved": "TRBV", "frequencyCount....": "FREQ"}
KEY = ["CDR3AA", "TRBV"]
COORDS = ["tSNE1", "tSNE2"]


def load_condition(folder, condition, study):
    hla = pd.read_table(study / "optitype/hlatype.tsv", index_col=0)["HLA"]
    rna = riaz_expression(study, "Pre" if condition == "pre" else "On")
    # The historical table uses the first RNA profile under a duplicated patient label.
    rna = rna.loc[:, ~rna.columns.duplicated()]
    prefix, suffix = "TestReal-", f"_{condition}.tsv"
    files = {path.name.removeprefix(prefix).removesuffix(suffix): path
             for path in (folder / "Immunoseq").glob(f"{prefix}*{suffix}")}
    patients = sorted(set(files) & set(hla.index) & set(rna.columns))
    if not patients:
        raise ValueError("No original ImmunoSEQ, HLA and RNA profiles matched.")
    roster = pd.DataFrame({
        "Patient": patients,
        "HLA": hla.loc[patients].str.split(",").map(lambda parts: ";".join(part.strip() for part in parts)).to_numpy(),
        "PSME4": rna.loc["PSME4", patients].to_numpy(),
    })
    rows = []
    for patient in patients:
        row = pd.read_table(files[patient], usecols=list(CLONE_FIELDS)).rename(columns=CLONE_FIELDS)
        for column in KEY:
            row[column] = row[column].astype(str).str.strip()
        row["FREQ"] = pd.to_numeric(row.FREQ).fillna(0)
        rows.append(row.loc[row.CDR3AA.ne("") & row.TRBV.ne("")].assign(Patient=patient))
    clones = pd.concat(rows, ignore_index=True)
    mode = clones.CDR3AA.str.len().mode().iat[0]
    if mode != 15:
        raise ValueError(f"Expected a modal CDR3 length of 15 residues, found {mode}.")
    clones = clones.loc[clones.CDR3AA.str.len().eq(mode), [*KEY, "Patient", "FREQ"]]
    return roster, clones


def embed(clones, giana, scratch_parent=None):
    python = os.environ.get("EPIVIP_GIANA_PYTHON", sys.executable)
    with TemporaryDirectory(prefix="epivip-giana-", dir=scratch_parent) as scratch:
        folder = Path(scratch)
        source = folder / "clonotypes.tsv"
        clones.to_csv(source, sep="\t", index=False, header=False)
        subprocess.run([python, str(giana), "-f", str(source), "-o", str(folder) + "/",
                        "-M", "-b"], cwd=folder, check=True)
        matrices = list(folder.glob("*_EncodingMatrix.txt"))
        if len(matrices) != 1:
            raise ValueError("GIANA did not generate the expected encoding matrix.")
        coded = pd.read_csv(matrices[0], sep=r"\s+", header=None)
    vectors = coded.iloc[:, 4:].to_numpy(dtype=float)
    meta = coded.iloc[:, :2].set_axis(KEY, axis=1)
    if vectors.shape[1] != 96 or not np.isfinite(vectors).all() or meta.duplicated(KEY).any():
        raise ValueError("GIANA returned unexpected or non-finite sequence encodings.")
    with threadpool_limits(limits=1):
        coords = TSNE(n_components=2, init="random", random_state=42,
                      perplexity=min(30, max(2, (len(vectors) - 1) // 3))).fit_transform(vectors)
    return meta.assign(**dict(zip(COORDS, coords.T)))


def giana_command():
    value = os.environ.get("EPIVIP_GIANA")
    if not value or not Path(value).is_file():
        raise ValueError("Set EPIVIP_GIANA to GIANA4.py from the pinned GIANA checkout.")
    return Path(value).resolve()
