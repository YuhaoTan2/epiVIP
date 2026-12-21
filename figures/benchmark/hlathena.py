"""Run the pinned HLAthena predictor and native MSiCE rank calibration."""

from io import StringIO
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
from urllib.parse import urlencode
from urllib.request import urlopen
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from .comparators import configured_path, executable, run_logged


MODEL_URL = "https://storage.googleapis.com/msmodels/"
CLEAVAGE_COLUMNS = ["pep", "ctex_up", "ctex_dn"]
PROTEIN_PREFIX = "models_panpan/models_pan_pan_CV/"


def download(key, target):
    if target.is_file() and target.stat().st_size > 0:
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=target.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream, urlopen(MODEL_URL + key) as source:
            while chunk := source.read(1024 * 1024):
                stream.write(chunk)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def stage_weights(work, lookup, groups):
    models, pan = work / "models", work / "models_panpan"
    models.mkdir(exist_ok=True)
    pan.mkdir(exist_ok=True)
    needs_pan = False
    for allele, group in groups:
        sizes = sorted(set(group.length))
        specific = [length for length in sizes if lookup.get((allele, length), False)]
        fallback = sorted(set(sizes) - set(specific))
        if specific:
            archive = models / f"{allele}.tar.gz"
            download(archive.name, archive)
            marker = models / f".extracted_{allele}"
            if not marker.exists():
                with tarfile.open(archive) as weights:
                    for member in weights:
                        location = Path(member.name)
                        if member.isfile() and not location.is_absolute() and ".." not in location.parts:
                            target = models / location
                            target.parent.mkdir(parents=True, exist_ok=True)
                            with weights.extractfile(member) as source:
                                target.write_bytes(source.read())
                marker.touch()
            for length in specific:
                name = f"models_linear/models_linear_{length}_{allele}_slim.RDS"
                download(name, models / name)
            name = f"ecdf/ecdf_panpan_{allele}_nmhc_mhcflurry.RDS"
            download(name, models / name)
        if fallback:
            needs_pan = True
            for length in fallback:
                name = f"models_linear_pan_pan/models_linear_{length}_{allele[0]}_slim.RDS"
                download(f"models_panpan/{name}", pan / name)
            name = f"ecdf/ecdf_panpan_{allele}.RDS"
            download(f"models_panpan/{name}", pan / name)
    if needs_pan:
        listing = work / "pan_model_objects.xml"
        download("?" + urlencode({"prefix": PROTEIN_PREFIX}), listing)
        root = ET.parse(listing).getroot()
        if root.findtext("{*}IsTruncated") != "false":
            raise ValueError("Incomplete official HLAthena pan-model listing.")
        for entry in root.findall("{*}Contents"):
            key = entry.findtext("{*}Key")
            if key.startswith(PROTEIN_PREFIX) and not key.endswith("/"):
                download(key, pan / key.removeprefix("models_panpan/"))
    return models, pan


def cleavage_scores(contexts, work, run):
    contexts = contexts.copy()
    unique = contexts[CLEAVAGE_COLUMNS].drop_duplicates().reset_index(drop=True)
    unique.insert(0, "context_id", [f"c{i}" for i in unique.index])
    batches = []
    for start in range(0, len(unique), 1000):
        batch = work / f"cleavage_{start:05d}"
        batch.mkdir(exist_ok=True)
        source, features, target = (batch / name for name in ("contexts.tsv", "features.tsv", "cleavage.tsv"))
        chunk = unique.iloc[start:start + 1000]
        chunk.to_csv(source, sep="\t", index=False)
        run(["Rscript", "/clevnn/featurize/featurize_clevnn.R", "--infile", str(source),
             "--peptide_col_name", "pep", "--output", str(features)], batch / "features.log")
        run(["python", "/clevnn/pred/clevnn_pred.py", "--input_file", str(features),
             "--output_file", str(target), "--features_file", "/clevnn/pred/features_375.txt",
             "--model_file", "/clevnn/pred/model_double20_drop0.2_features_375.txt_e10_bs10000_nh150.h5"],
            batch / "prediction.log")
        scores = pd.read_table(target)
        if (len(scores) != len(chunk) or set(scores.context_id) != set(chunk.context_id)
                or not scores.clevnn.between(0, 1).all()):
            raise ValueError(f"Invalid native HLAthena cleavage output in {target}.")
        batches.append(chunk.merge(scores[["context_id", "clevnn"]], validate="one_to_one"))
    occurrences = contexts.merge(pd.concat(batches)[[*CLEAVAGE_COLUMNS, "clevnn"]], validate="many_to_one")
    if len(occurrences) != len(contexts):
        raise ValueError("The HLAthena cleavage table does not cover the source protein occurrences.")
    return occurrences.groupby("position").clevnn.mean()


def score_hlathena(data, contexts, work):
    image = configured_path("EPIVIP_HLATHENA_IMAGE", "the pinned official HLAthena SIF image")
    container = executable("EPIVIP_APPTAINER", "apptainer" if shutil.which("apptainer") else "singularity")
    work.mkdir(exist_ok=True)
    container_command = [container, "exec", "--cleanenv", "--bind", f"{work}:{work}"]
    threads = ["env", "OMP_NUM_THREADS=2", "OPENBLAS_NUM_THREADS=2", "MKL_NUM_THREADS=2",
               "TF_NUM_INTRAOP_THREADS=2", "TF_NUM_INTEROP_THREADS=1", "CUDA_VISIBLE_DEVICES="]
    substitutions = {"HLA-": "", ":": "", "*": ""}
    alleles = data.HLA_MIN.copy()
    for find, substitute in substitutions.items():
        alleles = alleles.str.replace(find, substitute, regex=False)
    raw = pd.DataFrame({"row_id": np.arange(len(data)), "pep": data.PEP_SEQ.to_numpy(),
                        "TPM": data.TPM_ORI.to_numpy(), "allele": alleles.to_numpy()})
    raw["length"] = raw.pep.str.len()
    groups = list(raw.loc[raw.row_id.isin(contexts.position)].groupby("allele", sort=True))
    text = subprocess.check_output([*container_command, str(image), "cat", "/data/model_exists_dat.txt"], text=True)
    availability = pd.read_csv(StringIO(text), sep=r"\s+")
    lookup = availability.set_index(["allele", "len"]).has_model.astype(bool).to_dict()
    models, pan = stage_weights(work, lookup, groups)
    with tempfile.TemporaryDirectory(prefix="epivip_theano_", dir=work) as cache:
        prefix = [*container_command, "--bind", f"{models}:/models:ro,{pan}:/models_panpan:ro", str(image),
                  *threads, f"THEANO_FLAGS=device=cpu,floatX=float32,openmp=False,base_compiledir={cache}"]

        def run(command, log):
            run_logged([*prefix, *command], log)

        cleavage = cleavage_scores(contexts, work, run)
        scores = pd.Series(index=range(len(data)), dtype=float)
        for allele, group in groups:
            folder = work / allele
            folder.mkdir(exist_ok=True)
            by_length = []
            for length, subset in group.groupby("length", sort=True):
                source, features = folder / f"input_{length}.tsv", folder / f"features_{length}.tsv"
                subset[["row_id", "pep", "TPM"]].to_csv(source, sep="\t", index=False)
                run(["Rscript", "/encoding/encoding_fast.R", "--debug", "false", "--peptide_col_name", "pep",
                     "--infile", str(source), "--outfile", str(features)], folder / f"encoding_{length}.log")
                run(["python", "/predict/mspredict/ann_pred_py3_specific_panpan.py", "--alleles", allele,
                     "--len", str(length), "--peptide_col_name", "pep", "--specific_or_panpan_lookup_file",
                     "/data/model_exists_dat.txt", "--model_path", "/models/", "--infile", str(features),
                     "--outpath", str(folder) + "/"], folder / f"msi_{length}.log")
                candidates = list(folder.glob(f"mspred_{length}_*_summary.txt"))
                if len(candidates) != 1:
                    raise ValueError(f"Unexpected number of HLAthena MSi outputs for {allele} at length {length}.")
                frame = pd.read_table(candidates[0])
                by_length.append(frame[["row_id", "pep", "TPM", "len", f"model_{allele}", f"MSi_{allele}"]])
            linear = pd.concat(by_length)
            # Preserve the original MSi/MSiE wrapper's numeric serialization before MSiCE calibration.
            linear[f"MSi_{allele}"] = linear[f"MSi_{allele}"].map(lambda x: format(x, ".15g"))
            linear["clevnn"] = linear.row_id.map(cleavage)
            source, target = folder / "linear.tsv", folder / "msice.tsv"
            linear.to_csv(source, sep="\t", index=False)
            run(["Rscript", "/predict/mspredict/linear_ecdf_assign_summary.R",
                 "--infile", str(source), "--peptide_col_name", "pep", "--exists_ctex", "true",
                 "--exists_expr", "true", "--expr_col_name", "TPM", "--logtransform_expr", "false",
                 "--run_netmhc", "false", "--specific_or_panpan_lookup_file", "/data/model_exists_dat.txt",
                 "--models_linear_dir_specific", "/models/models_linear/",
                 "--models_linear_dir_panpan", "/models_panpan/models_linear_pan_pan/",
                 "--ecdf_model_path_specific", "/models/ecdf/",
                 "--ecdf_model_path_panpan", "/models_panpan/ecdf/",
                 "--assign_by_ranks_or_scores", "ranks", "--assign_threshold", "0.1",
                 "--outfile", str(target)], folder / "linear.log")
            predictions = pd.read_table(target).set_index("row_id")
            ranks = predictions[f"prank.MSiCE_{allele}"]
            if (sorted(ranks.index) != sorted(group.row_id) or not ranks.between(0, 100).all()
                    or not predictions.pep.equals(raw.set_index("row_id").loc[ranks.index, "pep"])):
                raise ValueError(f"Invalid HLAthena MSiCE predictions for {allele}.")
            scores.loc[ranks.index] = -ranks
    return scores.to_numpy()
