"""Run the original third-party presentation and affinity comparators."""

from collections import defaultdict
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd


NETMHCPAN = "NetMHCpan_BA_negative_rank"
BIGMHC = "BigMHC_EL"
MHCFLURRY = "MHCflurry2_presentation_with_flanks_occurrence_mean"
HLATHENA = "HLAthena_MSiCE_negative_percentile"
AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY-")

def executable(variable, default):
    path = shutil.which(os.environ.get(variable, default))
    if path is None:
        raise ValueError(f"Install {default} or set {variable} to its executable.")
    # A virtual environment's Python is often a symlink. Invoking its resolved
    # base interpreter bypasses the environment and its installed packages.
    return os.path.abspath(path)


def configured_path(variable, purpose):
    value = os.environ.get(variable)
    if not value or not Path(value).exists():
        raise ValueError(f"Set {variable} to {purpose}.")
    return Path(value).resolve()


def run_logged(command, log, *, env=None):
    with log.open("w") as stream:
        try:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True, env=env)
        except subprocess.CalledProcessError as error:
            raise RuntimeError(f"Comparator exited with code {error.returncode}. See {log}.") from error


def canonical_alleles(alleles):
    return alleles.str.replace(r"^(HLA-[ABC])(?=[0-9])", r"\1*", regex=True)


def score_netmhcpan(data, work):
    command = executable("EPIVIP_NETMHCPAN", "netMHCpan")
    work.mkdir(exist_ok=True)
    predictions = []
    for allele, group in data.groupby("HLA_MIN", sort=True):
        peptides = sorted(set(group.PEP_SEQ))
        prefix = work / allele.replace(":", "").replace("*", "")
        source, target = prefix.with_suffix(".txt"), prefix.with_suffix(".xls")
        source.write_text("\n".join(peptides) + "\n")
        run_logged([command, "-p", str(source), "-a", allele.replace("*", ""), "-BA",
                    "-xls", "-xlsfile", str(target)], prefix.with_suffix(".log"))
        with target.open(newline="") as stream:
            rows = csv.reader(stream, delimiter="\t")
            next(rows)
            header = next(rows)
            peptide_column, rank_column = header.index("Peptide"), header.index("BA_Rank")
            pairs = [(row[peptide_column], -float(row[rank_column])) for row in rows
                     if len(row) > max(peptide_column, rank_column) and row[peptide_column]]
        if sorted(peptide for peptide, _ in pairs) != peptides:
            raise ValueError(f"NetMHCpan returned unexpected peptide keys for {allele}.")
        predictions.extend((peptide, allele, score) for peptide, score in pairs)
    scores = pd.DataFrame(predictions, columns=["PEP_SEQ", "HLA_MIN", NETMHCPAN])
    return data[["PEP_SEQ", "HLA_MIN"]].merge(
        scores, on=["PEP_SEQ", "HLA_MIN"], how="left", validate="many_to_one"
    )[NETMHCPAN].to_numpy()


def score_bigmhc(data, work):
    directory = configured_path("EPIVIP_BIGMHC", "the official BigMHC checkout")
    command = executable("EPIVIP_BIGMHC_PYTHON", sys.executable)
    work.mkdir(exist_ok=True)
    inputs = pd.DataFrame({"mhc": canonical_alleles(data.HLA_MIN), "pep": data.PEP_SEQ})
    supported = pd.read_csv(directory / "data/pseudoseqs.csv", usecols=[0]).iloc[:, 0]
    if not inputs.mhc.isin(supported).all():
        raise ValueError("The installed BigMHC pseudosequences lack an assigned HLA allele.")
    source, target = work / "inputs.csv", work / "predictions.csv"
    inputs.to_csv(source, index=False)
    run_logged([command, str(directory / "src/predict.py"), "-i", str(source), "-o", str(target),
                "-m", "el", "-a", "0", "-p", "1", "-c", "1", "-d", "cpu", "-j", "1",
                "-f", "2", "-b", "32", "-v", "0"], work / "bigmhc.log",
               env={**os.environ, "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2"})
    result = pd.read_csv(target)
    if not result[["mhc", "pep"]].equals(inputs.reset_index(drop=True)):
        raise ValueError("BigMHC returned different peptide or assigned-HLA keys.")
    if not result[BIGMHC].between(0, 1).all():
        raise ValueError("BigMHC returned a score outside the supported range.")
    return result[BIGMHC].to_numpy()


def fasta(path):
    header, chunks = None, []
    with path.open() as stream:
        for line in stream:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header, chunks = line[1:].strip(), []
            elif header is not None:
                chunks.append(line.strip().upper())
    if header is not None:
        yield header, "".join(chunks)


def reference_paths(row, root):
    dataset = row["Dataset_name"]
    sample = row["Sample_name"].removesuffix("_peptides_fp.tsv")
    if dataset in {"hipmhc", "meki"}:
        return [root / "EDGE/fasta/uniprotkb_taxonomy_id_9606_2024_01_11.fasta"], "gene"
    if dataset == "lung":
        sample = sample.rsplit("_", 1)[0]
        return [root / "lung/SEARCH/SEARCH_non-canonical HLA-I" / f"{sample}.fasta"], "accession"
    if dataset == "aml":
        # The shared-reference search uses UniProt IDs. The customized search
        # uses full FASTA descriptions for sample-specific protein records.
        identifiers = row_identifiers(row, "token")
        if not all(identifier.startswith(("sp|", "tr|")) for identifier in identifiers):
            return list((root / "aml/PXD018542/selected" / sample).glob("*.fasta")), "description"
    if dataset == "oc2":
        return list((root / "oc2/PXD014062/selected" / sample).glob("*.fasta")), "description"
    return [root / "reference/Uniprot/2024-01-30-decoys-isoforms-contam-UP000005640.fas"], "token"


def row_identifiers(row, mode):
    if mode == "gene":
        return re.split("[,;]", row.get("SOURCE_NAME", ""))
    if mode == "accession":
        return row.get("Proteins", "").split(";")
    return next((row[key] for key in ("All_proteins", "Protein", "Proteins") if row.get(key)), "").split(", ")


def header_identifier(header, mode):
    if mode == "gene":
        match = re.search(r"(?:^| )GN=([^ ]+)", header)
        return match.group(1) if match else ""
    if mode == "description":
        return header
    if mode == "accession" and "|" in header:
        return header.split("|")[1]
    return header.split()[0]


def source_contexts(data, root):
    groups, missing = defaultdict(list), defaultdict(set)
    fields = ["Dataset_name", "Sample_name", "PEP_SEQ", "SOURCE_NAME", "All_proteins", "Protein", "Proteins"]
    measurements = data.reindex(columns=fields).fillna("")
    for position, row in enumerate(measurements.to_dict("records")):
        source, mode = reference_paths(row, root)
        available = [path for path in source if path.is_file()]
        if len(available) != 1:
            missing[row["Dataset_name"]].add(row["Sample_name"])
            continue
        groups[available[0], mode].append((position, row))
    if missing:
        counts = ", ".join(f"{cohort} ({len(samples)} profiles)" for cohort, samples in sorted(missing.items()))
        raise ValueError(
            "The original protein search FASTAs are missing or ambiguous for "
            f"{counts}. Set EPIVIP_BENCHMARK_FASTAS to the directory containing the documented FASTA layout."
        )
    contexts = []
    for (path, mode), group in groups.items():
        candidates = defaultdict(list)
        for position, row in group:
            for identifier in row_identifiers(row, mode):
                if identifier.strip():
                    candidates[identifier.strip()].append((position, row["PEP_SEQ"]))
        for header, sequence in fasta(path):
            if header.startswith(("rev_", "contam_")):
                continue
            for position, peptide in candidates.get(header_identifier(header, mode), ()):
                start = sequence.find(peptide)
                while start >= 0:
                    end = start + len(peptide)
                    before = sequence[max(0, start - 30):start].rjust(30, "-")
                    after = sequence[end:end + 30].ljust(30, "-")
                    if set(before + after) <= AMINO_ACIDS:
                        contexts.append((position, peptide, before, after))
                    start = sequence.find(peptide, start + 1)
    return pd.DataFrame(contexts, columns=["position", "pep", "ctex_up", "ctex_dn"])


def score_mhcflurry(data, contexts, work):
    command = executable("EPIVIP_MHCFLURRY_PYTHON", sys.executable)
    work.mkdir(exist_ok=True)
    occurrence = contexts[["position", "pep"]].copy()
    occurrence["n_flank"] = contexts.ctex_up.str[-5:].str.replace("-", "X")
    occurrence["c_flank"] = contexts.ctex_dn.str[:5].str.replace("-", "X")
    occurrence["allele"] = canonical_alleles(data.HLA_MIN).iloc[contexts.position].to_numpy()
    inputs = occurrence.drop(columns="position").drop_duplicates()
    source, target = work / "inputs.tsv", work / "predictions.tsv"
    inputs.to_csv(source, sep="\t", index=False)
    run_logged([command, str(Path(__file__).with_name("mhcflurry_predict.py")), str(source), str(target)],
               work / "mhcflurry.log", env={**os.environ, "TF_ENABLE_ONEDNN_OPTS": "0",
                                            "OMP_NUM_THREADS": "2", "TF_NUM_INTRAOP_THREADS": "2",
                                            "TF_NUM_INTEROP_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""})
    predictions = pd.read_csv(target, sep="\t")
    result = occurrence.merge(predictions, validate="many_to_one")
    if len(result) != len(occurrence):
        raise ValueError("MHCflurry returned incomplete protein-context predictions.")
    return result.groupby("position").score.mean().reindex(range(len(data))).to_numpy()


def score_external(data, source, output):
    """Score original benchmark rows, retaining the input index."""
    from .hlathena import score_hlathena

    work = Path(output).resolve() / "comparators"
    work.mkdir(parents=True, exist_ok=True)
    root = Path(os.environ.get("EPIVIP_BENCHMARK_FASTAS", Path(source) / "data"))
    contexts = source_contexts(data, root)
    if contexts.empty:
        raise ValueError("No original protein occurrences could be recovered from the supplied FASTAs.")
    if len(data) == 31223 and (contexts.position.nunique() != 31205 or len(contexts) != 137664):
        raise ValueError(
            f"Recovered {len(contexts)} protein occurrences for {contexts.position.nunique()} rows. "
            "Expected 137664 occurrences for 31205 rows."
        )
    results = pd.DataFrame(index=data.index)
    results[NETMHCPAN] = score_netmhcpan(data, work / "netmhcpan")
    results[BIGMHC] = score_bigmhc(data, work / "bigmhc")
    results[MHCFLURRY] = score_mhcflurry(data, contexts, work / "mhcflurry")
    results[HLATHENA] = score_hlathena(data, contexts, work / "hlathena")
    if not np.isfinite(results[[NETMHCPAN, BIGMHC]]).all().all():
        raise ValueError("Non-finite NetMHCpan or BigMHC scores.")
    return results
