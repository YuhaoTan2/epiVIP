"""Recover the manuscript benchmark's inputs from the deposited cohort files."""

from hashlib import sha256
from pathlib import Path

import pandas as pd

from figures.common.tables import read

HERE = Path(__file__).resolve().parent
KEY = ["Test_set", "Dataset_name", "Sample_name"]
PMHC_KEY = [*KEY, "PEP_SEQ", "HLA_MIN"]
EXTERNAL_TEST = {"oc2": "independent_test1", "pccar": "independent_test1",
                 "hipmhc": "independent_test2", "meki": "independent_test2"}
SUFFIX = {"lung": "v2", "hipmhc": "v3", "meki": "v3"}
SAMPLE_TYPES = {"Tumor", "Normal", "Cell_line", "PDX", "CDX"}
MCP_ROLES = {"A375": "Test", "A375_EV": "Test", "14T": "Train"}
COUNTS = {"test": 25443, "independent_test1": 4108, "independent_test2": 1672}
COLS = ["PEP_SEQ", "HLA_MIN", "HLA_MIN_RANK", "PEP_NORMSET5", "TPM_ORI"]


def assay_key(dataset, sample):
    return sha256(f"{dataset}:{sample}".encode()).hexdigest()


def profiles(root):
    cohorts = read(HERE.parent / "resource/cohorts.tsv").Dataset_name
    for cohort in cohorts:
        directory = root / "data" / cohort
        suffix = SUFFIX.get(cohort, "fp")
        kind = "fp" if suffix == "fp" else "v3"
        summary = read(directory / f"summary_data_split_{kind}.tsv")
        for row in summary.itertuples(index=False):
            test = EXTERNAL_TEST.get(cohort, "test")
            split = MCP_ROLES.get(row.Sample, row.Split) if cohort == "MCP" else row.Split
            if row.Sample_type not in SAMPLE_TYPES:
                continue
            if test == "independent_test2" and row.Sample_type != "Cell_line":
                continue
            if cohort == "pccar" and row.Sample == "NB-EBC1":
                continue  # The original benchmark omits this second neuroblastoma cell line.
            filename = f"{row.Sample}_peptides_{suffix}.tsv"
            yield (test, cohort, filename if suffix == "fp" else row.Sample, split,
                   row.Sample_type, directory / "processed" / filename)


def load_benchmark(root):
    """Return held-out measurements, source paths, and training/validation sequences."""
    records = list(profiles(root))
    reference = set()
    for test, _, _, split, _, filename in records:
        if test != "test" or split not in {"Train", "Valid"}:
            continue
        data = read(filename, COLS).dropna()
        data = data.loc[data.HLA_MIN_RANK.gt(0) & data.PEP_SEQ.str.fullmatch("[ACDEFGHIKLMNPQRSTVWY]{8,11}")]
        if split == "Train":
            data = data.loc[data.HLA_MIN.ne("HLA-C03:01")]
        reference.update(data.PEP_SEQ)

    historical = read(HERE / "test3_original_overlap.tsv")
    overlap = set(historical[["Dataset_name", "Sample_name", "PEP_SEQ", "HLA_MIN"]].itertuples(index=False, name=None))
    frames, meta = [], []
    for test, cohort, sample, split, kind, filename in records:
        if test == "test" and split != "Test":
            continue
        measurements = read(filename).dropna(subset=COLS)
        measurements = measurements.loc[measurements.HLA_MIN_RANK.gt(0)].copy()
        retained = ~measurements.PEP_SEQ.isin(reference)
        if test == "independent_test2":
            historically_included = pd.MultiIndex.from_arrays([
                [cohort] * len(measurements), [sample] * len(measurements),
                measurements.PEP_SEQ, measurements.HLA_MIN,
            ]).isin(overlap)
            retained |= historically_included
        measurements = measurements.loc[retained].copy()
        if len(measurements) < 5:
            continue
        frames.append(measurements.assign(Test_set=test, Dataset_name=cohort, Sample_name=sample))
        meta.append(dict(zip(KEY, (test, cohort, sample)), Sample_type=kind,
                         assay=assay_key(cohort, sample)))
    data = pd.concat(frames, ignore_index=True)
    found = data.groupby("Test_set").size().to_dict()
    if found != COUNTS or data.duplicated(PMHC_KEY).any():
        raise ValueError(f"The deposited inputs gave {found}. Expected the original benchmark counts {COUNTS}.")
    metadata = pd.DataFrame(meta).merge(read(HERE / "profile_groups.tsv"), on="assay", validate="one_to_one")
    if len(metadata) != len(meta):
        raise ValueError("The benchmark stratification metadata does not match all 45 profiles.")
    return data, metadata.set_index(KEY), reference
