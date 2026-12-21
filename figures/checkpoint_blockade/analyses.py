"""Generate enrichment contrasts and Cox forest estimates from cohort model scores."""

from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

from figures.common.tables import write_table
from .study_data import presentation_annotations

COUNTS = {"Liu": 119, "SU2C": 63, "Riaz": 41}
LD = "Visibility_ref_Top10Mean_Low_quality_clonal_q50"
LD_COUNT = "Neoantigen_Low_quality_clonal_q50_Log"
BURDENS = {"LD-T10CA": LD_COUNT,
           "HD-T10CA": "Neoantigen_High_quality_clonal_q50_Log",
           "T10CA": "Neoantigen_clonal_Log"}

TERM_LABELS = {
    "LD_high": "LD-T10CA", LD + "_z": "LD-T10CA", "Mutation_Load_Log_z": "TMB",
    LD_COUNT + "_z": "LD clonal burden", "IFN_Module3_z": "IFN score",
    "B2M_LOH": "B2M LOH", "HLA_gene_LOH": "HLA gene LOH",
    "B2M_altered": "B2M alteration", "HLA_LOH_present": "HLA LOH",
}
ADJUSTMENTS = {
    "Liu": {"B2M": "B2M_LOH", "HLA": "HLA_gene_LOH"},
    "SU2C": {"B2M": "B2M_altered", "HLA": "HLA_LOH_present"},
    "Riaz": {},
}


def enrichment_inputs(cohort, markers, expression, output):
    from .prepare import MARKERS, optimal_split

    output.mkdir(parents=True, exist_ok=True)
    ids = markers.index.intersection(expression.columns, sort=False)
    if ids.empty:
        raise ValueError(f"No {cohort} RNA samples matched the analyzed patients.")
    expression.loc[:, ids].to_csv(output / f"{cohort}_log2_TPM.tsv", sep="\t")
    for name, burden in BURDENS.items():
        data = markers.loc[ids, ["Status", "Months", MARKERS[name], burden]]
        selected = data.dropna()
        high, _ = optimal_split(selected, MARKERS[name])
        cutoff = selected.loc[~high, MARKERS[name]].max()
        groups = data[MARKERS[name]].gt(cutoff).map({True: "High", False: "Low"})
        write_table(output, groups.rename("Group").rename_axis("Sample").reset_index(),
                    f"{cohort}_{name}_samples.tsv")


def module3_score(expression, cohort, samples):
    weights_path = Path(__file__).with_name("module3_weights.tsv")
    weights = pd.read_table(weights_path, index_col="gene").weight
    if cohort == "Riaz":
        expression = expression.rename(index={"RIGI": "DDX58"})
    values = expression.loc[weights.index, samples].T
    if not np.isfinite(values.to_numpy()).all():
        raise ValueError(f"Missing {cohort} expression values for the TCGA Module 3 score.")
    centered = values - values.median(axis=0)
    norm, scale = np.linalg.norm(weights), np.sqrt(len(weights) - 1)
    return 1 - norm / scale + centered @ weights / (norm * scale)


def covariate_models(cohort, data):
    from .prepare import optimal_split

    data = data.copy()
    if len(data) != COUNTS[cohort] or data.index.duplicated().any():
        raise ValueError(f"Expected {COUNTS[cohort]} evaluable {cohort} profiles for the published Cox analyses.")
    data["IFN_Module3"] = data["IFN_Module3"].astype(float)
    for field in (LD, LD_COUNT, "Mutation_Load_Log", "IFN_Module3"):
        data[field + "_z"] = (data[field] - data[field].mean()) / data[field].std(ddof=0)
    high, _ = optimal_split(data, LD)
    data["LD_high"] = high.astype(int)
    adjustment = {"IFN": "IFN_Module3_z", **ADJUSTMENTS[cohort]}
    designs = []
    for prefix, label, burden in (("TMB", "TMB", "Mutation_Load_Log_z"),
                                  ("LD_burden", "LD clonal burden", LD_COUNT + "_z")):
        for suffix, add in (("baseline", None), *adjustment.items()):
            title = f"LD-T10CA + {label}"
            if add is not None:
                title += (" + IFN" if suffix == "IFN" else f" + {TERM_LABELS[add]}")
            designs.append(("binary", f"{prefix}_{suffix}", title, ["LD_high", burden] + ([add] if add else [])))
    for model, title, extra in (("alone", "LD-T10CA", []),
                                ("TMB", "LD-T10CA + TMB", ["Mutation_Load_Log_z"]),
                                ("LD_burden", "LD-T10CA + LD clonal burden", [LD_COUNT + "_z"])):
        designs.append(("continuous", f"continuous_{model}", title, [LD + "_z", *extra]))

    for kind, model, title, terms in designs:
        columns = ["Months", "Status", *terms]
        if not np.isfinite(data[columns].to_numpy(dtype=float)).all():
            raise ValueError(f"{cohort} {model} contains missing or invalid model covariates.")
        fit = CoxPHFitter().fit(data[columns], "Months", "Status", fit_options={"precision": 1e-12})
        extracted = fit.summary.loc[terms].rename(columns={
            "exp(coef)": "HR", "exp(coef) lower 95%": "lower95", "exp(coef) upper 95%": "upper95"
        })
        for term, row in extracted.iterrows():
            yield {"kind": kind, "cohort": cohort, "model": model, "term": term,
                   "display_model": title, "display_term": TERM_LABELS[term],
                   "HR": row.HR, "lower95": row.lower95, "upper95": row.upper95, "p": row.p}


def covariate_inputs(directory, cohort, markers, expression):
    markers = markers.copy()
    markers["IFN_Module3"] = module3_score(expression, cohort, markers.index)
    annotations = presentation_annotations(directory, cohort, markers.index.tolist())
    return list(covariate_models(cohort, markers.join(annotations, validate="one_to_one")))
