"""Build Figure 2 and platform inputs from original measurement tables."""
from pathlib import Path
import shutil

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

from figures.common.tables import read, write_table


def resource(root, output):
    inventory = pd.read_table(Path(__file__).parent / "cohorts.tsv")
    groups = []
    correlation = []
    samples = []
    for dataset in inventory.Dataset_name:
        folder = root / "data" / dataset
        kind = "v3" if dataset in {"lung", "hipmhc", "meki"} else "fp"
        suffix = "v2" if dataset == "lung" else kind
        metadata = pd.read_table(folder / f"summary_data_split_{kind}.tsv")
        for row in metadata.itertuples(index=False):
            aggregate = folder / "processed" / f"{row.Sample}_peptides_{suffix}.tsv"
            measurements = pd.read_table(aggregate)
            counts = measurements.HLA_MIN.str[:5].ne("HLA-G").sum()
            kind_name = "Cell line" if row.Sample_type in {"Cell_line", "Perturbation", "CDX"} else row.Sample_type
            if kind_name == "Cell line":
                tissue = "B-LCL" if dataset in {"sysmhc24_cell_line", "blcl"} else "Epithelial"
            else:
                tissue = {"lung": "Lung", "colon": "Colon", "ovary": "Ovary", "skin": "Skin",
                          "breast": "Breast"}.get(row.Tissue, row.Tissue)
            split = {"Train": "Training", "Valid": "Validation"}.get(row.Split, row.Split)
            if dataset in {"oc2", "pccar", "hipmhc", "meki"}:
                split = "Test"
            samples.append((dataset, kind_name, tissue, split, counts))
            cleaned = measurements.dropna()
            if "TPM_ORI" in cleaned:
                coefficient = {
                    "Source mRNA": spearmanr(cleaned.TPM_ORI, cleaned.PEP_RAW).statistic,
                    "netMHCpan": spearmanr(1 / cleaned.HLA_MIN_RANK, cleaned.PEP_RAW).statistic,
                }
                for label, value in coefficient.items():
                    correlation.append((len(samples), label, value))
    assert len(samples) == 365
    counts = pd.DataFrame(samples, columns=["dataset", "sample_type", "tissue", "split", "post_HLAG_filter"])
    counts = counts.groupby(["sample_type", "tissue", "split"], as_index=False).agg(
        peptide_observations=("post_HLAG_filter", "sum"), sample_profiles=("dataset", "size"))
    write_table(output, counts, "resource_counts_for_plot.tsv")
    data = pd.DataFrame(correlation, columns=["profile", "predictor", "spearman"])
    print(f"{data.profile.nunique()} profiles and {data.spearman.notna().sum()} finite coefficients")
    write_table(output, data, "resource_abundance_correlations.tsv")


def platform_comparisons(root, output):
    workbook = root / "data/hipmhc/hipmhc_benchmark.xlsx"
    lfq = pd.read_excel(workbook, sheet_name="Table 1.2", skiprows=8)
    plex = pd.read_excel(workbook, sheet_name="Table 1.3", skiprows=8)
    pair = plex.merge(lfq, left_on=["Peptide", "Protein", "Gene"], right_on=["Sequence", "Protein", "Gene"])
    values = pd.DataFrame({"Log_TMT": np.log2(pair["Mean.1"] + 1), "Log_PD": np.log2(pair["Mean (samples 1-5).1"] + 1)})
    if len(values) != 262:
        raise ValueError("Expected 262 matched pMHCs in Stopfer et al. Supplementary Data 1.")
    write_table(output, values, "platform_lfq_plex.tsv")

    lung = read(root / "platform_sources/lung_matched_intensity.tsv.gz")
    correlation = [{"Pearson": pearsonr(np.log10(part.DDA_mean_intensity + 1), part.DIA_log_intensity).statistic}
                   for _, part in lung.groupby("profile")]
    if len(correlation) != 46:
        raise ValueError("Expected 46 matched DDA/DIA measurement profiles.")
    write_table(output, pd.DataFrame(correlation), "platform_dda_dia.tsv")


def pipeline_comparisons(root, output):
    directory = root / "platform_sources"
    counts = read(directory / "ovarian_measurement_counts.tsv")
    long = counts.melt(id_vars=["pipeline"], var_name="type", value_name="value")
    long["pipeline"] = pd.Categorical(long.pipeline, categories=["MaxQuant", "PEAKS", "FragPipe"], ordered=True)
    write_table(output, long.sort_values("pipeline", kind="stable")[["pipeline", "type", "value"]],
                "ovarian_pipeline_counts.tsv")

    ovarian = read(directory / "ovarian_matched_intensity.tsv.gz")
    estimates = []
    for _, data in ovarian.groupby("profile"):
        for a, b in (("MaxQuant", "PEAKS"), ("MaxQuant", "FragPipe"), ("FragPipe", "PEAKS")):
            matched = data[[a, b]].dropna()
            value = pearsonr(matched[a], matched[b]).statistic if len(matched) > 1 else np.nan
            estimates.append({"pipeline_a": a, "pipeline_b": b, "pearson": value})
    write_table(output, pd.DataFrame(estimates), "ovarian_pipeline_correlations.tsv")


def reference_comparison(root, output):
    from figures.common.scoring import Scorer

    names = {"hipmhc_ipc298": "IPC298", "hipmhc_mdamb231": "MDA-MB-231", "hipmhc_skmel2": "SKMEL2",
             "hipmhc_skmel28": "SKMEL28", "hipmhc_skmel5": "SKMEL5", "meki_rpmi7951": "RPMI-7951"}
    peptide_scorer = Scorer("cell_line")
    reference_scorer = Scorer("sample")
    references = read(Path(__file__).with_name("test3_reference_peptides.tsv.gz"))
    panels = []
    for profile, label in names.items():
        cohort, sample = profile.split("_", 1)
        inputs = root / "data" / cohort
        rna = inputs / f"{cohort}_genename_nolog.tsv"
        measurements = read(inputs / "processed" / f"{sample}_peptides_v3.tsv")
        measurements = peptide_scorer.score(measurements, rna)
        reference = reference_scorer.score(references.loc[references.RNALIST_INDEX.eq(profile)], rna)
        ranked = peptide_scorer.app.compute_visibility_against_reference(measurements, reference)
        panels.append(ranked[["PEP_SEQ", "HLA_MIN", "PRED", "Visibility_ref"]].assign(SAMPLE_NAME=label))
    data = pd.concat(panels, ignore_index=True).rename(columns={"Visibility_ref": "Visibility_rank"})
    columns = ["SAMPLE_NAME", "PEP_SEQ", "HLA_MIN", "PRED", "Visibility_rank"]
    write_table(output, data[columns], "test3_reference_normalization.tsv")



def motifs(root, output):
    from figures.benchmark.comparators import executable, run_logged

    netmhcpan = executable("EPIVIP_NETMHCPAN", "netMHCpan")
    data = root / "data/stability"
    datasets = [
        ("HLA-A02:01", "A0201", "41467_2020_20166_MOESM6_ESM.xlsx",
         "PEAKS_C1R-A0201_BB7.2_FDR1.csv", "Area C1R-A2_BB7.2_20160713"),
        ("HLA-B07:02", "B0702", "41467_2020_20166_MOESM7_ESM.xlsx",
         "PEAKS_C1R-B0702_w632_FDR1.csv", "Area C1R-B7"),
    ]
    results = []
    for allele, name, workbook, peak_file, response in datasets:
        stability = pd.read_excel(data / workbook, sheet_name=name)
        stability = stability.loc[stability.Ligand.str.len().eq(9)].dropna(
            subset=["Ligand", "Transformed Tm", "Predicted binding affinity (NetMHCpan-4.0)"])
        abundance = pd.read_csv(data / peak_file, usecols=["Length", "Peptide", response])
        abundance = abundance.loc[abundance.Length.eq(9)].copy()
        abundance["Peptide"] = abundance.Peptide.str.replace(r"\([^)]*\)", "", regex=True)
        abundance = abundance.groupby("Peptide", as_index=False)[response].sum()
        matched = set(stability.Ligand) & set(abundance.Peptide)
        input_path, ranks = [(output / f"{name}.{suffix}").resolve() for suffix in ("txt", "xls")]
        input_path.write_text("\n".join(sorted(matched)) + "\n")
        run_logged([netmhcpan, "-p", str(input_path), "-a", allele, "-xls", "-xlsfile", str(ranks)],
                   output / f"{name}.log")
        binding = pd.read_table(ranks, skiprows=1, usecols=["Peptide", "EL_Rank"])
        if binding.Peptide.duplicated().any() or set(binding.Peptide) != matched:
            raise ValueError(f"NetMHCpan returned unexpected C1R peptide keys for {allele}.")
        binding["EL_Rank"] = -binding.EL_Rank
        configs = ((stability, "Ligand", "Transformed Tm", "stability"),
                   (abundance, "Peptide", response, "abundance"),
                   (binding, "Peptide", "EL_Rank", "binding"))
        for frame, peptide, value, measure in configs:
            matched_data = frame.loc[frame[peptide].isin(matched), [peptide, value]]
            matched_data = matched_data.rename(columns={peptide: "peptide", value: "value"})
            results.append(matched_data.assign(allele=allele, measure=measure))
    write_table(output, pd.concat(results, ignore_index=True), "c1r_nine_mer_motif_inputs.tsv")


def viral(root, output):
    for number in (4, 5):
        workbook = root / "data/viral" / f"41467_2019_10661_MOESM{number}_ESM.xlsx"
        shutil.copyfile(workbook, output / workbook.name)


def platform(root, output):
    platform_comparisons(root, output)
    pipeline_comparisons(root, output)
