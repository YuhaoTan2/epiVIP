"""Rebuild the recurrent pMHC heatmaps from deposited DIA measurements and lung RNA."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

from figures.common.tables import read, write_table

KEY = ["PEP_SEQ", "HLA_MIN"]


def measurements(folder, rna):
    searches = folder / "SEARCH/SEARCH_non-canonical HLA-I"
    frames, source_genes = [], {}
    for profile in sorted((folder / "processed").glob("*_peptides_v2.tsv")):
        sample = profile.name.removesuffix("_peptides_v2.tsv")
        expression_profile = "lung_" + sample
        if expression_profile not in rna.index:
            continue
        subject = sample.split("_", 1)[0]
        if subject not in source_genes:
            exports = sorted(searches.glob(f"*{subject}*.tsv"))
            if len(exports) != 1:
                raise FileNotFoundError("Expected one original Spectronaut HLA-I search export per lung subject.")
            genes = read(exports[0], ["PG.AlternativeGene", "PEP.GroupingKey"]).set_index("PEP.GroupingKey")
            source_genes[subject] = genes["PG.AlternativeGene"]
        table = read(profile, KEY + ["PEP_RAW"]).dropna()
        aliases = table.PEP_SEQ.map(source_genes[subject])
        if aliases.isna().any():
            raise ValueError("A deposited lung peptide has no historical source-gene assignment.")
        genes = aliases.map(lambda value: sorted(set(value.split(";")))).explode()
        source_tpm = genes.map(rna.loc[expression_profile]).fillna(0).groupby(level=0).sum()
        frames.append(table.assign(subject=subject, profile=expression_profile, source=np.log2(source_tpm + 1)))
    if len(frames) != 39:
        raise ValueError(f"Expected 39 lung measurement profiles with expression, found {len(frames)}.")
    data = pd.concat(frames, ignore_index=True)
    eligible = data.groupby(KEY).subject.transform("nunique").ge(4)
    return data.loc[eligible]


def correlations(data, regulatory_rna):
    x = data.PEP_RAW.to_numpy()
    covariate = data.source.to_numpy()
    values = regulatory_rna.loc[data.profile].to_numpy()
    # The historical partial-correlation analysis inverts each 3-variable
    # covariance matrix, including cases where expression and abundance are collinear.
    triplets = np.stack([np.broadcast_to(x[:, None], values.shape).T,
                         values.T, np.broadcast_to(covariate[:, None], values.shape).T], axis=1)
    centered = triplets - triplets.mean(axis=2, keepdims=True)
    covariance = (centered @ centered.transpose(0, 2, 1)) / (len(x) - 1)
    precision = np.linalg.pinv(covariance, hermitian=True)
    diagonal = precision.diagonal(axis1=1, axis2=2)
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.sqrt(1 / diagonal)
        rho = (-scale[:, 0] * precision[:, 0, 1] * scale[:, 1]).clip(-1, 1)
        dof = len(x) - 3
        statistic = np.abs(rho) * np.sqrt(dof / (1 - rho ** 2))
    return rho, 2 * t.sf(statistic, dof)


def prepare(root, output):
    folder = root / "data/lung"
    rna = pd.read_table(folder / "lung_genename_nolog.tsv", index_col=0)
    genes = read(Path(__file__).with_name("regulatory_gene_annotations.tsv"))
    regulatory_rna = np.log2(rna.reindex(columns=genes.gene, fill_value=0) + 1)
    batches = []
    for (peptide, allele), data in measurements(folder, rna).groupby(KEY):
        rho, pvalue = correlations(data, regulatory_rna)
        batches.append(pd.DataFrame({
            "PEP_SEQ": peptide, "HLA_MIN": allele, "GENE_NAME": genes.gene, "Pearson": rho, "p": pvalue,
        }))
    results = pd.concat(batches, ignore_index=True)
    results["selected"] = multipletests(results.p.fillna(1), alpha=.05, method="fdr_bh")[0]
    gene_hits = results.groupby("GENE_NAME").selected.transform("sum")
    peptide_hits = results.groupby("PEP_SEQ").selected.transform("sum")
    selected = results.loc[gene_hits.ge(10) & peptide_hits.ge(10), KEY + ["GENE_NAME", "Pearson"]]
    write_table(output, selected, "lung_partial_correlations.tsv.gz")
    write_table(output, genes, "regulatory_gene_annotations.tsv")
