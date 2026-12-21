"""Recreate SCP3667 T-cell labels, UCell scores and regional IFN covariates."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import networkx as nx
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mminfo
from scipy.stats import rankdata
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

SIGNATURES = Path(__file__).resolve().parents[1] / "checkpoint_blockade"
BROAD = "Merged_Cluster_Name_scevan_broad"
LABEL = "cluster_based_CD4_CD8_label"
CD4_MARKERS = ["CD4", "IL7R", "CCR7", "LTB", "MAL", "AQP3", "KLF2", "LEF1", "MALAT1"]
CD8_MARKERS = ["CD8A", "CD8B", "NKG7", "CCL5", "CTSW", "GZMK", "GZMB", "PRF1", "FGFBP2"]


def matrix_indices(cells, directory, prefix):
    directory = Path(directory)
    genes = pd.read_table(directory / f"{prefix}features.tsv", header=None, usecols=[1])[1].to_numpy(str)
    barcodes = pd.Index(pd.read_table(directory / f"{prefix}barcodes.tsv", header=None)[0].astype(str))
    if not barcodes.is_unique or not cells.NAME.is_unique:
        raise ValueError("Expected unique SCP3667 cell barcodes and coordinate rows.")
    positions = barcodes.get_indexer(cells.NAME.astype(str))
    if (positions < 0).any():
        raise ValueError("SCP3667 expression is missing coordinate barcodes.")
    matrix = directory / f"{prefix}matrix.mtx"
    rows, cols, _, fmt, _, _ = mminfo(matrix)
    if fmt != "coordinate" or (rows, cols) != (len(genes), len(barcodes)):
        raise ValueError("MatrixMarket dimensions do not match the feature and barcode lists.")
    return matrix, genes, positions


def load_t_cells(cells, processed_dir):
    matrix, genes, positions = matrix_indices(cells, processed_dir, "processed_")
    program = """NR==FNR {select[$1]=FNR; next}
    /^%/ {next}
    !header {header=1; next}
    ($2 in select) {print select[$2], $1, $3}"""
    # Stream only the selected nuclei to Python. Scratch holds the index list.
    with TemporaryDirectory() as scratch:
        wanted = Path(scratch) / "columns.txt"
        np.savetxt(wanted, positions + 1, fmt="%d")
        with subprocess.Popen(["awk", program, str(wanted), str(matrix)], stdout=subprocess.PIPE) as proc:
            chunks = pd.read_csv(proc.stdout, sep=" ", header=None, chunksize=250_000)
            records = pd.concat(chunks, ignore_index=True)
            if proc.wait():
                raise RuntimeError("Processed SCP3667 matrix extraction failed.")
    row = records[0].to_numpy(np.int64) - 1
    col = records[1].to_numpy(np.int64) - 1
    return sparse.csr_matrix((records[2].to_numpy(), (row, col)), shape=(len(cells), len(genes))), genes


def log_cp10k(x: sparse.spmatrix) -> sparse.csr_matrix:
    x = x.tocsr().astype(np.float32).copy()
    total = np.asarray(x.sum(axis=1)).ravel()
    x.data *= np.repeat(10000.0 / np.maximum(total, 1.0), np.diff(x.indptr))
    np.log1p(x.data, out=x.data)
    return x


def select_hvg(x: sparse.csr_matrix, n: int = 2000) -> np.ndarray:
    mean = np.asarray(x.mean(axis=0)).ravel()
    second = np.asarray(x.multiply(x).mean(axis=0)).ravel()
    variance = np.maximum(second - mean ** 2, 0)
    dispersion = variance / np.maximum(mean, 1e-4)
    # Remove genes with vanishing expression; this is a deterministic
    # approximation to Seurat's VST variable-gene selection.
    valid = mean > 0.01
    rank = np.argsort(np.where(valid, dispersion, -np.inf))[::-1]
    return rank[:n]


def graph_clusters(pc: np.ndarray, k: int = 20, resolution: float = 0.8) -> np.ndarray:
    nn = NearestNeighbors(n_neighbors=min(k + 1, len(pc)), metric="euclidean", n_jobs=6).fit(pc)
    dist, ind = nn.kneighbors(pc)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(pc)))
    scale = np.median(dist[:, 1:])
    for i in range(len(pc)):
        for j, d in zip(ind[i, 1:], dist[i, 1:]):
            graph.add_edge(i, int(j), weight=float(np.exp(-d / max(scale, 1e-8))))
    communities = nx.community.louvain_communities(graph, weight="weight", resolution=resolution, seed=20260802)
    communities = sorted(communities, key=lambda z: min(z))
    labels = np.empty(len(pc), dtype=int)
    for label, members in enumerate(communities):
        labels[list(members)] = label
    return labels


def marker_summary(x: sparse.csr_matrix, genes: np.ndarray, clusters: np.ndarray) -> tuple[pd.DataFrame, dict[int, np.ndarray]]:
    gene_index = pd.Index(genes)
    markers = list(dict.fromkeys(CD4_MARKERS + CD8_MARKERS))
    gi = gene_index.get_indexer(markers)
    present = [(g, i) for g, i in zip(markers, gi) if i >= 0]
    rows, members = [], {}
    for cluster in sorted(np.unique(clusters)):
        idx = np.flatnonzero(clusters == cluster)
        members[int(cluster)] = idx
        mean = np.asarray(x[idx].mean(axis=0)).ravel()
        pct = np.asarray((x[idx] > 0).mean(axis=0)).ravel()
        row = {"cluster": int(cluster), "n_T_cells": len(idx)}
        for gene, i in present:
            row[f"mean_{gene}"] = mean[i]
            row[f"pct_{gene}"] = pct[i]
        cd4_mean = np.array([mean[i] for g, i in present if g in CD4_MARKERS and g != "MALAT1"])
        cd8_mean = np.array([mean[i] for g, i in present if g in CD8_MARKERS])
        cd4_detect = np.array([pct[i] for g, i in present if g in CD4_MARKERS and g != "MALAT1"])
        cd8_detect = np.array([pct[i] for g, i in present if g in CD8_MARKERS])
        row["CD4_multigene_mean"] = float(cd4_mean.mean())
        row["CD8_multigene_mean"] = float(cd8_mean.mean())
        row["CD4_marker_detection_fraction"] = float(cd4_detect.mean())
        row["CD8_marker_detection_fraction"] = float(cd8_detect.mean())
        rows.append(row)
    summary = pd.DataFrame(rows)
    # Explicit cluster-level, multi-marker decision. A minimum 10% mean marker
    # detection guards against assigning low-RNA clusters on a single gene.
    ratio = 1.15
    summary["cluster_CD4_CD8_label"] = "ambiguous_low_lineage_signal"
    is_cd8 = ((summary.CD8_multigene_mean > summary.CD4_multigene_mean * ratio) &
              (summary.CD8_marker_detection_fraction >= .10))
    is_cd4 = ((summary.CD4_multigene_mean > summary.CD8_multigene_mean * ratio) &
              (summary.CD4_marker_detection_fraction >= .10))
    summary.loc[is_cd8, "cluster_CD4_CD8_label"] = "CD8-like"
    summary.loc[is_cd4, "cluster_CD4_CD8_label"] = "CD4-like"
    return summary, members


def ucell_default(x: sparse.csr_matrix, genes: np.ndarray, cell_index: np.ndarray,
                  marker: list[str], max_rank: int = 1500) -> np.ndarray:
    """Documented ScoreSignatures_UCell default, implemented for sparse rows.

    UCell converts ranks greater than ``maxRank`` (including undetected genes)
    to ``maxRank``.  For a signature with n dataset-present genes, UCell is
    ``1 - U/Umax``, where U is the Mann--Whitney statistic formed from those
    capped ranks and ``Umax=n*maxRank-n*(n+1)/2``.  Ties among detected counts
    receive average ranks.  This is invariant to within-cell count scaling.
    """
    present = set(genes)
    signature = list(dict.fromkeys(g for g in marker if g in present))
    n_genes = len(signature)
    out = np.full(len(cell_index), np.nan)
    if not n_genes:
        return out
    maximum = n_genes * max_rank - n_genes * (n_genes + 1) / 2
    wanted = set(signature)
    for j, row_number in enumerate(cell_index):
        row = x.getrow(row_number)
        hit = np.isin(genes[row.indices], list(wanted))
        ranks = rankdata(-row.data, method="average")
        rank_sum = np.minimum(ranks[hit], max_rank).sum() + (n_genes - int(hit.sum())) * max_rank
        u_statistic = rank_sum - n_genes * (n_genes + 1) / 2
        out[j] = 1 - u_statistic / maximum
    return out


def annotate_t_cells(cells, processed_dir):
    """Label original broad T-cell rows and score Oliveira programs in CD8-like cells."""
    t_cells = cells.loc[cells[BROAD].eq("T-cell")]
    if len(t_cells) < 2:
        raise ValueError("At least two broad T-cell nuclei are needed for the spatial clustering.")
    expression, genes = load_t_cells(t_cells, processed_dir)
    normalized = log_cp10k(expression)
    z = normalized[:, select_hvg(normalized)].toarray()
    z -= z.mean(axis=0, keepdims=True)
    z /= np.maximum(z.std(axis=0, keepdims=True), 1e-5)
    pcs = PCA(n_components=min(50, *z.shape), random_state=20260802).fit_transform(z)
    sample = t_cells.biosample_id.to_numpy()
    for slide in np.unique(sample):
        mask = sample == slide
        pcs[mask] -= pcs[mask].mean(axis=0, keepdims=True)
    clusters = graph_clusters(pcs)
    summary, _ = marker_summary(normalized, genes, clusters)
    label_map = summary.set_index("cluster").cluster_CD4_CD8_label
    result = pd.DataFrame({"cell_index": t_cells.index, LABEL: label_map.loc[clusters].to_numpy()}).set_index("cell_index")
    cd8 = np.flatnonzero(result[LABEL].eq("CD8-like"))
    for row in pd.read_table(SIGNATURES / "modules.tsv").itertuples(index=False):
        result.loc[result.index[cd8], f"published_module_{row.module}"] = ucell_default(
            expression, genes, cd8, row.genes.split(";")
        )
    return result


def raw_ifn_counts(cells, raw_dir):
    """Read true raw UMI totals and IFN gene counts in original coordinate order."""
    matrix, genes, positions = matrix_indices(cells, raw_dir, "")
    signature = pd.read_table(SIGNATURES / "module3_weights.tsv").gene
    gene_ids = pd.Index(genes).get_indexer(signature)
    if (gene_ids < 0).any():
        raise ValueError("Raw SCP3667 expression is missing IFN signature genes.")
    # A streaming pass retains raw library sizes and the original signature counts.
    program = """NR==FNR {wanted[$1]=FNR; next}
    /^%/ {next}
    !header {header=1; nc=$2; expected=$3; next}
    {if ($3<0 || $3!=int($3)) bad++; total[$2]+=$3;
     if ($1 in wanted) sig[$2 SUBSEP wanted[$1]]+=$3; seen++}
    END {if (bad || seen!=expected) exit 2;
         for (cell=1;cell<=nc;cell++) {
           printf "%.17g",total[cell];
           for (i=1;i<=24;i++) printf "\\t%.17g",sig[cell SUBSEP i];
           printf "\\n";
         }
    }"""
    with TemporaryDirectory() as scratch:
        wanted = Path(scratch) / "genes.txt"
        np.savetxt(wanted, gene_ids + 1, fmt="%d")
        with subprocess.Popen(["awk", program, str(wanted), str(matrix)], stdout=subprocess.PIPE) as proc:
            raw = pd.read_table(proc.stdout, names=["total_UMI", *signature])
            if proc.wait():
                raise RuntimeError("Raw SCP3667 matrix extraction failed or contained noninteger counts.")
    return raw.iloc[positions].set_axis(cells.index)


def region_ifn(assignments, raw_counts, cells, keys):
    """Compute IFN by tumor-only pseudobulk with separate centering per invocation."""
    weights = pd.read_table(SIGNATURES / "module3_weights.tsv").set_index("gene").weight
    selections = assignments.loc[assignments.cell_index.map(cells[BROAD]).eq("Tumor")]
    rows = []
    for group, nuclei in selections.groupby(keys, sort=True):
        counts = raw_counts.loc[nuclei.cell_index]
        library = counts.total_UMI.sum()
        if library > 0:
            log_cpm = np.log2(counts[weights.index].sum(axis=0).to_numpy() / library * 1e6 + 1)
            rows.append((*group, *log_cpm))
    expression = pd.DataFrame(rows, columns=[*keys, *weights.index])
    if expression.empty:
        raise ValueError("No tumor nuclei with positive raw UMI counts in the selected spatial regions.")
    values = expression[weights.index].to_numpy()
    centered = values - np.median(values, axis=0)
    norm = np.linalg.norm(weights.to_numpy())
    return expression[keys].assign(IFN=1 - norm / np.sqrt(23) + centered @ weights / (norm * np.sqrt(23)))
