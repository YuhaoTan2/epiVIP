"""Aggregate spatial expression over the published fixed-radius anchor neighborhoods."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from scipy.spatial import cKDTree


def nucleus_umi_totals(raw_dir):
    barcodes = pd.Index(pd.read_table(raw_dir / "barcodes.tsv", header=None)[0])
    counts = mmread(raw_dir / "matrix.mtx")
    if not barcodes.is_unique or counts.shape[1] != len(barcodes):
        raise ValueError("Raw UMI matrix columns must match unique barcode rows")
    return pd.Series(np.bincount(counts.col, weights=counts.data, minlength=len(barcodes)), index=barcodes)


def prepare(cells_file, anchors_file, matrix_dir, output, compartment, raw_dir=None):
    cells = pd.read_table(cells_file).set_index("barcode", verify_integrity=True)
    anchors = pd.read_table(anchors_file)
    if anchors.duplicated(["sample", "barcode"]).any():
        raise ValueError("Expected one row per unique physical anchor")
    raw_totals = None if raw_dir is None else nucleus_umi_totals(raw_dir).reindex(cells.index)
    if raw_totals is not None and raw_totals.isna().any():
        raise ValueError("Raw UMI matrix is missing spatial coordinate barcodes")
    if raw_totals is None and "raw_umi_total" not in anchors:
        raise ValueError("Provide --raw-matrix or the original raw_umi_total column for each anchor")
    barcodes = pd.Index(pd.read_table(matrix_dir / "processed_barcodes.tsv", header=None)[0])
    genes = pd.read_table(matrix_dir / "processed_features.tsv", header=None)[1].to_numpy(str)
    if not barcodes.is_unique or len(set(genes)) != len(genes):
        raise ValueError("The expression matrix must have unique barcode and gene keys")
    row, col = [], []
    retain = []
    for sample, group in anchors.groupby("sample", sort=False):
        slide = cells.loc[cells["sample"].eq(sample)]
        if slide.empty:
            raise ValueError(f"No public coordinate rows for {sample}")
        lookup = cKDTree(slide[["X","Y"]].to_numpy())
        for _, anchor in group.iterrows():
            barcode = anchor.barcode
            coordinate = slide.loc[barcode, ["X","Y"]].to_numpy(dtype=float)
            indices = lookup.query_ball_point(coordinate, r=250)
            if len(indices) < 15:
                continue
            neighbors = slide.iloc[indices]
            raw_umi_total = anchor.raw_umi_total if raw_totals is None else raw_totals.loc[neighbors.index].sum()
            if not np.isfinite(raw_umi_total) or raw_umi_total <= 50_000:
                continue
            if compartment == "tumor":
                neighbors = neighbors.loc[neighbors.cell_type.eq("Tumor")]
            if neighbors.empty:
                raise ValueError(f"No {compartment} nuclei for retained anchor {barcode}")
            positions = barcodes.get_indexer(neighbors.index)
            if np.any(positions < 0):
                raise ValueError(f"Coordinates are missing expression barcodes for {barcode}")
            row.extend([len(retain)] * len(positions))
            col.extend(positions)
            retain.append((sample, barcode, len(indices), raw_umi_total))
    if not retain:
        raise ValueError("No anchors passed the published neighborhood gates")
    membership = sparse.csr_matrix((np.ones(len(row)), (row,col)), shape=(len(retain),len(barcodes)))
    expression = mmread(matrix_dir / "processed_matrix.mtx").T.tocsr()
    if expression.shape != (len(barcodes),len(genes)):
        raise ValueError("Matrix dimensions do not match the coordinate indices")
    abundance = (membership @ expression).toarray()
    totals = abundance.sum(axis=1)
    if not np.isfinite(abundance).all() or (totals <= 0).any():
        raise ValueError("Invalid pooled expression")
    output.mkdir(parents=True, exist_ok=True)
    labels = pd.DataFrame(retain, columns=["sample", "barcode", "n_fixed_area_nuclei", "raw_umi_total"])
    labels["RNALIST_INDEX"] = labels["sample"] + "__" + labels.barcode
    labels.to_csv(output / "retained_anchors.tsv", sep="\t", index=False)
    cpm = abundance / totals[:,None] * 1e6
    pd.DataFrame(cpm, index=pd.Index(labels.RNALIST_INDEX), columns=genes).to_csv(output / "rna_cpm.tsv.gz", sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", required=True, type=Path)
    parser.add_argument("--anchors", required=True, type=Path)
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--raw-matrix", type=Path, help="Original matrix.mtx and barcodes.tsv for the UMI gate")
    parser.add_argument("--compartment", choices=["all", "tumor"], required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    prepare(args.cells, args.anchors, args.matrix, args.out, args.compartment, args.raw_matrix)
