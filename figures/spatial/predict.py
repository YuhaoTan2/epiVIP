"""Rebuild fixed-radius candidate and matched reference predictions from SCP3667."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmread
from scipy.spatial import cKDTree

from figures.common.scoring import Scorer
from figures.common.tables import read, write_table
from figures.spatial.pseudobulk import nucleus_umi_totals

REFERENCE_RANKS = Path(__file__).resolve().parents[1] / "common/ref3_el_ranks.tsv.gz"
ANCHOR = ["sample", "anchor_cell"]
CANDIDATE = [*ANCHOR, "gene", "protein_change", "peptide", "hla"]
# Use a single fixed-radius candidate set per slide for these two slides.
RECOVERED_ONLY = {"MEL_2_B", "OV_1"}


def anchor_geometry(cells, candidates, raw_totals):
    anchor_rows = []
    members = []
    for sample, rows in candidates[ANCHOR].drop_duplicates().groupby("sample", sort=False):
        slide = cells.loc[cells["sample"].eq(sample)]
        xy = slide.loc[:, ["X", "Y"]]
        tree = cKDTree(xy)
        centers = xy.loc[rows.anchor_cell]
        nearest_25 = tree.query(centers, k=[min(25, len(slide))])[0][:, 0]
        for anchor, distance, local in zip(rows.anchor_cell, nearest_25, tree.query_ball_point(centers, r=250)):
            if len(local) < 15:
                continue
            neighbors = slide.iloc[local]
            raw_umi = raw_totals.loc[neighbors.barcode].sum() if raw_totals is not None else np.nan
            historical = sample not in RECOVERED_ONLY and distance <= 300
            anchor_rows.append((sample, anchor, len(local), raw_umi, historical))
            members.append(neighbors.index.to_numpy())
    columns = [*ANCHOR, "n_fixed_area_nuclei", "true_raw_UMI", "historical"]
    return pd.DataFrame(anchor_rows, columns=columns), members


def make_membership(cells, members, barcodes, tumor_only):
    positions = pd.Index(barcodes).get_indexer(cells.barcode)
    barcode_positions = pd.Series(positions, index=cells.index)
    rows, columns = [], []
    for profile, neighbors in enumerate(members):
        if tumor_only:
            neighbors = neighbors[cells.loc[neighbors, "cell_type"].eq("Tumor").to_numpy()]
        match = barcode_positions.loc[neighbors].to_numpy()
        if len(match) == 0 or (match < 0).any():
            raise ValueError("A retained anchor lacks nuclei matched to the processed matrix")
        rows.extend([profile] * len(match))
        columns.extend(match)
    return sparse.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(members), len(barcodes)))


def reference_input(template, expression, profile_id):
    reference = template.assign(SAMPLE_NAME=profile_id, RNALIST_INDEX=profile_id)
    genes = reference[["PEP_SEQ", "GENE_NAME"]].assign(GENE_NAME=reference.GENE_NAME.str.split(";"))
    genes = genes.explode("GENE_NAME")
    # Original reference preparation aggregates expression by peptide sequence.
    genes["cpm"] = genes.GENE_NAME.map(expression).fillna(0)
    reference["TPM"] = np.log2(reference.PEP_SEQ.map(genes.groupby("PEP_SEQ").cpm.sum()) + 1)
    return reference


def score_candidates(scorer, candidates, templates, pooled, genes, compartment):
    output = []
    for (sample, anchor), rows in candidates.groupby(ANCHOR, sort=False):
        position = rows.profile_index.iat[0]
        counts = pooled[position]
        if not np.isfinite(counts).all() or counts.sum() <= 0:
            raise ValueError(f"Invalid pooled expression for {sample}, anchor {anchor}")
        expression = pd.Series(counts / counts.sum() * 1e6, index=genes)
        profile_id = f"{sample}__fixed250_anchor_{anchor}"
        target = rows.assign(
            SAMPLE_NAME=profile_id, RNALIST_INDEX=profile_id,
            PEP_SEQ=rows.peptide, HLA_MIN=rows.hla, HLA_MIN_RANK=rows.netmhcpan_el_rank, GENE_NAME=rows.gene,
            TPM=np.log2(rows.gene.map(expression) + 1),
        )
        key = (sample, rows.historical.iat[0]) if compartment == "all" else sample
        reference = reference_input(templates[key], expression, profile_id)
        scored = scorer.score(target, expression.to_frame(profile_id).T,
                              reference=reference, preserve_tpm=True)
        output.append(scored.assign(target_epivip_raw=scored.PRED,
                                    epivip_abundance_visibility_ref=scored.Visibility_ref,
                                    reference_n=len(reference), prediction_compartment=compartment))
    return pd.concat(output, ignore_index=True).drop(columns=["profile_index"])


def prepare(cells_file, candidates_file, processed_dir, raw_dir, output, tumor_only=False, raw_totals=None):
    cells = read(cells_file).set_index("anchor_cell", verify_integrity=True)
    if not cells.barcode.is_unique:
        raise ValueError("SCP3667 coordinate barcodes must be unique")
    candidates = read(candidates_file)
    if candidates.duplicated(CANDIDATE).any():
        raise ValueError("Expected unique spatial candidate pMHCs per anchor")
    if raw_totals is None and raw_dir is not None:
        raw_totals = nucleus_umi_totals(raw_dir)
    if raw_totals is not None:
        raw_totals = raw_totals.reindex(cells.barcode)
        if raw_totals.isna().any():
            raise ValueError("SCP3667 coordinate barcodes are missing from the raw matrix")
    geometry, members = anchor_geometry(cells, candidates, raw_totals)

    barcodes = pd.read_table(processed_dir / "processed_barcodes.tsv", header=None)[0]
    genes = pd.Index(pd.read_table(processed_dir / "processed_features.tsv", header=None)[1])
    if not barcodes.is_unique or not genes.is_unique:
        raise ValueError("Expected unique processed matrix gene and barcode keys")
    expression = mmread(processed_dir / "processed_matrix.mtx").T.tocsr()
    if expression.shape != (len(barcodes), len(genes)):
        raise ValueError("Processed matrix dimensions do not match its index files")
    membership = make_membership(cells, members, barcodes, tumor_only=False)
    pooled_sparse = membership @ expression
    # Apply the 50,000-count threshold to the processed expression matrix.
    # True raw UMI totals are retained separately.
    geometry["raw_umi_total"] = np.asarray(pooled_sparse.sum(axis=1)).ravel().astype(np.int64)
    gated = geometry.raw_umi_total.gt(50_000)
    kept = geometry.loc[gated].assign(profile_index=np.arange(gated.sum()))
    if kept.empty:
        raise ValueError("No anchors passed the 50,000 processed-count threshold")
    pooled = pooled_sparse[gated.to_numpy()].toarray()
    del pooled_sparse, membership
    eligible = candidates.merge(geometry, on=ANCHOR, validate="many_to_one")
    candidates = candidates.merge(kept, on=ANCHOR, validate="many_to_one")
    tumor_pooled = None
    if tumor_only:
        selected_members = [members[index] for index in kept.index]
        tumor_pooled = (make_membership(cells, selected_members, barcodes, tumor_only=True) @ expression).toarray()
    del expression

    scorer = Scorer("sample")
    ranks = scorer.app.load_reference_netmhcpan_matrix(REFERENCE_RANKS)
    all_templates = {key: scorer.app.process_ref_v3(sorted(rows.hla.unique()), ranks)
                     for key, rows in eligible.groupby(["sample", "historical"], sort=False)}
    output.mkdir(parents=True, exist_ok=True)
    predicted = score_candidates(scorer, candidates, all_templates, pooled, genes, "all")
    write_table(output, predicted, "candidate_predictions.tsv")
    if tumor_only:
        tumor_templates = {sample: scorer.app.process_ref_v3(sorted(rows.hla.unique()), ranks)
                           for sample, rows in candidates.groupby("sample", sort=False)}
        tumor_predicted = score_candidates(scorer, candidates, tumor_templates, tumor_pooled, genes, "tumor")
        write_table(output, tumor_predicted, "candidate_predictions_tumor.tsv")
    return predicted


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--processed-matrix", type=Path, required=True)
    parser.add_argument("--raw-matrix", type=Path, help="Also report true raw UMI totals")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tumor-only", action="store_true", help="Also score tumor-only expression")
    args = parser.parse_args()
    prepare(args.cells, args.candidates, args.processed_matrix, args.raw_matrix, args.out, args.tumor_only)
