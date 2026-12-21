"""Prepare HCT116 profiles and the peptide embedding from the source data."""

import numpy as np
import pandas as pd


CONDITIONS = ("Non-Targeting", "PSME4")
PERTURB_SEQ = "HCT116_filtered_dual_guide_cells.h5ad"


def pseudobulk_cpm(path):
    from anndata import read_h5ad

    data = read_h5ad(path, backed="r")
    try:
        counts = pd.DataFrame(0.0, index=list(CONDITIONS), columns=data.var_names)
        targets = data.obs["gene_target"].to_numpy()
        matrix = data.X
        for condition in CONDITIONS:
            indices = np.flatnonzero(targets == condition)
            if not len(indices):
                raise ValueError(f"The HCT116 matrix contains no cells for {condition}")
            for start in range(0, len(indices), 2048):
                rows = matrix[indices[start : start + 2048], :]
                counts.loc[condition] += np.asarray(rows.sum(axis=0, dtype=np.float64)).ravel()
    finally:
        data.file.close()

    library_size = counts.sum(axis=1)
    if (library_size <= 0).any():
        raise ValueError("Expected positive HCT116 pseudobulk library sizes")
    return counts.div(library_size, axis=0) * 1e6


def peptide_embedding(peptides):
    from Bio.Align import substitution_matrices
    from sklearn.manifold import TSNE
    from threadpoolctl import threadpool_limits

    sequences = pd.Index(peptides.unique()).sort_values()
    if (sequences.str.len() != 9).any():
        raise ValueError("The HCT116 embedding uses nine-mers")
    blosum = substitution_matrices.load("BLOSUM62")
    alphabet = list(blosum.alphabet)
    positions = np.array(
        [[alphabet.index(residue) for residue in peptide] for peptide in sequences]
    )
    # GIANA SeqComparison uses BLOSUM62 capped at four.
    substitution = np.minimum(np.asarray(blosum), 4)
    scores = np.zeros((len(sequences), len(sequences)))
    for residue_ids in positions.T:
        scores += substitution[residue_ids[:, None], residue_ids]
    distances = scores.max() - scores
    # Use the fixed t-SNE seed with scikit-learn 1.7.0.
    with threadpool_limits(limits=1, user_api="openmp"):
        coordinates = TSNE(metric="precomputed", init="random", random_state=42).fit_transform(distances)
    return pd.DataFrame({"PEP_SEQ": sequences, "tSNE1": coordinates[:, 0], "tSNE2": coordinates[:, 1]})
