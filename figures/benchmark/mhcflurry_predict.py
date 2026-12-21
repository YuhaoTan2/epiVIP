"""Run the official flanked presentation ensemble in its TensorFlow environment."""

import os
import sys

import mhcflurry
import numpy as np
import pandas as pd
import tensorflow as tf


def main(source, target):
    if mhcflurry.__version__ != "2.0.6":
        raise ValueError("Install MHCflurry 2.0.6 for the Figure 3 comparator.")
    np.random.seed(1)
    tf.random.set_seed(1)
    model_dir = os.environ.get("EPIVIP_MHCFLURRY_MODELS")
    model = mhcflurry.Class1PresentationPredictor.load(model_dir)
    affinity = model.affinity_predictor
    pan_models = affinity.optimization_info.get("num_pan_models_merged", len(affinity.neural_networks))
    if pan_models != 10 or len(model.processing_predictor_with_flanks.models) != 8:
        raise ValueError("Use the official MHCflurry 2.0.0 presentation20200611 model release.")
    inputs = pd.read_csv(source, sep="\t")
    allele_groups = {allele: [allele] for allele in sorted(set(inputs.allele))}
    scores = model.predict(
        peptides=inputs.pep.to_list(),
        alleles=allele_groups,
        sample_names=inputs.allele.to_list(),
        n_flanks=inputs.n_flank.to_list(),
        c_flanks=inputs.c_flank.to_list(),
        verbose=0,
        throw=True,
    ).sort_values("peptide_num", ignore_index=True)
    if (not scores.peptide_num.equals(pd.Series(inputs.index))
            or not scores.peptide.equals(inputs.pep) or not scores.best_allele.equals(inputs.allele)
            or not scores.presentation_score.between(0, 1).all()):
        raise ValueError("MHCflurry output does not match the input peptide and assigned HLA rows.")
    inputs.assign(score=scores.presentation_score).to_csv(target, sep="\t", index=False)


if __name__ == "__main__":
    main(*sys.argv[1:])
