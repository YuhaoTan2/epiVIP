"""Score matched study inputs with the released epiVIP checkpoints."""

from pathlib import Path
import os

import numpy as np
import pandas as pd

REPOSITORY = Path(__file__).resolve().parents[2]


class Scorer:
    def __init__(self, sample_type, checkpoint=None, *, model=None):
        os.environ.setdefault("epiVIP_BASE_DIR", str(REPOSITORY))
        from application import epivip_predict as app
        from model.ranking import load_model_checkpoint

        self.app = app
        if model is None:
            model, _ = load_model_checkpoint(str(app.resolve_model_path(REPOSITORY, checkpoint, sample_type)))
        self.model = model.eval()
        self.genes = app.read_gene_list(REPOSITORY / "data/reference/gene_name_antigen_filtered.txt")

    def score(self, peptides, rna_file, *, reference=None, preserve_tpm=False):
        app = self.app
        df = app.format_input(peptides, "SAMPLE_NAME").reset_index(drop=True)
        profiles = pd.Index(df.RNALIST_INDEX.astype(str).unique())
        rna = rna_file if isinstance(rna_file, pd.DataFrame) else app.load_rna_raw_matrix(rna_file, profiles)
        rna = rna.rename_axis(index="RNALIST_INDEX", columns="GENE_NAME")
        missing = profiles.difference(rna.index)
        if len(missing):
            raise ValueError(f"{len(missing)} required RNA profiles were absent from the expression matrix.")
        model_rna = app.align_rna_to_model(self.model, app.prepare_model_rna_matrix(rna, profiles, self.genes))
        if not preserve_tpm:
            df = app.attach_tpm_from_rna(df, rna, "input")
        elif "TPM" not in df or not np.isfinite(df.TPM).all():
            raise ValueError("Provide finite source-expression TPM from the original processed input.")
        scored = app.predict_single(self.model, app.ensure_flanks(df, 0), model_rna, True, 0)
        if reference is None:
            return scored

        scored["Visibility_ref"] = np.nan
        for profile, indices in scored.groupby("RNALIST_INDEX").groups.items():
            selected = reference.loc[reference.RNALIST_INDEX.eq(profile)]
            if selected.empty:
                raise ValueError("Missing original reference peptides for a scored RNA profile.")
            ref = app.format_input(selected, "SAMPLE_NAME").reset_index(drop=True)
            if not preserve_tpm:
                ref = app.attach_tpm_from_rna(ref, rna, "reference")
            elif "TPM" not in ref or not np.isfinite(ref.TPM).all():
                raise ValueError("Provide the original source-expression TPM for the reference peptides.")
            ref = app.predict_single(self.model, app.ensure_flanks(ref, 0), model_rna, True, 0)
            ranked = app.compute_visibility_against_reference(scored.loc[indices], ref)
            scored.loc[indices, "Visibility_ref"] = ranked.Visibility_ref.to_numpy()
        return scored

    def score_study(self, directory):
        from figures.common.tables import read

        return self.score(read(directory / "peptides.tsv"), directory / "rna_tpm.tsv",
                          reference=read(directory / "reference.tsv"), preserve_tpm=True)
