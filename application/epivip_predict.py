import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader


def parse_args():
    parser = argparse.ArgumentParser(description="epiVIP prediction and ranking")
    parser.add_argument("--base-dir", default=os.environ.get("epiVIP_BASE_DIR"), help="Repository base directory.")
    parser.add_argument("--input-file", required=True, help="Input peptide table (neoantigen or evaluation).")
    parser.add_argument("--reference-file", default=None, help="Reference peptide table for normalization/ranking.")
    parser.add_argument(
        "--hla",
        default=None,
        help="Optional comma-separated HLA alleles to use for reference filtering. "
        "If not set, uses all alleles from input-file HLA_MIN.",
    )
    parser.add_argument("--skip-reference-normalization", action="store_true", help="Do prediction-only evaluation without reference ranking.")
    parser.add_argument("--output-file", required=True, help="Output TSV filename.")
    parser.add_argument(
        "--model-path",
        default=None,
        help="Path to a torch model. If not set, defaults are chosen by --sample-type.",
    )
    parser.add_argument(
        "--sample-type",
        default="sample",
        choices=["sample", "cell_line"],
        help="Sample category used to select the default model path when --model-path is not provided.",
    )
    parser.add_argument(
        "--rna-matrix",
        default=None,
        help="Gene expression TPM matrix (rows=RNALIST_INDEX). Transformed internally with log2(TPM+1).",
    )
    parser.add_argument("--rna-gene-list", default=None, help="RNA feature list. Default: data/reference/gene_name_antigen_filtered.txt")
    parser.add_argument("--sample-column", default="SAMPLE_NAME", help="Sample column name.")
    parser.add_argument("--use-rna", action="store_true", help="Model expects RNA features.")
    parser.add_argument("--use-flank", type=int, default=0, help="Flank residues used by the model.")
    return parser.parse_args()


def normalize_hla(series: pd.Series) -> pd.Series:
    normalized = series.astype(str).str.replace("*", "", regex=False)
    normalized = normalized.str.replace("HLA-", "", regex=False)
    normalized = normalized.str.replace("HLA", "", regex=False)
    normalized = normalized.str.strip()
    normalized = "HLA-" + normalized
    return normalized.str.replace("HLA--", "HLA-", regex=False)


def ensure_flanks(df: pd.DataFrame, flank_len: int) -> pd.DataFrame:
    out = df.copy()
    if flank_len <= 0:
        out["START_FLANK"] = out.get("START_FLANK", "")
        out["END_FLANK"] = out.get("END_FLANK", "")
        return out
    flank_value = "-" * flank_len
    out["START_FLANK"] = out.get("START_FLANK", flank_value)
    out["END_FLANK"] = out.get("END_FLANK", flank_value)
    return out


def format_standard(df: pd.DataFrame, sample_column: str) -> pd.DataFrame:
    required = {"PEP_SEQ", "GENE_NAME", "HLA_MIN", "HLA_MIN_RANK"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    out = df.rename(columns={sample_column: "SAMPLE_NAME"}).copy()
    if "SAMPLE_NAME" not in out.columns:
        out["SAMPLE_NAME"] = "sample"
    if "RNALIST_INDEX" not in out.columns:
        out["RNALIST_INDEX"] = out["SAMPLE_NAME"]
    out["HLA_MIN"] = normalize_hla(out["HLA_MIN"])
    return out


def _choose_alias(df: pd.DataFrame, canonical: str, aliases: list[str]) -> pd.DataFrame:
    if canonical in df.columns:
        return df
    present = [col for col in aliases if col in df.columns]
    if not present:
        return df
    if len(present) == 1:
        return df.rename(columns={present[0]: canonical})

    first = present[0]
    for col in present[1:]:
        if not df[first].equals(df[col]):
            raise ValueError(f"Conflicting columns for {canonical}: {present}")
    return df.rename(columns={first: canonical})


def format_input(df: pd.DataFrame, sample_column: str) -> pd.DataFrame:
    out = df.copy()
    if sample_column in out.columns and sample_column != "SAMPLE_NAME":
        out = out.rename(columns={sample_column: "SAMPLE_NAME"})

    alias_groups = {
        "PEP_SEQ": ["MT Epitope Seq"],
        "GENE_NAME": ["SOURCE_NAME", "Gene Name"],
        "HLA_MIN": ["HLA Allele"],
        "HLA_MIN_RANK": ["Best MT Percentile", "NetMHCpan MT Percentile"],
        "TPM": ["TPM_ORI", "Gene Expression", "Transcript Expression"],
    }
    for canonical, aliases in alias_groups.items():
        out = _choose_alias(out, canonical, aliases)

    return format_standard(out, "SAMPLE_NAME")


def read_gene_list(path: Path) -> list[str]:
    genes = [line.strip() for line in path.read_text().splitlines() if line.strip()]
    if not genes:
        raise ValueError(f"Empty gene list: {path}")
    return genes


def load_rna_raw_matrix(rna_matrix_path: str, expected_index: pd.Index) -> pd.DataFrame:
    rna = pd.read_table(rna_matrix_path, index_col=0)
    rna.index = rna.index.astype(str)
    rna.columns = rna.columns.astype(str)

    expected_index = pd.Index(expected_index).astype(str)
    if not expected_index.isin(rna.index).any() and expected_index.isin(rna.columns).any():
        rna = rna.transpose()
    rna = rna.loc[:, ~rna.columns.duplicated()]
    rna = rna.apply(pd.to_numeric, errors="coerce").fillna(0)
    return rna


def prepare_model_rna_matrix(rna_raw: pd.DataFrame, expected_index: pd.Index, rna_genes: list[str]) -> pd.DataFrame:
    rna = rna_raw.reindex(pd.Index(expected_index).astype(str)).fillna(0)
    rna = rna.reindex(columns=rna_genes, fill_value=0).fillna(0)
    return np.log2(rna.astype(float) + 1)


def attach_tpm_from_rna(df: pd.DataFrame, rna_raw: pd.DataFrame, label: str) -> pd.DataFrame:
    out = df.copy()
    if "TPM" in out.columns:
        print(f"[epiVIP] Warning: {label} already has TPM. Overwriting from --rna-matrix.")

    out["RNALIST_INDEX"] = out["RNALIST_INDEX"].astype(str)
    rna_raw = rna_raw.copy()
    rna_raw.index = rna_raw.index.astype(str)
    rna_raw.columns = rna_raw.columns.astype(str)

    missing_idx = ~out["RNALIST_INDEX"].isin(rna_raw.index)
    if missing_idx.any():
        if rna_raw.shape[0] == 1:
            fallback_idx = str(rna_raw.index[0])
            out.loc[missing_idx, "RNALIST_INDEX"] = fallback_idx
            print(
                f"[epiVIP] Warning: {label} has RNALIST_INDEX values not found in --rna-matrix. "
                f"Using the only available RNA sample: {fallback_idx}."
            )
        else:
            print(
                f"[epiVIP] Warning: {label} has RNALIST_INDEX values not found in --rna-matrix. "
                "Missing rows will use TPM=0."
            )

    exploded = out[["RNALIST_INDEX", "GENE_NAME"]].copy()
    exploded["row_id"] = np.arange(out.shape[0])
    exploded["GENE_NAME"] = exploded["GENE_NAME"].fillna("").astype(str).str.split(";")
    exploded = exploded.explode("GENE_NAME")
    exploded["GENE_NAME"] = exploded["GENE_NAME"].astype(str).str.strip()
    exploded = exploded[exploded["GENE_NAME"] != ""]

    if exploded.empty:
        out["TPM"] = 0.0
        return out

    needed_genes = exploded["GENE_NAME"].unique().tolist()
    rna_sub = rna_raw.reindex(columns=needed_genes, fill_value=0)
    rna_long = (
        rna_sub.stack()
        .rename("TPM_RAW")
        .reset_index()
        .rename(columns={"level_0": "RNALIST_INDEX", "level_1": "GENE_NAME"})
    )

    merged = exploded.merge(rna_long, on=["RNALIST_INDEX", "GENE_NAME"], how="left")
    tpm_raw = merged.groupby("row_id")["TPM_RAW"].sum().reindex(range(out.shape[0]), fill_value=0.0)
    out["TPM"] = np.log2(tpm_raw.to_numpy(dtype=float) + 1.0)
    return out


def align_rna_to_model(model, rna_df: pd.DataFrame) -> pd.DataFrame:
    rna_size = None
    if hasattr(model, "rna_scaler") and hasattr(model.rna_scaler, "mean"):
        rna_size = int(model.rna_scaler.mean.numel())
    elif hasattr(model, "rna_size"):
        rna_size = int(model.rna_size)

    if rna_size is None:
        return rna_df

    out = rna_df.copy()
    if out.shape[1] > rna_size:
        out = out.iloc[:, :rna_size]
    elif out.shape[1] < rna_size:
        for idx in range(rna_size - out.shape[1]):
            out[f"PAD_{idx+1}"] = 0.0
    return out


def predict_single(model, df: pd.DataFrame, rna_list: pd.DataFrame, use_rna: bool, use_flank: int):
    from model.data import SinglePepDataset
    from model.train_epoch import run_model_forward

    dataset = SinglePepDataset(
        df,
        rna_list,
        gene_list=None,
        test=True,
        pep_counts_colname=None,
        useRNA=use_rna,
        useSourceRNA=True,
        useHLA=True,
        useFlank=use_flank,
        useGene=False,
    )
    loader = DataLoader(dataset, batch_size=512, shuffle=False, pin_memory=True)
    preds = []
    device = next(model.parameters()).device

    with torch.no_grad():
        for inputs in loader:
            data = {
                "sequence_encoded": inputs["sequence_encoded"].to(device),
                "segment_embedding": inputs["segment_embedding"].to(device),
                "rna_tpm": inputs.get("rna_tpm").to(device) if inputs.get("rna_tpm") is not None else None,
                "rna_data": inputs.get("rna_data").to(device) if use_rna else None,
                "sample_type": inputs.get("sample_type"),
                "solid": inputs.get("solid"),
            }
            pred_batch = run_model_forward(model, data).detach().cpu().numpy()
            preds.extend(pred_batch if pred_batch.ndim > 0 else [pred_batch.item()])

    out = df.copy()
    out["PRED"] = np.array(preds)
    return out


def resolve_model_path(base_dir: Path, model_path_arg: str | None, sample_type: str) -> Path:
    if model_path_arg:
        return Path(model_path_arg)

    default_models = {
        "sample": "WholeCompare_v3_0305fpnew_morevalid_lr0.0001_bs256_wd1e-06_best_loss_sample.pth",
        "cell_line": "WholeCompare_v3_0305fpnew_morevalid_lr0.0001_bs256_wd1e-06_best_loss_cell_line.pth",
    }
    resolved = base_dir / "model" / default_models[sample_type]
    if not resolved.exists():
        raise ValueError(f"Default model not found: {resolved}")
    return resolved


def resolve_hla_types(hla_arg: str | None, input_df: pd.DataFrame) -> list[str]:
    if hla_arg:
        hla = [x.strip() for x in hla_arg.split(",") if x.strip()]
    else:
        hla = input_df["HLA_MIN"].dropna().astype(str).unique().tolist()
    if not hla:
        raise ValueError("No HLA alleles found. Provide --hla or ensure input-file has HLA_MIN.")
    hla = normalize_hla(pd.Series(hla)).dropna().astype(str).tolist()
    return sorted(dict.fromkeys(hla))


def load_reference_netmhcpan_matrix(reference_file: str) -> pd.DataFrame:
    ref = pd.read_table(reference_file)
    ref_idx = pd.read_table(reference_file, index_col=0)
    hla_cols = [c for c in ref.columns if str(c).startswith("HLA-")]
    hla_cols_idx = [c for c in ref_idx.columns if str(c).startswith("HLA-")]

    if {"PEP_SEQ", "GENE_NAME"}.issubset(ref.columns) and hla_cols:
        out = ref[["PEP_SEQ", "GENE_NAME"] + hla_cols].copy()
        out["PEP_SEQ"] = out["PEP_SEQ"].astype(str)
        out["GENE_NAME"] = out["GENE_NAME"].astype(str)
        out.index = out["PEP_SEQ"] + "_" + out["GENE_NAME"]
        out = out.drop(columns=["PEP_SEQ", "GENE_NAME"])
        out = out.apply(pd.to_numeric, errors="coerce")
        out = out.loc[:, ~out.columns.duplicated()]
        return out

    if hla_cols_idx:
        out = ref_idx[hla_cols_idx].copy()
        out.index = out.index.astype(str)
        out = out.apply(pd.to_numeric, errors="coerce")
        out = out.loc[:, ~out.columns.duplicated()]
        return out

    if hla_cols:
        out = ref[hla_cols].copy()
        out.index = ref.index.astype(str)
        out = out.apply(pd.to_numeric, errors="coerce")
        out = out.loc[:, ~out.columns.duplicated()]
        return out

    raise ValueError(
        "reference-file does not contain allele-specific columns (HLA-...). "
        "Provide a reference matrix with HLA allele columns. "
        "If alleles are missing, run preprocess/run_netmhcpan.py to include them."
    )


def process_ref_v3(hlatype: list[str], ref_gene_netmhcpan: pd.DataFrame) -> pd.DataFrame:
    sample_ref = ref_gene_netmhcpan.loc[:, hlatype].copy()
    sample_ref["HLA_MIN_RANK"] = sample_ref.min(axis=1)
    sample_ref["HLA_MIN"] = sample_ref.idxmin(axis=1)
    sample_ref = sample_ref[sample_ref["HLA_MIN_RANK"] < 2].copy()

    sample_ref["PEP_SEQ"] = sample_ref.index.astype(str).str.split("_").str[0]
    sample_ref["GENE_NAME"] = sample_ref.index.astype(str).str.split("_").str[1]

    sample_ref = sample_ref[["GENE_NAME", "PEP_SEQ", "HLA_MIN", "HLA_MIN_RANK"]].drop_duplicates()
    sample_ref["GENE_NAME"] = sample_ref["GENE_NAME"].astype(str)
    sample_ref["GENE_NAME"] = sample_ref.groupby(["PEP_SEQ", "HLA_MIN", "HLA_MIN_RANK"])["GENE_NAME"].transform(
        lambda x: ";".join(sorted(set(x)))
    )
    sample_ref = sample_ref.drop_duplicates().reset_index(drop=True)
    sample_ref["Antigen"] = "REF_" + sample_ref["HLA_MIN"] + "_" + sample_ref["PEP_SEQ"] + "_" + sample_ref["GENE_NAME"]
    return sample_ref


def build_reference_from_process_ref_v3(reference_file: str, hlatype: list[str]) -> pd.DataFrame:
    ref_gene_netmhcpan = load_reference_netmhcpan_matrix(reference_file)
    missing_hla = [h for h in hlatype if h not in ref_gene_netmhcpan.columns]
    if missing_hla:
        missing_join = ",".join(missing_hla)
        raise ValueError(
            f"Missing HLA alleles in reference-file: {missing_join}. "
            "Please run preprocess/run_netmhcpan.py to include these allele(s), "
            "then rebuild/reference-file and rerun."
        )

    ref_df = process_ref_v3(hlatype, ref_gene_netmhcpan)
    if ref_df.empty:
        raise ValueError("process_ref_v3 returned empty reference set. Check reference-file content and HLA coverage.")
    return ref_df


def compute_visibility_against_reference(input_pred: pd.DataFrame, ref_pred: pd.DataFrame) -> pd.DataFrame:
    if ref_pred.empty:
        raise ValueError("Reference file has no rows after preprocessing.")
    ref_scores = np.sort(ref_pred["PRED"].astype(float).to_numpy())
    neo_scores = input_pred["PRED"].astype(float).to_numpy()
    rank = np.searchsorted(ref_scores, neo_scores, side="right")

    out = input_pred.copy()
    out["Rank"] = rank
    out["Ref_num"] = ref_scores.shape[0]
    out["Visibility_ref"] = rank / ref_scores.shape[0]
    return out


def main():
    args = parse_args()
    base_dir = Path(args.base_dir or Path(__file__).resolve().parents[1]).resolve()
    os.environ.setdefault("epiVIP_BASE_DIR", str(base_dir))
    sys.path.insert(0, str(base_dir))

    from model.ranking import load_model_checkpoint

    input_df = pd.read_table(args.input_file)
    input_df = format_input(input_df, args.sample_column)
    input_df = ensure_flanks(input_df, args.use_flank)
    input_df["Antigen"] = (
        "INPUT_" + input_df["HLA_MIN"].astype(str) + "_" + input_df["PEP_SEQ"].astype(str) + "_" + input_df["GENE_NAME"].astype(str)
    )

    do_reference_norm = bool(args.reference_file) and (not args.skip_reference_normalization)
    ref_df = None
    if do_reference_norm:
        hlatype = resolve_hla_types(args.hla, input_df)
        ref_df = build_reference_from_process_ref_v3(args.reference_file, hlatype)
        ref_df["SAMPLE_NAME"] = "reference"
        # Reference is sample-agnostic; use the first input RNALIST_INDEX for TPM attachment.
        ref_index = input_df["RNALIST_INDEX"].astype(str).iloc[0] if input_df.shape[0] > 0 else "sample"
        ref_df["RNALIST_INDEX"] = ref_index
        ref_df = ensure_flanks(ref_df, args.use_flank)
    elif not args.skip_reference_normalization:
        raise ValueError("Provide --reference-file for ranking, or use --skip-reference-normalization for evaluation.")

    model_path = resolve_model_path(base_dir, args.model_path, args.sample_type)
    model, device = load_model_checkpoint(str(model_path))
    model.to(device)
    model.eval()

    if args.use_rna:
        if not args.rna_matrix:
            raise ValueError("--rna-matrix is required when --use-rna is set.")
        rna_gene_path = Path(args.rna_gene_list) if args.rna_gene_list else (base_dir / "data" / "reference" / "gene_name_antigen_filtered.txt")
        rna_genes = read_gene_list(rna_gene_path)
        expected_index = pd.Index(input_df["RNALIST_INDEX"].unique()).astype(str)
        if ref_df is not None:
            expected_index = expected_index.union(pd.Index(ref_df["RNALIST_INDEX"].unique()).astype(str))
        rna_raw = load_rna_raw_matrix(args.rna_matrix, expected_index)
        input_df = attach_tpm_from_rna(input_df, rna_raw, "input")
        if ref_df is not None:
            ref_df = attach_tpm_from_rna(ref_df, rna_raw, "reference")
        rna_list = prepare_model_rna_matrix(rna_raw, expected_index, rna_genes)
        rna_list = align_rna_to_model(model, rna_list)
    else:
        if "TPM" not in input_df.columns:
            raise ValueError("TPM is required in input-file when --use-rna is not set.")
        input_df["TPM"] = pd.to_numeric(input_df["TPM"], errors="coerce").fillna(0.0)
        if ref_df is not None:
            if "TPM" not in ref_df.columns:
                raise ValueError("TPM is required in reference-file when --use-rna is not set.")
            ref_df["TPM"] = pd.to_numeric(ref_df["TPM"], errors="coerce").fillna(0.0)
        expected_index = pd.Index(input_df["RNALIST_INDEX"].unique()).astype(str)
        if ref_df is not None:
            expected_index = expected_index.union(pd.Index(ref_df["RNALIST_INDEX"].unique()).astype(str))
        rna_list = pd.DataFrame(index=expected_index)

    output_file = Path(args.output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    input_pred = predict_single(model, input_df, rna_list, args.use_rna, args.use_flank)

    if not do_reference_norm:
        input_pred.to_csv(output_file, sep="\t", index=False)
        return

    ref_pred = predict_single(model, ref_df, rna_list, args.use_rna, args.use_flank)
    ranked = compute_visibility_against_reference(input_pred, ref_pred)
    ranked.to_csv(output_file, sep="\t", index=False)


if __name__ == "__main__":
    main()
