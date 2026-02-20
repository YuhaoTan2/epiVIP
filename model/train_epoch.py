import os
import glob
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, pearsonr
import argparse
import time
import pdb
import subprocess
from tqdm import tqdm

import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.optim.lr_scheduler import StepLR
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.metrics import accuracy_score, classification_report
from torch.nn.utils import clip_grad_norm_

epiVIP_BASE_DIR = Path(os.environ.get("epiVIP_BASE_DIR", Path(__file__).resolve().parents[1]))
MODEL_DIR = Path(os.environ.get("EPIVIP_MODEL_DIR", epiVIP_BASE_DIR / "dl_models"))
LOG_DIR = Path(os.environ.get("EPIVIP_LOG_DIR", epiVIP_BASE_DIR / "dl_logs"))
sys.path.append(str(epiVIP_BASE_DIR))


def count_parameters(model):
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params


def check_parameters(model, optimizer):
    # Get all model parameters
    all_model_params = set(model.parameters())

    # Get parameters included in the optimizer
    optimizer_params = set()
    for group in optimizer.param_groups:
        for param in group['params']:
            optimizer_params.add(param)

    # Check for missing or extra parameters
    missing_params = all_model_params - optimizer_params
    extra_params = optimizer_params - all_model_params

    # Print the results
    if not missing_params and not extra_params:
        print("All model parameters are correctly included in the optimizer, with no duplicates or omissions.")
    else:
        if missing_params:
            print(f"Missing Parameters: {missing_params}")
        if extra_params:
            print(f"Extra Parameters: {extra_params}")
        raise ValueError("Mismatch between model parameters and optimizer parameters.")


def param_from_model(model):
    peponly = False
    useHLA = True
    useGene = False
    if "pan" in model:
        useRNA = False
    else:
        useRNA = True
    if "selRNA" in model:
        useSourceRNA = False
    else:
        useSourceRNA = True
    if "Flank" in model:
        useFlank = int(model[-1])
    else:
        useFlank = 0
    print("Using flanking regions:", useFlank)
    compare = True
    return useRNA, useSourceRNA, useHLA, useFlank, useGene, peponly, compare

def get_args(argv=None):
    parser = argparse.ArgumentParser(description="Hyperparameters", allow_abbrev=False)
    parser.add_argument(
        "--model_name",
        type=str,
        default="WholeCompare_v3_0305fpnew_morevalid",
        help="",
    )

    # Model hyperparameters
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size")
    parser.add_argument("--weight_decay", type=float, default=1e-6, help="Weight decay")
    parser.add_argument("--lambda_l1", type=float, default=0, help="L1 regularization")
    parser.add_argument(
        "--pep_counts_colname",
        type=str,
        default="PEP_NORMSET5",
        help="Column name for peptide counts",
    )
    parser.add_argument("--pep_counts_colname_valid", type=str, help="Column name for peptide counts for validation set", default=None)
    parser.add_argument("--train_pairs", type=str, help="SAMPLE_NAME or RNALIST_INDEX or DATASET_NAME", default="SAMPLE_NAME")
    parser.add_argument("--valid_pairs", type=str, help="SAMPLE_NAME or RNALIST_INDEX or DATASET_NAME", default="SAMPLE_NAME")
    parser.add_argument("--use_scheduler", action="store_true", help="Use learning rate scheduler")
    parser.add_argument("--use_rep", action="store_true", help="Use replicates rather than mean")

    parser.add_argument("--expanded_dim", type=int, default=64, help="Dimension of the expanded embedding")
    parser.add_argument("--hla_allele", type=str, default="pan", help="HLA allele")
    parser.add_argument("--split_method", type=str, default="dda0305", help="Method for splitting data")
    parser.add_argument("--suffix", type=str, default="", help="Suffix for the data name")
    parser.add_argument("--useori", action="store_true", help="Use original TPM values")
    parser.add_argument("--no-useori", dest="useori", action="store_false", help="Do not use original TPM values")
    parser.add_argument("--ensemble", type=int, default=None, help="Used for Ensemble model, could be 0-5.")
    parser.add_argument("--consistent", action="store_true", help="Only use consistent data.")
    parser.add_argument("--epochs", type=int, default=1000, help="Number of epochs")
    parser.add_argument("--encoding", type=str, default="onehot")
    parser.add_argument("--gene_type", type=str, default="filtered", help="Gene type for loading data")

    parser.add_argument("-f", "--force", action="store_true", help="Overwrite existing files")
    parser.add_argument("--patient", type=int, default=100, help="Early stopping patience")
    parser.add_argument("--model", type=str, default="WholeCompare_v3", help="Model name")

    parser.add_argument("--use_sample", action="store_true", help="Use sample_type")
    parser.add_argument("--use_solid", action="store_true", help="Use solid")
    parser.add_argument("--batch_corrected", default="", help="Default empty, could be combat, recal, quantile")
    parser.add_argument("--same_hla_seq", action="store_true", help="Only compare within the same HLA")
    parser.add_argument("--use_type", type=str, help="Tumor,Normal,Cell_line,PDX,CDX,Perturbation", default="Tumor,Normal,Cell_line,PDX,CDX")
    # use_type = ["Tumor", "Normal", "Cell_line", "PDX", "CDX"] # Perturbation
    parser.add_argument("--use_sample_solid", type=str, help="Solid,Liquid", default="Solid,Liquid")
    parser.add_argument("--diff", type=float, default=0.0, help="0.5 for PEP_NORMSET5")
    parser.add_argument("--diff_valid", type=float, default=0.5, help="0.5 for PEP_NORMSET5")
    parser.add_argument("--use_neg", type=str, default="", help="Use negative samples in training sets")
    parser.add_argument("--flank", type=int, default=0, help="Use flanking region of peptides")
    # parser.add_argument("--noRNA", action="store_true", help="Do not use RNA")

    parser.set_defaults(useori=True)
    args = parser.parse_args(argv)
    args.model_name = f"{args.model_name}_lr{args.lr}_bs{args.batch_size}"
    if args.weight_decay != 0:
        args.model_name = args.model_name + f"_wd{args.weight_decay}"
    if args.lambda_l1 != 0:
        args.model_name = args.model_name + f"_lasso{args.lambda_l1}"

    if args.hla_allele != "pan":
        args.model_name = f"{args.model_name}_{args.hla_allele}"
    if args.ensemble is not None:
        args.model_name = f"{args.model_name}_{args.ensemble}"
    return args

def l1_regularization(model, lambda_l1):
    l1_penalty = sum(torch.sum(torch.abs(param)) for param in model.parameters() if param.requires_grad)
    return lambda_l1 * l1_penalty


def parse_inputs(inputs, device, idx):
    """
    Extracts tensors from the 'inputs' dictionary for a given index
    (e.g., 1 or 2). Moves them to the specified device if found.
    """
    data = {}
    for key_base in ["sequence_encoded", "hla_min", "rna_tpm", "rna_data", 
                     "segment_embedding", "sample_type", "solid"]:
        key = f"{key_base}{idx}"
        if key in inputs:  # Only store if it exists
            data[key_base] = inputs[key].to(device)
    return data

def run_model_forward(model, data_dict):
    """
    Handles flexible model forward call based on what keys are present
    in data_dict. This function can be adapted to your model's signature.
    """
    # Collect mandatory inputs that your model always expects:
    sequence_encoded = data_dict["sequence_encoded"]
    segment_embedding = data_dict["segment_embedding"]
    # hla_min = data_dict["hla_min"]
    rna_tpm = data_dict.get("rna_tpm", None)
    
    # Optional inputs:
    rna_data = data_dict.get("rna_data", None)
    sample_type = data_dict.get("sample_type", None)
    solid = data_dict.get("solid", None)

    # Example: adapt according to your model's forward definition
    #  e.g.: model(x, seg, hla, rna_tpm, rna_data=None, sample_type=None, solid=None)
    if rna_data is not None and rna_tpm is not None and sample_type is not None and solid is not None:
        out = model(sequence_encoded, segment_embedding, rna_tpm,
                    rna_data, sample_type, solid)
    elif rna_data is not None and rna_tpm is not None and sample_type is None and solid is None:
        out = model(sequence_encoded, segment_embedding, rna_tpm,
                    rna_data)
    elif rna_tpm is None and rna_data is not None:
        out = model(sequence_encoded, segment_embedding, rna_data)
    elif rna_data is None:
        out = model(sequence_encoded, segment_embedding)
    else:
        # You can handle more branches or raise an error if unexpected
        raise NotImplementedError("The combination of inputs is not handled.")
    return out

def training_step(
    model,
    inputs,
    device,
    optimizer,
    criterion,
    lambda_l1=0.0,
):
    """
    One training step: parse inputs, run forward pass (s1 and s2),
    compute the loss, and do a backward pass/optimizer step.
    """
    # Prepare data
    data1 = parse_inputs(inputs, device, idx=1)
    data2 = parse_inputs(inputs, device, idx=2)
    label = inputs["pep_count_gt"].squeeze().to(device)

    optimizer.zero_grad()

    with autocast():
        s1 = run_model_forward(model, data1)
        s2 = run_model_forward(model, data2)

        # Compare the difference s1 - s2; adapt if needed
        loss = criterion(s1 - s2, label)

        # L1 regularization if requested
        if lambda_l1 != 0:
            loss += l1_regularization(model, lambda_l1)

    loss.backward()
    # clip_grad_norm_(model.parameters(), 1.0)  # If desired
    optimizer.step()

    return loss.item()

def validation_step(model, inputs, device, criterion):
    """
    One validation step. Returns model outputs, labels, and loss
    for later aggregation.
    """
    data1 = parse_inputs(inputs, device, idx=1)
    data2 = parse_inputs(inputs, device, idx=2)
    label = inputs["pep_count_gt"].squeeze().to(device)

    s1 = run_model_forward(model, data1)
    s2 = run_model_forward(model, data2)

    loss = criterion(s1 - s2, label)

    # Return raw s1, s2 if you want them, or s1 - s2, or both
    return (s1 - s2).detach().cpu().numpy(), label.cpu().numpy(), loss.item()

def compute_metrics(all_labels, all_preds, metrics):
    """
    Handle different metrics based on a string or callable.
    Extend this to handle multiple metrics if needed.
    """
    if metrics == "accuracy":
        # For classification: threshold or argmax as needed
        preds_bin = (all_preds > 0).astype(int)  # Example threshold
        print(classification_report(all_labels, preds_bin))
        return accuracy_score(all_labels, preds_bin), None  # No prc by default
    elif metrics == "auc":
        # For binary classification with 0/1 labels
        auc_val = roc_auc_score(all_labels, all_preds)
        prc_val = average_precision_score(all_labels, all_preds)
        return auc_val, prc_val
    else:
        # e.g. pearsonr or any other correlation measure that returns (corr, pval)
        corr = metrics(all_labels, all_preds).correlation
        return corr, None

def train_epoch_v3(
    model,
    train_loader,
    optimizer,
    criterion,
    device,
    scheduler=None,
    lambda_l1=0.0
):
    model.train()
    # Print learning rates for debug
    for param_group in optimizer.param_groups:
        print(f"Learning Rate: {param_group['lr']}")

    train_loss = 0.0
    for batch_idx, inputs in enumerate(train_loader):
        loss_val = training_step(
            model=model,
            inputs=inputs,
            device=device,
            optimizer=optimizer,
            criterion=criterion,
            lambda_l1=lambda_l1
        )
        train_loss += loss_val

    train_loss /= len(train_loader)

    # Step the scheduler based on epoch loss
    if scheduler is not None:
        scheduler.step(train_loss)

    return train_loss

def validate_epoch_v3(
    model,
    val_loader,
    criterion,
    device,
    metrics="pearsonr",  # or pass a callable like pearsonr
):
    all_outputs = []
    all_labels = []
    valid_loss = 0.0

    model.eval()

    with torch.no_grad():
        for batch_idx, inputs in enumerate(val_loader):
            preds, labels, loss_val = validation_step(model, inputs, device, criterion)

            valid_loss += loss_val
            all_labels.extend(labels)
            all_outputs.extend(preds)

    all_labels = np.array(all_labels)
    all_outputs = np.array(all_outputs)

    valid_loss /= len(val_loader)

    # Compute metrics
    if metrics == "pearsonr":
        corr_val, _ = compute_metrics(all_labels, all_outputs, pearsonr)
        return valid_loss, corr_val, None
    else:
        # Some other metric (accuracy, auc, etc.)
        corr_val, prc_val = compute_metrics(all_labels, all_outputs, metrics)
        return valid_loss, corr_val, prc_val

def validate_epoch_v31(
    model,
    val_loader,
    criterion,
    device,
    metrics=None,
    pairs_dict=None,
    valid_type=None
):
    """
    Validate model on val_loader:
      1. Spearman correlation per sample (all points).
      2. AUC from the pairs in pairs_dict that meet abs(label_diff) > 0.5.
      3. Also compute the same metrics restricted to sample_type in [0,1] (sample)
         and in [2,3,4] (cell_line).
      4. Then compute "combined" metrics:
         - combined_sample = 0.8*(sample metric) + 0.2*(cell_line metric)
         - combined_cell_line = 0.8*(cell_line metric) + 0.2*(sample metric)
    """
    model.eval()

    all_outputs = []
    all_labels = []
    all_sample_names = []

    with torch.no_grad():
        for batch_idx, inputs in enumerate(val_loader):
            data1 = parse_inputs(inputs, device, idx="")
            preds_t = run_model_forward(model, data1)  # [batch_size]
            
            # Move to CPU NumPy
            preds = preds_t.detach().cpu().numpy()
            labs = inputs["pep_count"].squeeze().detach().cpu().numpy()

            all_outputs.extend(preds)
            all_labels.extend(labs)
            all_sample_names.extend(inputs["sample_name"])

    all_outputs = np.array(all_outputs)
    all_labels = np.array(all_labels)
    all_sample_names = np.array(all_sample_names)

    # Convert valid_type into a dict: sample_name -> sample_type
    # so we can quickly look up the sample_type
    # e.g. valid_type is a DataFrame with columns [SAMPLE_NAME, Sample_type, Solid, ...]
    name_to_type = dict(zip(valid_type["SAMPLE_NAME"], valid_type["Sample_type"]))

    # We will collect metrics per-sample, then average over samples
    unique_names = np.unique(all_sample_names)

    # Arrays to hold single-sample metrics over the entire set
    sample_corrs_all = []
    sample_losses_all = []
    sample_aucs_all = []

    # We'll also separate them by subset
    sample_corrs_sub_sample = []
    sample_losses_sub_sample = []
    sample_aucs_sub_sample = []

    sample_corrs_sub_cell_line = []
    sample_losses_sub_cell_line = []
    sample_aucs_sub_cell_line = []

    for name in unique_names:
        mask = (all_sample_names == name)
        lbl_sub = all_labels[mask]
        pred_sub = all_outputs[mask]

        # Correlation
        if len(lbl_sub) > 1:
            corr, _ = spearmanr(lbl_sub, pred_sub)
        else:
            corr = np.nan

        # AUC from the precomputed pairs
        pairs = pairs_dict.get(name, [])
        if len(pairs) == 0:
            auc_val_sample = np.nan
            loss_sample = np.nan
        else:
            idx_array = np.array(pairs)  # shape (N, 2)
            idx1 = idx_array[:, 0]
            idx2 = idx_array[:, 1]

            label_diff_array = lbl_sub[idx1] - lbl_sub[idx2]
            pred_diff_array = pred_sub[idx1] - pred_sub[idx2]

            # Double-check that we indeed only have diffs>0.5 in the pairs
            valid_mask = np.abs(label_diff_array) > 0.5
            if not np.any(valid_mask):
                auc_val_sample = np.nan
                loss_sample = np.nan
            else:
                label_diff_array = label_diff_array[valid_mask]
                pred_diff_array = pred_diff_array[valid_mask]

                # Convert label_diff>0.5 => 1 else 0
                y_true = np.where(label_diff_array > 0.5, 1, 0)
                y_score = pred_diff_array

                # Loss
                loss_t = criterion(
                    torch.tensor(y_score, dtype=torch.float32),
                    torch.tensor(y_true, dtype=torch.float32),
                )
                loss_sample = loss_t.item()

                # AUC
                if len(np.unique(y_true)) < 2:
                    auc_val_sample = np.nan
                else:
                    auc_val_sample = roc_auc_score(y_true, y_score)

        # Append to overall arrays
        sample_corrs_all.append(corr)
        sample_losses_all.append(loss_sample)
        sample_aucs_all.append(auc_val_sample)

        # Determine if this sample_name is in [0,1] or [2,3,4]
        stype = name_to_type.get(name, -1)
        if stype in [0,1]:
            sample_corrs_sub_sample.append(corr)
            sample_losses_sub_sample.append(loss_sample)
            sample_aucs_sub_sample.append(auc_val_sample)
        elif stype in [2,3,4]:
            sample_corrs_sub_cell_line.append(corr)
            sample_losses_sub_cell_line.append(loss_sample)
            sample_aucs_sub_cell_line.append(auc_val_sample)
        else:
            # If for some reason it's not in either, ignore it
            pass

    # Now compute means
    corr_val_all = np.nanmean(sample_corrs_all) if len(sample_corrs_all) else np.nan
    loss_all = np.nanmean(sample_losses_all) if len(sample_losses_all) else np.nan
    auc_val_all = np.nanmean(sample_aucs_all) if len(sample_aucs_all) else np.nan

    corr_val_sample = (
        np.nanmean(sample_corrs_sub_sample)
        if len(sample_corrs_sub_sample) else np.nan
    )
    loss_sample = (
        np.nanmean(sample_losses_sub_sample)
        if len(sample_losses_sub_sample) else np.nan
    )
    auc_val_sample = (
        np.nanmean(sample_aucs_sub_sample)
        if len(sample_aucs_sub_sample) else np.nan
    )

    corr_val_cell_line = (
        np.nanmean(sample_corrs_sub_cell_line)
        if len(sample_corrs_sub_cell_line) else np.nan
    )
    loss_cell_line = (
        np.nanmean(sample_losses_sub_cell_line)
        if len(sample_losses_sub_cell_line) else np.nan
    )
    auc_val_cell_line = (
        np.nanmean(sample_aucs_sub_cell_line)
        if len(sample_aucs_sub_cell_line) else np.nan
    )

    # Create combined metrics
    # For loss, "better" means lower, so we still do a linear combination
    # For correlation and AUC, "better" means higher, we do the same linear combination
    #   but keep in mind how we do early stopping on them.
    comb_loss_sample     = 0.8 * loss_sample     + 0.2 * loss_cell_line
    comb_corr_sample     = 0.8 * corr_val_sample + 0.2 * corr_val_cell_line
    comb_auc_sample      = 0.8 * auc_val_sample  + 0.2 * auc_val_cell_line

    comb_loss_cell_line  = 0.8 * loss_cell_line     + 0.2 * loss_sample
    comb_corr_cell_line  = 0.8 * corr_val_cell_line + 0.2 * corr_val_sample
    comb_auc_cell_line   = 0.8 * auc_val_cell_line  + 0.2 * auc_val_sample

    # Return *all* so that we can do 9 separate checks in training
    return {
        "overall_loss"   : loss_all,
        "overall_corr"   : corr_val_all,
        "overall_auc"    : auc_val_all,

        "raw_sample_loss": loss_sample,
        "raw_sample_corr": corr_val_sample,
        "raw_sample_auc" : auc_val_sample,

        "raw_cell_loss"  : loss_cell_line,
        "raw_cell_corr"  : corr_val_cell_line,
        "raw_cell_auc"   : auc_val_cell_line,

        # "sample" means 0.8*(sample) + 0.2*(cell_line)
        "sample_loss"    : comb_loss_sample,
        "sample_corr"    : comb_corr_sample,
        "sample_auc"     : comb_auc_sample,

        # "cell_line" means 0.8*(cell_line) + 0.2*(sample)
        "cell_line_loss" : comb_loss_cell_line,
        "cell_line_corr" : comb_corr_cell_line,
        "cell_line_auc"  : comb_auc_cell_line,
    }

def prepare_pairs_for_samples(
    all_labels,
    all_sample_names,
    n_pairs_per_sample,
    label_diff_threshold=0.5,
    seed=42
):
    """
    Precompute random pairs for each unique sample, ensuring label_diff > label_diff_threshold.

    Parameters
    ----------
    all_labels : np.ndarray
        Array of shape (N,) containing the labels for all items (across all samples).
    all_sample_names : np.ndarray
        Array of shape (N,) containing the sample_name for each item.
    n_pairs_per_sample : int
        Desired number of valid pairs per sample.
    label_diff_threshold : float, default=0.5
        Threshold for label difference: we only keep pairs (i, j) where label[i] - label[j] > threshold.
    seed : int, default=42
        Random seed for reproducibility.

    Returns
    -------
    pairs_dict : dict
        Dict keyed by sample name, each value is a list of (i_local, j_local) pairs 
        referencing the sub-indices within that sample's data.
    """
    np.random.seed(seed)
    unique_names = np.unique(all_sample_names)
    pairs_dict = {}

    for name in unique_names:
        mask = (all_sample_names == name)
        lbl_sub = all_labels[mask]  # shape: (n_this,)
        n_this = len(lbl_sub)

        # If fewer than 2 items, you can't form any pairs
        if n_this < 2:
            pairs_dict[name] = []
            continue

        # Pick a large number of pairs in one shot
        sample_size = 10 * n_pairs_per_sample

        # Generate random (i, j) pairs
        idx1 = np.random.randint(0, n_this, size=sample_size)
        idx2 = np.random.randint(0, n_this, size=sample_size)

        # Exclude i == j if you don't want identical items
        valid_mask = (idx1 != idx2)
        idx1 = idx1[valid_mask]
        idx2 = idx2[valid_mask]

        # Filter pairs where label_diff > threshold
        label_diff = lbl_sub[idx1] - lbl_sub[idx2]
        pass_mask = (abs(label_diff) > label_diff_threshold)
        idx1 = idx1[pass_mask]
        idx2 = idx2[pass_mask]

        # If we have more valid pairs than needed, randomly downsample
        if len(idx1) > n_pairs_per_sample:
            chosen_indices = np.random.choice(len(idx1), n_pairs_per_sample, replace=False)
            idx1 = idx1[chosen_indices]
            idx2 = idx2[chosen_indices]
        elif len(idx1) < n_pairs_per_sample:
            print(f"Only sampled {len(idx1)} pairs in {name} after {sample_size} sampling, smaller than {n_pairs_per_sample}.")

        # Construct final list of pairs
        pairs_dict[name] = np.column_stack([idx1, idx2])

    return pairs_dict

def train_model_v31(
    model,
    train_loader,
    val_loader,
    optimizer,
    criterion,
    device,
    model_name,
    epochs=1000,
    patience=20,
    force=False,
    metrics=pearsonr,
    scheduler=None,
    lambda_l1=0,
    pairs_dict=None,
    train_loader_neg=None,
    valid_type=None,
    model_dir=None,
    log_dir=None,
):
    resolved_model_dir = Path(model_dir) if model_dir is not None else MODEL_DIR
    resolved_log_dir = Path(log_dir) if log_dir is not None else LOG_DIR
    resolved_model_dir.mkdir(parents=True, exist_ok=True)
    resolved_log_dir.mkdir(parents=True, exist_ok=True)

    log_fn = str(resolved_log_dir / f"{model_name}.txt")
    model_fn = str(resolved_model_dir / f"{model_name}_best.pth")
    model_corr_fn = str(resolved_model_dir / f"{model_name}_best_corr.pth")
    model_auc_fn = str(resolved_model_dir / f"{model_name}_best_auc.pth")

    # Additional 6 model paths for sample vs cell_line "best"
    model_loss_fn_sample     = str(resolved_model_dir / f"{model_name}_best_loss_sample.pth")
    model_corr_fn_sample     = str(resolved_model_dir / f"{model_name}_best_corr_sample.pth")
    model_auc_fn_sample      = str(resolved_model_dir / f"{model_name}_best_auc_sample.pth")

    model_loss_fn_cell_line  = str(resolved_model_dir / f"{model_name}_best_loss_cell_line.pth")
    model_corr_fn_cell_line  = str(resolved_model_dir / f"{model_name}_best_corr_cell_line.pth")
    model_auc_fn_cell_line   = str(resolved_model_dir / f"{model_name}_best_auc_cell_line.pth")

    if not force:
        if os.path.exists(model_fn) and os.path.exists(log_fn) and os.path.getsize(log_fn) > 0:
            raise FileExistsError(f'{model_fn} and {log_fn} already exist.')

    # Initialize our "best" metrics
    best_vals = {
        "overall_loss"   : float("inf"),
        "overall_corr"   : -float("inf"),
        "overall_auc"    : -float("inf"),

        "sample_loss"    : float("inf"),
        "sample_corr"    : -float("inf"),
        "sample_auc"     : -float("inf"),

        "cell_line_loss" : float("inf"),
        "cell_line_corr" : -float("inf"),
        "cell_line_auc"  : -float("inf"),
    }

    # We will stop if in an epoch none of these 9 metrics improve
    epochs_without_improvement = 0

    # For logging
    with open(log_fn, 'a') as log_file:
        # If new file, write header
        if os.path.getsize(log_fn) == 0:
            log_file.write(
                'Epoch\tTrain_loss\tVal_loss\tVal_spearman\tVal_AUC\t'
                'Val_loss_sample\tVal_corr_sample\tVal_auc_sample\t'
                'Val_loss_cell_line\tVal_corr_cell_line\tVal_auc_cell_line\n'
            )

        for epoch in range(epochs):
            start_time = time.time()
            # If you have that special regime with train_loader_neg
            if (epoch < 20) and (train_loader_neg is not None):
                train_loss = train_epoch_v3(
                    model, train_loader_neg, optimizer, criterion, device,
                    scheduler=scheduler, lambda_l1=lambda_l1
                )
            else:
                train_loss = train_epoch_v3(
                    model, train_loader, optimizer, criterion, device,
                    scheduler=scheduler, lambda_l1=lambda_l1
                )

            train_end_time = time.time()
            val_dict = validate_epoch_v31(
                model, val_loader, criterion, device,
                metrics=metrics, pairs_dict=pairs_dict,
                valid_type=valid_type
            )
            valid_time = time.time() - train_end_time

            # Unpack the dictionary for easier referencing:
            val_loss       = val_dict["overall_loss"]
            val_corr       = val_dict["overall_corr"]
            val_auc        = val_dict["overall_auc"]

            val_loss_s     = val_dict["sample_loss"]
            val_corr_s     = val_dict["sample_corr"]
            val_auc_s      = val_dict["sample_auc"]

            val_loss_c     = val_dict["cell_line_loss"]
            val_corr_c     = val_dict["cell_line_corr"]
            val_auc_c      = val_dict["cell_line_auc"]

            # Log to file
            log_file.write(
                f'{epoch+1}\t{train_loss:.4f}\t{val_loss:.4f}\t{val_corr:.4f}\t{val_auc:.4f}\t'
                f'{val_loss_s:.4f}\t{val_corr_s:.4f}\t{val_auc_s:.4f}\t'
                f'{val_loss_c:.4f}\t{val_corr_c:.4f}\t{val_auc_c:.4f}\n'
            )
            log_file.flush()

            print(
                f'Epoch {epoch+1} train {train_end_time - start_time:.2f}s '
                f'valid {valid_time:.2f}s | '
                f'Train loss: {train_loss:.4f} | '
                f'Val loss: {val_loss:.4f}, Spearman: {val_corr:.4f}, AUC: {val_auc:.4f} | '
                f'Sample loss: {val_loss_s:.4f}, corr: {val_corr_s:.4f}, AUC: {val_auc_s:.4f} | '
                f'Cell loss: {val_loss_c:.4f}, corr: {val_corr_c:.4f}, AUC: {val_auc_c:.4f}'
            )

            # Always save "last" model
            torch.save(model, model_fn.replace("_best", "_last"))

            # Check improvements among all 9 metrics
            improved_any = False

            # Overall: best_val_loss => lower is better
            if val_loss < best_vals["overall_loss"]:
                best_vals["overall_loss"] = val_loss
                torch.save(model, model_fn)  # e.g. ..._best.pth
                improved_any = True

            # Overall: best_corr => higher is better
            if val_corr > best_vals["overall_corr"]:
                best_vals["overall_corr"] = val_corr
                torch.save(model, model_corr_fn)  # e.g. ..._best_corr.pth
                improved_any = True

            # Overall: best_auc => higher is better
            if val_auc > best_vals["overall_auc"]:
                best_vals["overall_auc"] = val_auc
                torch.save(model, model_auc_fn)  # e.g. ..._best_auc.pth
                improved_any = True

            # Combined sample: best_loss => lower is better
            if val_loss_s < best_vals["sample_loss"]:
                best_vals["sample_loss"] = val_loss_s
                torch.save(model, model_loss_fn_sample)
                improved_any = True

            if val_corr_s > best_vals["sample_corr"]:
                best_vals["sample_corr"] = val_corr_s
                torch.save(model, model_corr_fn_sample)
                improved_any = True

            if val_auc_s > best_vals["sample_auc"]:
                best_vals["sample_auc"] = val_auc_s
                torch.save(model, model_auc_fn_sample)
                improved_any = True

            # Combined cell_line: best_loss => lower is better
            if val_loss_c < best_vals["cell_line_loss"]:
                best_vals["cell_line_loss"] = val_loss_c
                torch.save(model, model_loss_fn_cell_line)
                improved_any = True

            if val_corr_c > best_vals["cell_line_corr"]:
                best_vals["cell_line_corr"] = val_corr_c
                torch.save(model, model_corr_fn_cell_line)
                improved_any = True

            if val_auc_c > best_vals["cell_line_auc"]:
                best_vals["cell_line_auc"] = val_auc_c
                torch.save(model, model_auc_fn_cell_line)
                improved_any = True

            # Early stopping check
            if improved_any:
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= patience:
                print(
                    f'Stopping early after {epoch+1} epochs because '
                    f'no improvement in any of the 9 tracked metrics.\n'
                )
                print('Best values so far:')
                for k, v in best_vals.items():
                    print(f'{k} => {v:.4f}')
                break
