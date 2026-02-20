import sys
from pathlib import Path

import os
import numpy as np
import pandas as pd
import inspect

import random
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torch.optim as optim

import argparse

def parse_base_args():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "--base-dir",
        default=os.environ.get("epiVIP_BASE_DIR"),
        help="Repository base directory (defaults to env epiVIP_BASE_DIR or script parent).",
    )
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Directory to store trained model artifacts (default: <base-dir>/dl_models).",
    )
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Directory to store training logs (default: <base-dir>/dl_logs).",
    )
    parser.add_argument(
        "--extra-sys-path",
        action="append",
        default=[],
        help="Additional paths to prepend to sys.path (repeatable).",
    )
    args, remaining = parser.parse_known_args()
    base_dir = args.base_dir or str(Path(__file__).resolve().parents[1])
    args.base_dir = base_dir
    args.model_dir = args.model_dir or str(Path(base_dir) / "dl_models")
    args.log_dir = args.log_dir or str(Path(base_dir) / "dl_logs")
    return args, remaining


base_args, remaining = parse_base_args()
os.environ["epiVIP_BASE_DIR"] = base_args.base_dir
for extra_path in reversed(base_args.extra_sys_path):
    sys.path.insert(0, extra_path)
sys.path.insert(0, base_args.base_dir)

from model.data import WholeExpDatasetCompare, load_peptide_data_v3, hla_length, SinglePepDataset
import model.models as models
from model.train_epoch import get_args, count_parameters, check_parameters, prepare_pairs_for_samples, train_model_v31, param_from_model

def main():
    sampling = ""
    print("Sampling methods:", sampling)
    print("Model artifacts directory:", base_args.model_dir)
    print("Training logs directory:", base_args.log_dir)
    os.makedirs(base_args.model_dir, exist_ok=True)
    os.makedirs(base_args.log_dir, exist_ok=True)

    args = get_args(remaining)
    args.sampling = sampling
    print("Hyperparameters:")
    print(args)
    useRNA, useSourceRNA, useHLA, useFlank, useGene, _, _ = param_from_model(args.model)

    if "Linear" in args.model:
        only9mers = True
        print("Using 9mers only")
    else:
        only9mers = False
        print("Using 8mers - 11 mers")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    
    if args.use_neg != "":
        train_df_neg, _, _, rna_list, gene_list = load_peptide_data_v3(hla_allele=args.hla_allele, split_method=args.split_method, gene_type=args.gene_type, only9mers=only9mers, use_rep=args.use_rep, use_type=args.use_type.split(","), use_sample_solid=args.use_sample_solid.split(","), batch_corrected=args.batch_corrected, use_neg=args.use_neg)
        train_df, valid_df, _, _, _ = load_peptide_data_v3(hla_allele=args.hla_allele, split_method=args.split_method, gene_type=args.gene_type, only9mers=only9mers, use_rep=False, use_type=args.use_type.split(","), use_sample_solid=args.use_sample_solid.split(","), batch_corrected=args.batch_corrected, use_neg="")
    elif args.use_rep:
        raise NotImplementedError
    else:
        train_df, valid_df, _, rna_list, gene_list = load_peptide_data_v3(hla_allele=args.hla_allele, split_method=args.split_method, gene_type=args.gene_type, only9mers=only9mers, use_rep=args.use_rep, use_type=args.use_type.split(","), use_sample_solid=args.use_sample_solid.split(","), batch_corrected=args.batch_corrected, use_neg=args.use_neg)

    valid_type = valid_df[["SAMPLE_NAME", "Sample_type", "Solid"]].drop_duplicates()
    pd.set_option("display.max_columns", 50)
    print("Example training data:")
    print(train_df.sample(n=5))
    print("Example validation data:")
    print(valid_df.sample(n=5))

    train_rna_list = rna_list.loc[train_df["RNALIST_INDEX"].unique()]
    mean_rna_tpm = np.mean(train_df["TPM"], axis=0)
    std_rna_tpm = np.std(train_df["TPM"], axis=0)
    mean_el = train_df["HLA_MIN_RANK"].mean()
    std_el = train_df["HLA_MIN_RANK"].std()
    mean_whole_rna = np.mean(train_rna_list, axis=0).astype(float)
    std_whole_rna = np.std(train_rna_list, axis=0).astype(float)

    criterion = nn.BCEWithLogitsLoss()
    metrics = "auc"
    output_size = 1
    classify = False

    if args.pep_counts_colname_valid is None:
        args.pep_counts_colname_valid = args.pep_counts_colname

    if (args.diff is not None) and (args.diff_valid is not None):
        diff = args.diff
    elif args.diff is not None:
        diff = args.diff
    elif args.pep_counts_colname_valid != args.pep_counts_colname:
        raise ValueError("Please specify args.diff (and) args.diff_valid.")
    elif args.pep_counts_colname == "PEP_RAW":
        diff = 1
    elif args.pep_counts_colname == "PEP_NORMSET5":
        diff = 0.5
    print("Training pairs with at least differences of", diff)

    train_dataset = WholeExpDatasetCompare(train_df, rna_list, gene_list, test=False, pep_counts_colname = args.pep_counts_colname, 
                                    useRNA=useRNA, useSourceRNA=useSourceRNA, useHLA=useHLA, useFlank=useFlank, useGene=useGene, classify=classify, encoding=args.encoding, blurry=False, pairs=args.train_pairs, test_num=100_000, useSample=args.use_sample, useSolid=args.use_solid, diff=diff, same_hla_seq=args.same_hla_seq)
    if args.use_neg != "":
        train_dataset_neg = WholeExpDatasetCompare(train_df_neg, rna_list, gene_list, test=False, pep_counts_colname = args.pep_counts_colname, 
                                    useRNA=useRNA, useSourceRNA=useSourceRNA, useHLA=useHLA, useFlank=useFlank, useGene=useGene, classify=classify, encoding=args.encoding, blurry=False, pairs=args.train_pairs, test_num=100_000, useSample=args.use_sample, useSolid=args.use_solid, diff=diff, same_hla_seq=args.same_hla_seq)

    val_dataset = SinglePepDataset(valid_df, rna_list, gene_list, test=True, pep_counts_colname = args.pep_counts_colname_valid, 
                                    useRNA=useRNA, useSourceRNA=useSourceRNA, useHLA=useHLA, useFlank=useFlank, useGene=useGene, classify=classify, encoding=args.encoding, blurry=False, useSample=args.use_sample, useSolid=args.use_solid)
    
    pairs_dict = prepare_pairs_for_samples(
        val_dataset.pep_counts,
        val_dataset.sample_names,
        n_pairs_per_sample=round(20_000 / np.unique(val_dataset.sample_names).shape[0]),
        label_diff_threshold=0.5,
        seed=42
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=4)
    if args.use_neg != "":
        train_loader_neg = DataLoader(train_dataset_neg, batch_size=args.batch_size, shuffle=True, pin_memory=True, num_workers=4)
    else:
        train_loader_neg = None
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, pin_memory=True, num_workers=4)

    print("Number of training samples for each epoch:", len(train_dataset))
    print("Number of validation samples for each epoch:", len(val_dataset))


    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)

    if args.encoding == "onehot":
        d_model = 21
    elif args.encoding == "atchley":
        d_model = 6
    else:
        raise ValueError
    
    model_classes = {
        name: cls for name, cls in inspect.getmembers(models, inspect.isclass)
        if cls.__module__ == models.__name__
    }

    if args.model not in model_classes:
        raise ValueError(f"Unknown model: {args.model}")

    if "Linear" in args.model:
        model = model_classes[args.model](
            rna_input_size=rna_list.shape[1],
            mean_rna_tpm=mean_rna_tpm,
            std_rna_tpm=std_rna_tpm,
            mean_whole_rna=mean_whole_rna,
            std_whole_rna=std_whole_rna
        )
    else:
        model = model_classes[args.model](
            rna_input_size=rna_list.shape[1],
            mean_rna_tpm=mean_rna_tpm,
            std_rna_tpm=std_rna_tpm,
            mean_whole_rna=mean_whole_rna,
            std_whole_rna=std_whole_rna, 
            max_len=11 + 2 * useFlank + hla_length
        )

    print(model)
    total_params, trainable_params = count_parameters(model)
    print(f"Total Parameters: {total_params}")
    print(f"Trainable Parameters: {trainable_params}")
    
    model = model.to(device)
    
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98), eps=1e-9, weight_decay=args.weight_decay)

    if args.use_scheduler:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-6)

    else:
        scheduler = None
    print(optimizer)

    check_parameters(model, optimizer)


    train_model_v31(
        model,
        train_loader,
        val_loader,
        optimizer,
        criterion,
        device,
        args.model_name,
        epochs=args.epochs,
        patience=args.patient,
        force=args.force,
        metrics=metrics,
        scheduler=scheduler,
        lambda_l1=args.lambda_l1,
        pairs_dict=pairs_dict,
        train_loader_neg=train_loader_neg,
        valid_type=valid_type,
        model_dir=base_args.model_dir,
        log_dir=base_args.log_dir,
    )

if __name__ == "__main__":
    main()
