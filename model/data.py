import os
import glob
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
import argparse
import pdb

import random
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.optim as optim

epiVIP_BASE_DIR = Path(os.environ.get("epiVIP_BASE_DIR", Path(__file__).resolve().parents[1]))
REFERENCE_DIR = Path(os.environ.get("EPIVIP_REFERENCE_DIR", epiVIP_BASE_DIR / "data" / "reference"))
HLA_REFERENCE_DIR = Path(os.environ.get("EPIVIP_HLA_REFERENCE_DIR", REFERENCE_DIR))
REFERENCE_RNASEQ_DIR = Path(os.environ.get("EPIVIP_REFERENCE_RNASEQ_DIR", REFERENCE_DIR / "rnaseq"))
TRAINING_DATA_DIR = Path(os.environ.get("EPIVIP_TRAINING_DATA_DIR", epiVIP_BASE_DIR / "data" / "training"))
LEGACY_BASE_DIR = os.environ.get("EPIVIP_LEGACY_BASE_DIR")
sys.path.append(str(epiVIP_BASE_DIR))


def epivip_path(path):
    if LEGACY_BASE_DIR and path.startswith(LEGACY_BASE_DIR):
        return str(epiVIP_BASE_DIR / Path(path).relative_to(LEGACY_BASE_DIR))
    return path


def dataset_data_dir(dataset_name):
    return TRAINING_DATA_DIR / dataset_name

# Reference metadata files live under data/reference/processed by default.


def load_data_v3(filename, loadRNA=False, verbose=False, useori=True, ensembl_id_list=None, re_assign=False, sample_type=None, solid=None):
    label1_encode = {"Tumor": 0, "Normal": 1, "Cell_line": 2, "PDX": 3, "CDX": 4, "Perturbation": 2} # ["Tumor", "Normal", "Cell_line", "PDX", "CDX", "Perturbation"]
    label2_encode = {"Solid": 0, "Liquid": 1} # ["Solid", "Liquid"]
    # Load peptide data
    seq_tpm_cnt = pd.read_table(filename).rename(columns={"GENE_NAME": "SOURCE_NAME"}) # .dropna(subset=["SOURCE_NAME"])
    if "SAMPLE_NAME" not in seq_tpm_cnt.columns:
        seq_tpm_cnt["SAMPLE_NAME"] = 0
    seq_tpm_cnt["Sample_type"] = label1_encode[sample_type]
    seq_tpm_cnt["Solid"] = label2_encode[solid]
    seq_tpm_cnt["SOURCE_NAME"] = seq_tpm_cnt["SOURCE_NAME"].str.replace(";", ", ", regex=False)
    if useori:
        if not "TPM_ORI" in seq_tpm_cnt.columns:
            print(f"No original TPM in {filename}.")
            if loadRNA: return None, None
            return None
        print(f"Using original TPM for {filename}.")
        seq_tpm_cnt["TPM"] = seq_tpm_cnt["TPM_ORI"]
        if re_assign:
            seq_tpm_cnt["RNALIST_INDEX"] = seq_tpm_cnt["SAMPLE_NAME"]
    if seq_tpm_cnt["TPM"].max() > 50:
        raise ValueError(f"TPM max {seq_tpm_cnt['TPM'].max()} is too high, maybe you do log transformation before summing?")
    if len(seq_tpm_cnt) == 0:
        print(f"No peptide data in {filename}")
    if loadRNA:
        if useori:
            # Load RNA data    
            rna = pd.read_table(filename.replace("_peptides_v2_norm", "_genename").replace("_peptides_v2", "_genename").replace("_peptides_norm", "_genename").replace("_peptides", "_genename"))
            if rna["GENE_NAME"].duplicated().any():
                raise ValueError("Duplicate GENE_NAME in the RNA data.")
            rna.set_index("GENE_NAME", inplace = True)

            if rna.reindex(ensembl_id_list)["TPM"].isnull().any():
                print("Missing TPM values in", filename, rna.reindex(ensembl_id_list)["TPM"].isnull().sum())
            
            if verbose:
                print("Max(log2(TPM)) of all genes", rna["TPM"].max())
                print("Sum(log2(TPM)) of all genes", rna["TPM"].sum())
                print("Maximum log(TPM) of peptides is", seq_tpm_cnt["TPM"].max())
            if rna["TPM"].sum()> 5e5:
                raise ValueError(f"TPM sum {rna['TPM'].sum()} is too high, maybe you forget to do log transformation?")
            
            rna_common = rna.reindex(ensembl_id_list)["TPM"].fillna(0).values

            return seq_tpm_cnt, rna_common
        else:
            tcga_gtex = pd.read_table(REFERENCE_RNASEQ_DIR / "GTEx_TCGA_median.tsv", index_col=0)
            rna = tcga_gtex.loc[seq_tpm_cnt["RNALIST_INDEX"].values[0]]
            return seq_tpm_cnt, rna

    return seq_tpm_cnt


def load_split_v3(split_filename, split_list, re_assign=False, label=None):
    for i, filename in enumerate(split_filename):
        seq_tpm_cnt = load_data_v3(filename, useori=True, re_assign=re_assign, sample_type=label.iloc[i]["Sample_type"], solid=label.iloc[i]["Solid"])
        split_list.append(seq_tpm_cnt)
    return split_list

def load_gene_list(train_df, rna_list):
    source_gene_list_path = REFERENCE_DIR / "source_gene_list.txt"
    if source_gene_list_path.exists():
        gene_list = np.loadtxt(source_gene_list_path, dtype=str)
    else:
        # gene_list = np.array(sorted(list(set(gene for sublist in train_df["SOURCE_NAME"].str.split(';') for gene in sublist))))

        # Function to get genes appearing at least a specified number of times
        def get_frequent_genes(df, column, min_appearances):
            # Split the gene strings and flatten the list
            all_genes = [gene for sublist in df[column].str.split(';') for gene in sublist]
            
            # Count occurrences of each gene
            gene_counts = pd.Series(all_genes).value_counts()
            
            # Filter genes that appear at least `min_appearances` times
            frequent_genes = gene_counts[gene_counts >= min_appearances].index
            
            return np.array(sorted(frequent_genes))

        gene_list = get_frequent_genes(train_df, "SOURCE_NAME", 5)
        gene_list = np.intersect1d(rna_list.columns, gene_list)

        np.savetxt(source_gene_list_path, gene_list, "%s")
        print("Number of source genes:", len(gene_list))
    return gene_list

def expand_summary(dataset_name, summary, use_rep=True, use_fp=False, use_neg=""):
    if summary.shape[0] == 0:
        return pd.DataFrame([], columns=["Sample", "Split", "Sample_type", "Solid", "Dir"])
    file_list = []
    if "Split" not in summary:
        summary["Split"] = np.nan
    if dataset_name == "lung":
        dir_suffix = "v2"
    elif dataset_name in ["hipmhc", "meki"]:
        dir_suffix = "v3"
    elif use_fp:
        dir_suffix = "fp"
    else:
        dir_suffix = "v3"

    if use_neg != "":
        dir_suffix = dir_suffix + "_" + use_neg

    for _, row in summary.iterrows():
        if use_rep and pd.notna(row["Replicates"]):
            # Expand replicates if `use_rep=True`
            replicates = row["Replicates"].split(",")
            for rep in replicates:
                file_list.append({
                    "Sample": row["Sample"],
                    "Split": row["Split"],
                    "Sample_type": row["Sample_type"],
                    "Solid": row["Solid"],
                    "Dir": str(dataset_data_dir(dataset_name) / "processed" / f"{row['Sample']}_{rep}_peptides_{dir_suffix}.tsv")
                })
        else:
            # Use original whole file if `use_rep=False`
            file_list.append({
                "Sample": row["Sample"],
                "Split": row["Split"],
                "Sample_type": row["Sample_type"],
                "Solid": row["Solid"],
                "Dir": str(dataset_data_dir(dataset_name) / "processed" / f"{row['Sample']}_peptides_{dir_suffix}.tsv")
            })
    
    # Convert to DataFrame
    expanded_summary = pd.DataFrame(file_list)
    return expanded_summary

def dataset_split_v3(dataset_name, use_type=["Tumor"], use_sample_solid=["Solid", "Liquid"], use_rep=True, return_label=False, use_fp=True, use_neg=""):
    print("Loading", dataset_name)
    
    # Load summary file
    if use_fp and (dataset_name not in ["lung", "hipmhc", "meki"]):
        summary_ori = pd.read_table(dataset_data_dir(dataset_name) / "summary_data_split_fp.tsv")
        if dataset_name == "MCP":
            # Use the MCP assignments of the released epiVIP training split.
            mcp_roles = {"A375": "Test", "A375_EV": "Test", "14T": "Train"}
            summary_ori["Split"] = summary_ori["Sample"].map(mcp_roles).fillna(summary_ori["Split"])
    else:
        summary_ori = pd.read_table(dataset_data_dir(dataset_name) / "summary_data_split_v3.tsv")
    
    # Filter by sample type
    summary = summary_ori[(summary_ori["Sample_type"].isin(use_type)) &
                          (summary_ori["Solid"].isin(use_sample_solid))].copy()
    expanded_summary = expand_summary(dataset_name, summary, use_rep, use_fp, use_neg)

    # Split into train, valid, and test sets
    train_split = expanded_summary.loc[expanded_summary["Split"] == "Train", "Dir"]
    valid_split = expanded_summary.loc[expanded_summary["Split"] == "Valid", "Dir"]
    test_split = expanded_summary.loc[expanded_summary["Split"] == "Test", "Dir"]
    
    print(dataset_name, "from", summary_ori.shape[0], "select", expanded_summary.shape[0], 
          "Train:", len(train_split), "Valid:", len(valid_split), "Test:", len(test_split))
    print(expanded_summary["Sample_type"].value_counts())
    print(expanded_summary["Solid"].value_counts())
    
    if return_label:
        train_sample_type = expanded_summary.loc[expanded_summary["Split"] == "Train", ["Sample_type", "Solid"]]
        valid_sample_type = expanded_summary.loc[expanded_summary["Split"] == "Valid", ["Sample_type", "Solid"]]
        test_sample_type = expanded_summary.loc[expanded_summary["Split"] == "Test", ["Sample_type", "Solid"]]
        return train_split, valid_split, test_split, train_sample_type, valid_sample_type, test_sample_type
    
    return train_split, valid_split, test_split


def load_rna_list(dataset_list, gene_type, batch_corrected=""):
    if (gene_type is not None) and (gene_type != "Union"):
        ensembl_id_fn, merge_by_name = get_ensembl_id_fn(gene_type)
        if ensembl_id_fn is None:
            ensembl_id_list = gene_type.split(",")
        else:
            with open(ensembl_id_fn) as f:
                ensembl_id_list = np.array(f.read().split('\n'))
        print(ensembl_id_fn, "Gene number:", len(ensembl_id_list), np.array(ensembl_id_list)[:5])
    if batch_corrected in ["", False, "nolog"]:
        all_rna_list = []
        for dataset in dataset_list:
            rna = pd.read_table(dataset_data_dir(dataset) / f"{dataset}_genename_nolog.tsv", index_col=0)
            all_rna_list.append(rna)
        all_rna_list = pd.concat(all_rna_list)
        if batch_corrected != "nolog":
            all_rna_list = np.log2(all_rna_list + 1)
    else:
        raise ValueError

    if gene_type == "Union":
        all_rna_list = all_rna_list.sort_index(axis=1)
    elif gene_type is None:
        all_rna_list = all_rna_list.dropna(axis=1).sort_index(axis=1)
    else:
        all_rna_list = all_rna_list.reindex(columns=ensembl_id_list, fill_value=0).fillna(0)

    print(all_rna_list)
    return all_rna_list


def load_dataset_list(split_method):
    if split_method == "dda0305":
        dataset_list = ["lung", "EDGE", "MCP", "aml", "oc", "sysmhc24_cell_line", "blcl", "sysmhc5_cell_line", "sysmhc7_cell_line", "sysmhc25_cell_line", "sysmhc37_cell_line", "PSME", "sysmhc65_tumor"] # independent: oc2, pccar
    elif split_method == "ddda0305":
        dataset_list = ["lung", "EDGE", "MCP", "aml", "oc", "sysmhc24_cell_line", "blcl", "sysmhc5_cell_line", "sysmhc7_cell_line", "sysmhc25_cell_line", "sysmhc37_cell_line", "PSME", "sysmhc65_tumor", "oc2", "pccar", "hipmhc", "meki"]
    else:
        raise ValueError("split_method is not defined.")
    return dataset_list


def load_peptide_data_v3(split_method="622", hla_allele="pan", gene_type="filtered", only9mers=False, use_rep=False, use_type=["Tumor", "Normal", "Cell_line", "PDX", "CDX"], use_sample_solid=["Solid", "Liquid"], batch_corrected="", use_neg="", use_fp=True):
    # Load pMHC
    dataset_list = load_dataset_list(split_method)
    
    rna_list = load_rna_list(dataset_list, gene_type, batch_corrected)
    
    # use_type = ["Tumor", "Normal", "Cell_line", "PDX", "CDX"] # Perturbation

    train_list = []
    valid_list = []
    test_list = []

    for batch_label, dataset_name in enumerate(dataset_list):
        train_split, valid_split, test_split, train_label, valid_label, test_label = dataset_split_v3(dataset_name, use_type, use_sample_solid, use_rep=use_rep, return_label=True, use_neg=use_neg, use_fp=use_fp)
        if dataset_name == "lung":
            re_assign = True
        else:
            re_assign = False
        train_list = load_split_v3(train_split, train_list, label = train_label, re_assign=re_assign)
        valid_list = load_split_v3(valid_split, valid_list, label = valid_label, re_assign=re_assign)
        test_list = load_split_v3(test_split, test_list, label = test_label, re_assign=re_assign)

    train_df = pd.concat(train_list).reset_index(drop = True)
    valid_df = pd.concat(valid_list).reset_index(drop = True)
    test_df = pd.concat(test_list).reset_index(drop = True)

    if hla_allele != "pan":
        train_df = train_df[train_df["HLA_MIN"].str.contains(hla_allele)]
        valid_df = valid_df[valid_df["HLA_MIN"].str.contains(hla_allele)]

    # The allele is not found in IMGT but appears in netMHCpan
    train_df = train_df[train_df["HLA_MIN"] != "HLA-C03:01"]

    #if os.path.exists(f\"{REFERENCE_DIR}/train_pep_{train_datasets_str}.npy\"):
    #    train_pep = np.load(f\"{REFERENCE_DIR}/train_pep_{train_datasets_str}.npy\", allow_pickle=True)
    #else:
    train_pep = train_df["PEP_SEQ"].unique()
    valid_pep = valid_df["PEP_SEQ"].unique()
    #np.save(f\"{REFERENCE_DIR}/train_pep_{train_datasets_str}.npy\", train_pep)
    valid_df = valid_df[~valid_df["PEP_SEQ"].isin(train_pep)]
    test_df = test_df[~test_df["PEP_SEQ"].isin(np.concatenate([train_pep, valid_pep]))]

    if only9mers:
        train_df = train_df[train_df["PEP_SEQ"].str.len() == 9]
        valid_df = valid_df[valid_df["PEP_SEQ"].str.len() == 9]
        test_df = test_df[test_df["PEP_SEQ"].str.len() == 9]

    train_df = train_df.reset_index(drop = True)
    valid_df = valid_df.reset_index(drop = True)
    test_df = test_df.reset_index(drop = True)
    print(f"{train_df.shape=}, {valid_df.shape=}")

    gene_list = None # load_gene_list(train_df, rna_list)

    print("Training:", train_df["SAMPLE_NAME"].nunique(), "samples+rep", train_df["RNALIST_INDEX"].nunique(), "samples", train_df["PEP_SEQ"].nunique(), "unique peptides")
    print("Validation:", valid_df["SAMPLE_NAME"].nunique(), "samples+rep", valid_df["RNALIST_INDEX"].nunique(), "samples", valid_df["PEP_SEQ"].nunique(), "unique unseen peptides")
    if use_rep:
        print("Using replicates separately")
        print("Samples without rep info:", np.sum(~train_df["SAMPLE_NAME"].str.contains("rep")), np.sum(~train_df["SAMPLE_NAME"].str.contains("rep")))

    return train_df, valid_df, test_df, rna_list, gene_list




amino_acid_map = {
    'A': 0, 'C': 1, 'D': 2, 'E': 3, 'F': 4,
    'G': 5, 'H': 6, 'I': 7, 'K': 8, 'L': 9,
    'M': 10, 'N': 11, 'P': 12, 'Q': 13, 'R': 14,
    'S': 15, 'T': 16, 'V': 17, 'W': 18, 'Y': 19
}

hla_seq = pd.read_table(HLA_REFERENCE_DIR / "MHC_I_sequences.txt")
Allele_Pos_idx = [
    int(int(val) - 2)
    for val in (HLA_REFERENCE_DIR / "binding_sites.txt").read_text().strip().split(" ")
]

hla_seq["HLA_MIN"] = "HLA-" + hla_seq["Allele"].str[0:3] + ":" + hla_seq["Allele"].str[3:]
hla_seq["HLA_SEQ"] = hla_seq["Sequence"].apply(lambda x: "".join([x[z] for z in Allele_Pos_idx]))
hla_seq = hla_seq[["HLA_MIN", "HLA_SEQ"]]
hla_seq_dict = hla_seq.set_index("HLA_MIN")["HLA_SEQ"].to_dict()
hla_length = len(hla_seq["HLA_SEQ"][0]) # 34
print("HLA length", hla_length)

class BasePepDataset(Dataset):
    """
    A base class that stores shared logic for:
      - Loading DataFrame columns
      - Handling parameters like useRNA, useHLA, etc.
      - Precomputing single-peptide encodings (optional)
      - Shared encoding methods (one-hot, atchley, gene, HLA, flanks, etc.)

    Subclasses will:
      - Provide how "peptides" or "pairs" are identified in __init__
      - Possibly override how the final __getitem__ is constructed
    """

    def __init__(
        self,
        df: pd.DataFrame,
        rna_list: pd.DataFrame,   # or np.array, as you have
        gene_list: np.array,      # or a list
        test: bool,
        max_pep_length: int = 11,
        pep_counts_colname: str = "PEP_COUNT",
        useRNA: bool = False,
        useSourceRNA: bool = True,
        useHLA: bool = True,
        useFlank: int = 0,
        useGene: bool = True,
        classify: bool = False,
        encoding: str = "onehot",
        blurry: bool = False,
        useSample: bool = False,
        useSolid: bool = False
    ):
        super().__init__()
        self.df = df
        self.rna_list = rna_list
        self.gene_list = gene_list
        self.test = test

        self.max_pep_length = max_pep_length
        self.pep_counts_colname = pep_counts_colname
        self.useRNA = useRNA
        self.useSourceRNA = useSourceRNA
        self.useHLA = useHLA
        self.useFlank = useFlank
        self.useGene = useGene
        self.useSample = useSample
        self.useSolid = useSolid
        self.blurry = blurry
        self.encoding = encoding
        self.classify = classify

        # Decide if float or long for target
        self.pep_type = torch.long if classify else torch.float32

        # Map encoding choice to method
        if encoding == "onehot":
            self.encode_aa = self.one_hot_encode
            self.feature_dim = 20   # dimension of one-hot
        elif encoding == "atchley":
            raise ValueError("Atchley encoding is not supported in the publishable repo.")
        else:
            raise ValueError(f"Unknown encoding: {encoding}")

        # Possibly retrieve columns from df
        if pep_counts_colname in df.columns:
            self.pep_counts = df[pep_counts_colname].values
        else:
            self.pep_counts = None

        if self.useSourceRNA and "TPM" in df.columns:
            self.rna_tpms = df["TPM"].values
        else:
            self.rna_tpms = None

        if self.useSample and "Sample_type" in df.columns:
            self.sample_type = df["Sample_type"].values
        else:
            self.sample_type = None

        if self.useSolid and "Solid" in df.columns:
            self.solid = df["Solid"].values
        else:
            self.solid = None

        # If we use RNA, build an index -> RNA data mapping
        if self.useRNA:
            # Example: from df["RNALIST_INDEX"]
            self.rna_indices = df["RNALIST_INDEX"].values
            if blurry:
                raise ValueError("Blurry mode not supported in this example.")
            if self.rna_list.shape[1] < 1000:
                self.rna_data_tensor = torch.tensor(
                    self.rna_list.loc[self.rna_indices].values
                ).float()
            else:
                self.rna_data_tensor = None

        #if "HLA_MIN_RANK" in df.columns:
        #    self.hla_min = df["HLA_MIN_RANK"].values
        #else:
        #    self.hla_min = None

        if self.useHLA and "HLA_MIN" in df.columns:
            self.hla_seq = df["HLA_MIN"].values
        else:
            self.hla_seq = None

        # If using flank, store columns
        if self.useFlank > 0:
            self.num_flank = self.useFlank
            self.start_flank_col = df["START_FLANK"].values
            self.end_flank_col = df["END_FLANK"].values

        # If using gene-level features, build a lookup
        if self.useGene and "SOURCE_NAME" in df.columns:
            self.source_names = df["SOURCE_NAME"].values
            unique_genes = set()
            for s in self.source_names:
                for g in s.split(";"):
                    unique_genes.add(g)
            # We do an identity encoding or one-hot for each gene in gene_list
            self.gene_feature_lookup = {
                g: self.encode_gene(g) for g in unique_genes
            }
        else:
            self.source_names = None
            self.gene_feature_lookup = {}

        # If using HLA, pre-encode all unique HLA sequences
        if self.useHLA and self.hla_seq is not None:
            unique_hla_seq = np.unique(self.hla_seq)
            self.hla_encoded_lookup = {
                h: self.encode_aa(hla_seq_dict[h], hla_length)
                for h in unique_hla_seq
            }


    # ----------------------
    # Common encoding methods
    # ----------------------
    def one_hot_encode(self, sequence: str, length: int) -> np.ndarray:
        """
        Return a one-hot (length x 20) matrix for the given sequence.
        """
        one_hot = np.zeros((length, 20), dtype=np.float32)
        for i, amino_acid in enumerate(sequence):
            if i >= length:
                raise ValueError(f"Sequence {sequence} is longer than the requested length {length}.")
            if amino_acid in amino_acid_map:
                one_hot[i, amino_acid_map[amino_acid]] = 1.0
        return one_hot

    def encode_gene(self, gene: str) -> np.ndarray:
        """
        Return a one-hot vector (length == len(self.gene_list)) for a single gene.
        """
        vec = np.zeros(len(self.gene_list), dtype=np.float32)
        # If this gene is in gene_list
        # Suppose self.gene_list is a np.array of gene names
        idx_arr = np.where(self.gene_list == gene)[0]
        if len(idx_arr) > 0:
            vec[idx_arr[0]] = 1.0
        return vec

    def encode_gene_presence(self, source_name: str) -> np.ndarray:
        """
        For each gene in the semicolon-delimited string,
        add the appropriate gene one-hot vector. 
        """
        out = np.zeros(len(self.gene_list), dtype=np.float32)
        for g in source_name.split(";"):
            out += self.gene_feature_lookup.get(g, 0)
        return out

    def pad_sequence_encoding(self, seq_encoding: np.ndarray, pad_size: int) -> np.ndarray:
        """
        Add zero padding to the end of an encoded sequence if needed.
        """
        if pad_size <= 0:
            return seq_encoding
        dim = seq_encoding.shape[-1]  # 20 if one-hot, 5 if Atchley
        padding = np.zeros((pad_size, dim), dtype=np.float32)
        return np.concatenate([seq_encoding, padding], axis=0)

    # Subclasses *must* override these two methods:
    def __len__(self):
        raise NotImplementedError

    def __getitem__(self, idx):
        raise NotImplementedError


# -------------------------------------------------------------------
# SINGLE-PEPTIDE DATASET
# -------------------------------------------------------------------
class SinglePepDataset(BasePepDataset):
    def __init__(
        self, df, rna_list, gene_list, test, max_pep_length=11,
        pep_counts_colname="PEP_COUNT", useRNA=True, useSourceRNA=True, useHLA=True,
        useFlank=0, useGene=False, classify=False, encoding="onehot",
        blurry=False, useSample=False, useSolid=False, pairs="SAMPLE_NAME"
    ):
        super().__init__(
            df, rna_list, gene_list, test, max_pep_length, pep_counts_colname,
            useRNA, useSourceRNA, useHLA, useFlank, useGene, classify, encoding, blurry,
            useSample, useSolid
        )

        # Current test relies on index, so raise error if indices not as expected
        idx = df.index
        expected = pd.RangeIndex(len(df))

        if not idx.equals(expected):
            raise ValueError(f"Index mismatch:"
            f"  actual  : {idx.tolist()}"
            f"  expected: {list(expected)}")

        # Now we get the actual peptide sequences from df
        self.sequences = df["PEP_SEQ"].values
        self.length = len(self.sequences)

        # Precompute single-peptide encodings for each row
        self.sequence_encoded = []
        self.segment_embeddings = []  # or None
        self.gene_features = []

        for i in range(self.length):
            encoded, seg_emb = self.build_single_peptide_encoding(i)
            self.sequence_encoded.append(encoded)
            self.segment_embeddings.append(seg_emb)

            # If gene features are used
            if self.useGene:
                gf = self.encode_gene_presence(self.source_names[i])
                self.gene_features.append(gf)

        self.sequence_encoded = np.array(self.sequence_encoded, dtype=np.float32)
        if any(s is not None for s in self.segment_embeddings):
            self.segment_embeddings = np.array(self.segment_embeddings, dtype=np.int32)
        else:
            self.segment_embeddings = None

        if self.useGene:
            self.gene_features = np.array(self.gene_features, dtype=np.float32)
        else:
            self.gene_features = None

        self.original_indices = df.index.values
        self.sample_names = df[pairs].values

    def build_single_peptide_encoding(self, i: int):
        """
        Build the encoding for one row i. 
        Returns (sequence_encoded, segment_embedding_or_None).
        """
        seq = self.sequences[i]

        components = []
        segments = []

        # 0) HLA
        if self.useHLA and self.hla_seq is not None:
            h_enc = self.hla_encoded_lookup[self.hla_seq[i]]
            components.append(h_enc)
            seg0 = np.full((hla_length, 1), 0, dtype=np.int32)
            segments.append(seg0)

        # 1) Start flank
        if self.useFlank > 0:
            sf = self.start_flank_col[i][-self.useFlank:]  # last N chars
            sf_enc = self.encode_aa(sf, len(sf))
            components.append(sf_enc)
            seg1 = np.full((len(sf), 1), 1, dtype=np.int32)
            segments.append(seg1)

        # 2) The main peptide
        pep_enc = self.encode_aa(seq, len(seq))
        components.append(pep_enc)
        seg2 = np.full((len(seq), 1), 2, dtype=np.int32)
        segments.append(seg2)

        # 3) End flank
        if self.useFlank > 0:
            ef = self.end_flank_col[i][:self.useFlank]  # first N chars
            ef_enc = self.encode_aa(ef, len(ef))
            components.append(ef_enc)
            seg3 = np.full((len(ef), 1), 3, dtype=np.int32)
            segments.append(seg3)

        # 4) Padding
        total_len_so_far = sum(arr.shape[0] for arr in components)
        pad_size = self.max_pep_length - len(seq)  # only padding the main pep
        # If you want to also pad the entire concatenation up to some standard length,
        # you'll need to define that total length. For now, the typical code just
        # zero-pads the main peptide up to max_pep_length.
        if pad_size > 0:
            pad_enc = np.zeros((pad_size, pep_enc.shape[-1]), dtype=np.float32)
            components.append(pad_enc)
            seg4 = np.full((pad_size, 1), 4, dtype=np.int32)
            segments.append(seg4)

        seq_encoded = np.concatenate(components, axis=0)
        seg_encoded = np.concatenate(segments, axis=0) if segments else None
        return seq_encoded, seg_encoded

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        """
        Build the dictionary that your model's DataLoader will yield.
        """
        out = {}
        # Convert to torch.tensor
        out["sequence_encoded"] = torch.tensor(self.sequence_encoded[idx], dtype=torch.float32)

        if self.pep_counts is not None:
            out["pep_count"] = torch.tensor([self.pep_counts[idx]], dtype=self.pep_type)

        if self.useSourceRNA and self.rna_tpms is not None:
            out["rna_tpm"] = torch.tensor([self.rna_tpms[idx]], dtype=torch.float32)

        if self.segment_embeddings is not None:
            out["segment_embedding"] = torch.tensor(self.segment_embeddings[idx], dtype=torch.int32)

        if self.useRNA:
            if self.rna_data_tensor is not None:
                out["rna_data"] = self.rna_data_tensor[idx]
            else:
                row_idx = self.rna_indices[idx]
                out["rna_data"] = torch.tensor(
                    self.rna_list.loc[row_idx].values,
                    dtype=torch.float
                )
        #if self.hla_min is not None:
        #    out["hla_min"] = torch.tensor([self.hla_min[idx]], dtype=torch.float32)

        if self.useSample and self.sample_type is not None:
            out["sample_type"] = torch.tensor([self.sample_type[idx]], dtype=torch.float32)

        if self.useSolid and self.solid is not None:
            out["solid"] = torch.tensor([self.solid[idx]], dtype=torch.int)

        if self.useGene and self.gene_features is not None:
            out["gene_feature"] = torch.tensor(self.gene_features[idx], dtype=torch.int)
            
        out["df_index"] = torch.tensor(self.original_indices[idx], dtype=torch.long)
        out["sample_name"] = self.sample_names[idx]
        return out


# -------------------------------------------------------------------
# PAIRED DATASET
# -------------------------------------------------------------------
class WholeExpDatasetPaired(BasePepDataset):
    """
    Handles rows that have PEP_SEQ1, PEP_SEQ2, ...
    """
    def __init__(self, df, rna_list, gene_list, test, max_pep_length=11,
                 useRNA=False, useSourceRNA=True, useHLA=True, useFlank=True, useGene=True,
                 classify=False, encoding="onehot", blurry=False,
                 useSample=False, useSolid=False):
        super().__init__(
            df, rna_list, gene_list, test, max_pep_length, pep_counts_colname=None,
            useRNA=useRNA, useSourceRNA=useSourceRNA, useHLA=useHLA, useFlank=useFlank, useGene=useGene,
            classify=classify, encoding=encoding, blurry=blurry,
            useSample=useSample, useSolid=useSolid
        )

        self.sequences1 = df["PEP_SEQ1"].values
        self.sequences2 = df["PEP_SEQ2"].values
        self.length = len(self.sequences1)

        # Example: hla_min1, hla_min2, rna_tpms1, rna_tpms2
        self.hla_min1 = df["HLA_MIN_RANK1"].values if "HLA_MIN_RANK1" in df.columns else None
        self.hla_min2 = df["HLA_MIN_RANK2"].values if "HLA_MIN_RANK2" in df.columns else None
        if self.useSourceRNA:
            self.rna_tpms1 = df["TPM1"].values if "TPM1" in df.columns else None
            self.rna_tpms2 = df["TPM2"].values if "TPM2" in df.columns else None

        self.hla_seq1 = df["HLA_MIN1"].values if "HLA_MIN1" in df.columns else None
        self.hla_seq2 = df["HLA_MIN2"].values if "HLA_MIN2" in df.columns else None

        if self.useHLA and self.hla_seq1 is not None and self.hla_seq2 is not None:
            unique_hla_seq = np.unique(np.concatenate([self.hla_seq1, self.hla_seq2]))
            self.hla_encoded_lookup = {
                h: self.encode_aa(hla_seq_dict[h], hla_length)
                for h in unique_hla_seq
            }

        if self.useFlank:
            self.start_flank1 = df["START_FLANK1"].values
            self.end_flank1 = df["END_FLANK1"].values
            self.start_flank2 = df["START_FLANK2"].values
            self.end_flank2 = df["END_FLANK2"].values

        # Precompute encodings for both peptides
        self.sequence_encoded1 = []
        self.segment_embeddings1 = []
        self.sequence_encoded2 = []
        self.segment_embeddings2 = []

        for i in range(self.length):
            enc1, seg1 = self.encode_one_paired_peptide(
                self.sequences1[i],
                self.hla_seq1[i] if self.useHLA else None,
                self.start_flank1[i] if self.useFlank else None,
                self.end_flank1[i] if self.useFlank else None
            )
            enc2, seg2 = self.encode_one_paired_peptide(
                self.sequences2[i],
                self.hla_seq2[i] if self.useHLA else None,
                self.start_flank2[i] if self.useFlank else None,
                self.end_flank2[i] if self.useFlank else None
            )
            self.sequence_encoded1.append(enc1)
            self.segment_embeddings1.append(seg1)
            self.sequence_encoded2.append(enc2)
            self.segment_embeddings2.append(seg2)

        self.sequence_encoded1 = np.array(self.sequence_encoded1, dtype=np.float32)
        self.segment_embeddings1 = np.array(self.segment_embeddings1, dtype=np.int32)
        self.sequence_encoded2 = np.array(self.sequence_encoded2, dtype=np.float32)
        self.segment_embeddings2 = np.array(self.segment_embeddings2, dtype=np.int32)

    def encode_one_paired_peptide(self, peptide, hla_seq, start_flank, end_flank):
        """
        Similar logic to 'build_single_peptide_encoding' but specialized for pairs.
        """
        components = []
        segments = []
        # 0) HLA
        if self.useHLA and hla_seq is not None:
            comp_hla = self.hla_encoded_lookup[hla_seq]
            components.append(comp_hla)
            seg0 = np.full((hla_length, 1), 0, dtype=np.int32)
            segments.append(seg0)

        # 1) Start flank
        if self.useFlank and start_flank is not None:
            sf_enc = self.encode_aa(start_flank, len(start_flank))
            components.append(sf_enc)
            seg1 = np.full((len(start_flank), 1), 1, dtype=np.int32)
            segments.append(seg1)

        # 2) Main peptide
        pep_enc = self.encode_aa(peptide, len(peptide))
        components.append(pep_enc)
        seg2 = np.full((len(peptide), 1), 2, dtype=np.int32)
        segments.append(seg2)

        # 3) End flank
        if self.useFlank and end_flank is not None:
            ef_enc = self.encode_aa(end_flank, len(end_flank))
            components.append(ef_enc)
            seg3 = np.full((len(end_flank), 1), 3, dtype=np.int32)
            segments.append(seg3)

        # 4) Padding
        pad_size = self.max_pep_length - len(peptide)
        if pad_size > 0:
            pad_enc = np.zeros((pad_size, pep_enc.shape[-1]), dtype=np.float32)
            components.append(pad_enc)
            seg4 = np.full((pad_size, 1), 4, dtype=np.int32)
            segments.append(seg4)

        seq_enc = np.concatenate(components, axis=0)
        seg_enc = np.concatenate(segments, axis=0)
        return seq_enc, seg_enc

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        def to_torch(x, dtype=torch.float32):
            return torch.tensor(x, dtype=dtype)

        out = {
            "sequence_encoded1": to_torch(self.sequence_encoded1[idx]),
            "sequence_encoded2": to_torch(self.sequence_encoded2[idx]),
            "segment_embedding1": torch.tensor(self.segment_embeddings1[idx], dtype=torch.int32),
            "segment_embedding2": torch.tensor(self.segment_embeddings2[idx], dtype=torch.int32),
        }

        # Add optional columns if present
        #if self.hla_min1 is not None and self.hla_min2 is not None:
        #    out["hla_min1"] = to_torch([self.hla_min1[idx]])
        #    out["hla_min2"] = to_torch([self.hla_min2[idx]])

        if self.useSourceRNA and self.rna_tpms1 is not None and self.rna_tpms2 is not None:
            out["rna_tpm1"] = to_torch([self.rna_tpms1[idx]])
            out["rna_tpm2"] = to_torch([self.rna_tpms2[idx]])

        if self.useRNA:
            if self.rna_data_tensor is not None:
                out["rna_data1"] = self.rna_data_tensor[idx]
                out["rna_data2"] = self.rna_data_tensor[idx]
            else:
                row_idx = self.rna_indices[idx]
                rna_row = torch.tensor(
                    self.rna_list.loc[row_idx].values,
                    dtype=torch.float
                )
                out["rna_data1"] = rna_row
                out["rna_data2"] = rna_row

        if self.useSample and self.sample_type is not None:
            out["sample_type"] = to_torch([self.sample_type[idx]])

        if self.useSolid and self.solid is not None:
            out["solid"] = to_torch([self.solid[idx]])

        return out


# -------------------------------------------------------------------
# COMPARE DATASET (random pairs from the same sample)
# -------------------------------------------------------------------
class WholeExpDatasetCompare(SinglePepDataset):
    """
    Inherits from SinglePepDataset so that we already have single-peptide
    encodings in self.sequence_encoded, etc. We then override __getitem__
    to pick random pairs with a difference in pep_count.
    """
    def __init__(
        self, df, rna_list, gene_list, test,
        max_pep_length=11, pep_counts_colname="PEP_COUNT",
        useRNA=False, useSourceRNA=True, useHLA=True, useFlank=True, useGene=True,
        classify=False, encoding="onehot", blurry=False,
        diff=1, diff_max=np.inf, test_num=None, pairs="SAMPLE_NAME",
        useSample=False, useSolid=False,
        same_hla_seq=False
    ):
        super().__init__(
            df, rna_list, gene_list, test, max_pep_length,
            pep_counts_colname, useRNA, useSourceRNA, useHLA, useFlank, useGene,
            classify, encoding, blurry, useSample, useSolid, pairs=pairs
        )
        self.diff = diff
        self.diff_max = diff_max
        self.test_num = test_num
        self.same_hla_seq = same_hla_seq
        if (self.diff == 0) and (self.diff_max == np.inf):
            print("No constraints in random selection.")
            self.constriant = False
        else:
            self.constriant = True
        # If we do NOT need the same hla_min, we use the old grouping:
        if not self.same_hla_seq:
            # Group by sample name
            sample_name_series = pd.Series(self.sample_names)
            self.indices_by_sample_idx = sample_name_series.groupby(sample_name_series).apply(lambda x: list(x.index.values)).to_dict()
            self.group_keys = list(self.indices_by_sample_idx.keys())
        else:
            # If we DO need the same hla_min, we group by (sample_name, hla_min):
            if self.hla_seq is None:
                raise ValueError("same_hla_seq=True but 'HLA_MIN' not found in the dataframe.")
            # Build a tuple (sample_name, hla_min)
            combo = [(sn, hm) for sn, hm in zip(self.sample_names, self.hla_seq)]
            combo_series = pd.Series(combo, index=df.index)
            self.indices_by_sample_hla = combo_series.groupby(combo_series).apply(lambda x: list(x.index.values)).to_dict()
            self.group_keys = list(self.indices_by_sample_hla.keys())


    def __len__(self):
        if self.test_num is not None:
            return self.test_num
        if self.test:
            return len(self.sequences)
        else:
            return len(self.sequences) // 5

    def __getitem__(self, idx):
        """
        Returns a random pair (idx1, idx2) from the same sample 
        with pep_count difference > self.diff and < self.diff_max.
        """
        # 1) Randomly pick a group
        if not self.same_hla_seq:
            group_key = random.choice(self.group_keys)
            all_indices = self.indices_by_sample_idx[group_key]
        else:
            group_key = random.choice(self.group_keys)
            all_indices = self.indices_by_sample_hla[group_key]

        # 2) Find 2 distinct indices whose pep_counts differ
        if self.constriant:
            max_attempts = 1000
            idx1, idx2 = None, None
            for _ in range(max_attempts):
                idx1, idx2 = random.sample(all_indices, 2)
                if self.pep_counts is not None:
                    c1 = self.pep_counts[idx1]
                    c2 = self.pep_counts[idx2]
                    d = abs(c1 - c2)
                    if d > self.diff and d < self.diff_max:
                        break
            else:
                raise ValueError(
                    f"Could not find valid pair in group {group_key} with pep_count difference > {self.diff}."
                )
        else:
            # We later add negative samples, so it's possible that c1 == c2
            # idx1, idx2 = random.sample(all_indices, 2)
            max_attempts = 1000
            idx1, idx2 = None, None
            for _ in range(max_attempts):
                idx1, idx2 = random.sample(all_indices, 2)
                if self.pep_counts is not None:
                    c1 = self.pep_counts[idx1]
                    c2 = self.pep_counts[idx2]
                    if c1 != c2:
                        break
            else:
                raise ValueError(
                    f"Could not find valid pair in group {group_key} with pep_count difference > {self.diff}."
                )

        # Build the final dictionary
        out = {
            "idx1": idx1,
            "idx2": idx2,
        }
        # Encoded sequences
        seq1 = self.sequence_encoded[idx1]
        seq2 = self.sequence_encoded[idx2]
        out["sequence_encoded1"] = torch.tensor(seq1, dtype=torch.float32)
        out["sequence_encoded2"] = torch.tensor(seq2, dtype=torch.float32)

        if self.segment_embeddings is not None:
            out["segment_embedding1"] = torch.tensor(self.segment_embeddings[idx1], dtype=torch.int32)
            out["segment_embedding2"] = torch.tensor(self.segment_embeddings[idx2], dtype=torch.int32)

        # Compare label
        if self.pep_counts is not None:
            c1 = self.pep_counts[idx1]
            c2 = self.pep_counts[idx2]
            gt = 1 if c1 > c2 else 0
            out["pep_count_gt"] = torch.tensor([gt], dtype=self.pep_type)

        # Additional columns
        #if self.hla_min is not None:
        #    out["hla_min1"] = torch.tensor([self.hla_min[idx1]], dtype=torch.float32)
        #    out["hla_min2"] = torch.tensor([self.hla_min[idx2]], dtype=torch.float32)

        if self.useSourceRNA and (self.rna_tpms is not None):
            out["rna_tpm1"] = torch.tensor([self.rna_tpms[idx1]], dtype=torch.float32)
            out["rna_tpm2"] = torch.tensor([self.rna_tpms[idx2]], dtype=torch.float32)

        if self.useRNA:
            if self.rna_data_tensor is not None:
                # out["rna_data"] = self.rna_data_tensor[idx1]
                out["rna_data1"] = self.rna_data_tensor[idx1]
                out["rna_data2"] = self.rna_data_tensor[idx2]
            else:
                row_idx1 = self.rna_indices[idx1]
                row_idx2 = self.rna_indices[idx2]
                out["rna_data1"] = torch.tensor(
                    self.rna_list.loc[row_idx1].values,
                    dtype=torch.float
                )
                out["rna_data2"] = torch.tensor(
                    self.rna_list.loc[row_idx2].values,
                    dtype=torch.float
                )


        if self.useGene and self.gene_features is not None:
            out["gene_feature1"] = torch.tensor(self.gene_features[idx1], dtype=torch.float32)
            out["gene_feature2"] = torch.tensor(self.gene_features[idx2], dtype=torch.float32)

        if self.useSample and self.sample_type is not None:
            out["sample_type1"] = torch.tensor([self.sample_type[idx1]], dtype=torch.int)
            out["sample_type2"] = torch.tensor([self.sample_type[idx2]], dtype=torch.int)

        if self.useSolid and self.solid is not None:
            out["solid1"] = torch.tensor([self.solid[idx1]], dtype=torch.int)
            out["solid2"] = torch.tensor([self.solid[idx2]], dtype=torch.int)

        return out


# -------------------------------------------------------------------
# COMPARE DATASET, FIXED
# -------------------------------------------------------------------
class WholeExpDatasetCompareFixed(WholeExpDatasetCompare):
    """
    Same logic as ComparePepDataset, but we precompute a list of valid pairs
    at init time, storing them in self.fixed_pairs. Then __getitem__ just
    returns that pair. 
    """

    def __init__(
        self, df, rna_list, gene_list, test,
        max_pep_length=11, pep_counts_colname="PEP_COUNT",
        useRNA=False, useSourceRNA=True, useHLA=True, useFlank=True, useGene=True,
        classify=False, encoding="onehot", blurry=False,
        diff=1, diff_max=np.inf, test_num=None, pairs="SAMPLE_NAME",
        useSample=False, useSolid=False,
        same_hla_seq=False
    ):
        super().__init__(
            df, rna_list, gene_list, test,
            max_pep_length=max_pep_length,
            pep_counts_colname=pep_counts_colname,
            useRNA=useRNA,
            useSourceRNA=useSourceRNA,
            useHLA=useHLA,
            useFlank=useFlank,
            useGene=useGene,
            classify=classify,
            encoding=encoding,
            blurry=blurry,
            diff=diff,
            diff_max=diff_max,
            test_num=test_num,
            pairs=pairs,
            useSample=useSample,
            useSolid=useSolid,
            same_hla_seq=same_hla_seq
        )

        # Decide how many pairs we want
        if self.test_num is not None:
            desired_length = self.test_num
        else:
            desired_length = len(self.sequences) if self.test else len(self.sequences) // 5

        self.fixed_pairs = []
        self._build_fixed_pairs(desired_length)

    def _build_fixed_pairs(self, desired_length):
        """
        Attempt to build 'desired_length' distinct pairs of indices.
        """
        # Pick the appropriate dictionary
        if self.same_hla_seq:
            group_dict = self.indices_by_sample_hla  # from parent's constructor
        else:
            group_dict = self.indices_by_sample_idx
    
        seen_pairs = set()
        candidate_idx = 0
        max_candidate_attempts = desired_length * 10

        while len(self.fixed_pairs) < desired_length and candidate_idx < max_candidate_attempts:
            # Use a candidate-specific seed so that every candidate is repeatable
            fixed_seed = 1234 + candidate_idx
            random.seed(fixed_seed)
            np.random.seed(fixed_seed)
            candidate_idx += 1

            # Randomly choose a sample group
            group_key = random.choice(list(group_dict.keys()))
            all_indices = list(set(group_dict[group_key]))
            if len(all_indices) < 2:
                continue

            # Try up to N times to find a valid pair in that group
            max_attempts = 1000
            valid_pair = None
            for _ in range(max_attempts):
                idx1, idx2 = random.sample(all_indices, 2)
                if self.pep_counts is None:
                    continue
                d = abs(self.pep_counts[idx1] - self.pep_counts[idx2])
                if d > self.diff and d < self.diff_max:
                    valid_pair = (idx1, idx2)
                    break

            # If we found a valid pair, check duplicates
            if valid_pair is not None:
                sp = tuple(sorted(valid_pair))
                if sp not in seen_pairs:
                    seen_pairs.add(sp)
                    self.fixed_pairs.append(valid_pair)

        # Possibly warn if we didn't get enough
        if len(self.fixed_pairs) < desired_length:
            print(
                f"WARNING: Could only generate {len(self.fixed_pairs)} valid pairs (after {candidate_idx} attempts), "
                f"but desired {desired_length}. Check diff/diff_max or input data."
            )

    def __len__(self):
        return len(self.fixed_pairs)

    def __getitem__(self, idx):
        idx1, idx2 = self.fixed_pairs[idx]

        out = {
            "idx1": idx1,
            "idx2": idx2,
        }
        seq1 = self.sequence_encoded[idx1]
        seq2 = self.sequence_encoded[idx2]
        out["sequence_encoded1"] = torch.tensor(seq1, dtype=torch.float32)
        out["sequence_encoded2"] = torch.tensor(seq2, dtype=torch.float32)

        if self.segment_embeddings is not None:
            out["segment_embedding1"] = torch.tensor(self.segment_embeddings[idx1], dtype=torch.int32)
            out["segment_embedding2"] = torch.tensor(self.segment_embeddings[idx2], dtype=torch.int32)

        if self.pep_counts is not None:
            c1 = self.pep_counts[idx1]
            c2 = self.pep_counts[idx2]
            gt = 1 if c1 > c2 else 0
            out["pep_count_gt"] = torch.tensor([gt], dtype=self.pep_type)

        #if self.hla_min is not None:
        #    out["hla_min1"] = torch.tensor([self.hla_min[idx1]], dtype=torch.float32)
        #    out["hla_min2"] = torch.tensor([self.hla_min[idx2]], dtype=torch.float32)

        if self.useSourceRNA and (self.rna_tpms is not None):
            out["rna_tpm1"] = torch.tensor([self.rna_tpms[idx1]], dtype=torch.float32)
            out["rna_tpm2"] = torch.tensor([self.rna_tpms[idx2]], dtype=torch.float32)

        if self.useRNA:
            if self.rna_data_tensor is not None:
                # out["rna_data"] = self.rna_data_tensor[idx1]
                out["rna_data1"] = self.rna_data_tensor[idx1]
                out["rna_data2"] = self.rna_data_tensor[idx2]
            else:
                row_idx1 = self.rna_indices[idx1]
                row_idx2 = self.rna_indices[idx2]
                out["rna_data1"] = torch.tensor(
                    self.rna_list.loc[row_idx1].values,
                    dtype=torch.float
                )
                out["rna_data2"] = torch.tensor(
                    self.rna_list.loc[row_idx2].values,
                    dtype=torch.float
                )

        if self.useGene and self.gene_features is not None:
            out["gene_feature1"] = torch.tensor(self.gene_features[idx1], dtype=torch.float32)
            out["gene_feature2"] = torch.tensor(self.gene_features[idx2], dtype=torch.float32)

        if self.useSample and self.sample_type is not None:
            out["sample_type1"] = torch.tensor([self.sample_type[idx1]], dtype=torch.int)
            out["sample_type2"] = torch.tensor([self.sample_type[idx2]], dtype=torch.int)

        if self.useSolid and self.solid is not None:
            out["solid1"] = torch.tensor([self.solid[idx1]], dtype=torch.int)
            out["solid2"] = torch.tensor([self.solid[idx2]], dtype=torch.int)

        return out


def get_ensembl_id_fn(gene_type):
    if gene_type == "filtered":
        ensembl_id_fn = REFERENCE_DIR / "gene_name_antigen_filtered.txt"
        merge_by_name = True
    print("Using gene set:", ensembl_id_fn)
    return ensembl_id_fn, merge_by_name

