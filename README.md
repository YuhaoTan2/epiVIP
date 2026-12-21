# epiVIP

This repository contains the source code for **epiVIP**, a transformer-based framework for predicting within-sample HLA-I peptide abundance ranks. The code supports both model inference and training.

See [Figure reproduction](figures/README.md) for the command and source inputs for each figure.

## Environment setup

We recommend an isolated Python 3.10 environment. The following setup installs the model and figure dependencies for CPU inference:

```bash
conda create -n epiVIP python=3.10 pip -y
conda activate epiVIP
python -m pip install -r figures/requirements.txt
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip check
```

For training or inference on a compatible NVIDIA GPU, replace the PyTorch installation command with `python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118`.

# epiVIP Prediction

## 1. Required input and output columns

### Required input columns

| Column | Description |
|--------|------------|
| `PEP_SEQ` | Peptide sequence |
| `GENE_NAME` | Source gene symbol |
| `HLA_MIN` | Best-matching HLA allele (e.g., `HLA-A02:01`) |
| `HLA_MIN_RANK` | netMHCpan EL rank for `HLA_MIN` |
| `SAMPLE_NAME` | Sample identifier (defaults to `sample` if omitted) |
| `RNALIST_INDEX` | RNA matrix lookup ID (defaults to `SAMPLE_NAME` if not provided) |

### Prediction outputs

| Column | Description |
|--------|------------|
| `PRED` | Raw epiVIP model score |
| `Rank` | Number of reference peptides outperformed |
| `Ref_num` | Number of reference peptides used for normalization |
| `Visibility_ref` | Normalized abundance percentile (`Rank / Ref_num`) |

See examples in:
- `example_data/neoantigen_example.tsv`
- `example_data/evaluation_example.tsv`

## 2. Preparing `HLA_MIN`

If your neoantigen caller already provides `HLA_MIN`, you may use them directly. You may need to change the column names.

If these fields are missing, annotate peptides using NetMHCpan:

```bash
python preprocess/run_netmhcpan.py \
  --netmhcpan-bin /path/to/netMHCpan \
  --peptide-file /path/to/neoantigens.tsv \
  --output-file /path/to/neoantigen_netmhcpan.xls \
  --hla HLA-A02:01,HLA-B07:02

python preprocess/annotate_netmhcpan.py \
  --peptide-file /path/to/neoantigens.tsv \
  --netmhcpan-file /path/to/neoantigen_netmhcpan.xls \
  --output-file /path/to/neoantigens_with_hla.tsv
```

### Example

Using `example_data/neoantigen_example_without_hla.tsv`:

```bash
python preprocess/run_netmhcpan.py \
  --netmhcpan-bin /path/to/netMHCpan \
  --peptide-file example_data/neoantigen_example_without_hla.tsv \
  --output-file example_data/neoantigen_example_netmhcpan.xls \
  --hla HLA-A11:01,HLA-A23:01,HLA-B35:01,HLA-B56:04,HLA-C01:02,HLA-C04:01

python preprocess/annotate_netmhcpan.py \
  --peptide-file example_data/neoantigen_example_without_hla.tsv \
  --netmhcpan-file example_data/neoantigen_example_netmhcpan.xls \
  --output-file example_data/neoantigen_example_with_hla.tsv
```

## 3. Preparing reference peptides for normalization

To enable cross-sample comparability, epiVIP performs reference-based normalization. Each predicted peptide is compared against a predefined set of reference pMHCs to derive a percentile score.

If your analysis does **not** require cross-sample comparison (e.g., ranking peptides within a single sample), this step can be skipped.

### Step 1: Download reference proteome

Download the Ensembl human protein FASTA file:

https://ftp.ensembl.org/pub/release-115/fasta/homo_sapiens/pep/Homo_sapiens.GRCh38.pep.all.fa.gz

Use `data/reference/ref3_gene.txt` as the default reference gene list.

### Step 2: Build reference peptides

```bash
python preprocess/build_reference_peptides.py \
  --fasta /path/to/Homo_sapiens.GRCh38.pep.all.fa \
  --output-file /path/to/reference_peptides_raw.tsv
```

### Step 3: Run NetMHCpan on reference peptides

```bash
python preprocess/run_netmhcpan.py \
  --netmhcpan-bin /path/to/netMHCpan \
  --peptide-file /path/to/reference_peptides_raw.tsv \
  --output-file /path/to/reference_netmhcpan.xls \
  --hla HLA-A02:01,HLA-B07:02
```

### Step 4: Combine reference predictions

```bash
python preprocess/combine_reference_netmhcpan.py \
  --peptide-file /path/to/reference_peptides_raw.tsv \
  --netmhcpan-files /path/to/reference_netmhcpan.xls \
  --output-file /path/to/reference_peptides.tsv
```

### Notes

- `reference_peptides.tsv` must include **all HLA alleles** that you plan to analyze.
- You do not need to build separate reference files per sample.
- You may generate reference predictions in batches (e.g., for different HLA allele sets) and combine them into a single reference file.

#### Example (batched alleles)

```bash
python preprocess/run_netmhcpan.py \
  --netmhcpan-bin /path/to/netMHCpan \
  --peptide-file example_data/reference_peptides_raw.tsv \
  --output-file example_data/reference_netmhcpan_batch1.xls \
  --hla HLA-A11:01,HLA-A23:01,HLA-B35:01

python preprocess/run_netmhcpan.py \
  --netmhcpan-bin /path/to/netMHCpan \
  --peptide-file example_data/reference_peptides_raw.tsv \
  --output-file example_data/reference_netmhcpan_batch2.xls \
  --hla HLA-B56:04,HLA-C01:02,HLA-C04:01

python preprocess/combine_reference_netmhcpan.py \
  --peptide-file example_data/reference_peptides_raw.tsv \
  --netmhcpan-files example_data/reference_netmhcpan_batch1.xls,example_data/reference_netmhcpan_batch2.xls \
  --output-file example_data/reference_peptides.tsv
```

The resulting `reference_peptides.tsv` can be reused across samples.

## 4. Abundance prediction

### With reference normalization (recommended for cross-sample comparison)

```bash
python application/epivip_predict.py \
  --input-file example_data/neoantigen_example.tsv \
  --reference-file example_data/reference_peptides.tsv \
  --hla HLA-A11:01,HLA-A23:01,HLA-B35:01,HLA-B56:04,HLA-C01:02,HLA-C04:01 \
  --rna-matrix example_data/neoantigen_rna.tsv \
  --use-rna \
  --output-file results/neoantigen_example_epiVIP_prediction_normalized.tsv
```

If `--hla` is not specified, epiVIP uses all alleles present in `HLA_MIN` from the input file.

### Without reference normalization

```bash
python application/epivip_predict.py \
  --input-file example_data/evaluation_example.tsv \
  --skip-reference-normalization \
  --sample-type cell_line \
  --rna-matrix example_data/evaluation_rna.tsv \
  --use-rna \
  --output-file results/evaluation_example_epiVIP_prediction.tsv
```

# epiVIP Training

## 1. Download training data

Download the processed training and test datasets from:

https://doi.org/10.5281/zenodo.25466642

Extract the training and test archive into `data/training/`.

```bash
unzip epivip_training.zip -d data
mv data/training_open_access data/training
```

The full training split also requires the controlled-access lung RNA expression data. Obtain `All_Samples_Quantifications.txt` as described in the [figure reproduction guide](figures/README.md) and generate the gene-level TPM matrix in the training data directory.

```bash
python -m figures.benchmark.lung_rna \
  --quantifications /path/to/All_Samples_Quantifications.txt \
  --output data/training/lung/lung_genename_nolog.tsv
```

## 2. Run training

Train epiVIP using the model architecture and hyperparameters used for the released checkpoints.

```bash
python -u training/train_V3.py \
  --base-dir . \
  --model_name WholeCompare_v3_0305fpnew_morevalid \
  --model WholeCompare_v3 \
  --split_method dda0305 \
  --lr 1e-4 \
  --batch_size 256 \
  --weight_decay 1e-6 \
  --pep_counts_colname PEP_NORMSET5 \
  --useori \
  --diff 0 \
  --diff_valid 0.5 \
  --patient 100
```

### Training outputs

- Models are saved to `dl_models/` (or `--model-dir` if specified).
- Training logs are saved to `dl_logs/` (or `--log-dir` if specified).
