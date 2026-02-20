# epiVIP

This repository contains the source code for **epiVIP**, a transformer-based framework for predicting within-sample HLA-I peptide abundance ranks. The code supports both model inference and training.

## Environment setup

We recommend using a Conda environment:

```bash
conda create -n epiVIP python=3.10 -y
conda activate epiVIP
conda install -y -c conda-forge "numpy<2" pandas scipy scikit-learn matplotlib biopython tqdm
pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cu118
```

# epiVIP Prediction

## 1. Required input and output columns

### Required input columns

| Column | Description |
|--------|------------|
| `PEP_SEQ` | Peptide sequence |
| `GENE_NAME` | Source gene symbol |
| `HLA_MIN` | Best-matching HLA allele (e.g., `HLA-A02:01`) |
| `HLA_MIN_RANK` | netMHCpan EL rank for `HLA_MIN` |
| `SAMPLE_NAME` | Sample identifier |
| `RNALIST_INDEX` | RNA matrix lookup ID (defaults to `SAMPLE_NAME` if not provided) |

### Prediction outputs

| Column | Description |
|--------|------------|
| `PRED` | Raw epiVIP model score |
| `Rank` | Number of reference peptides outperformed |
| `Ref_num` | Number of reference peptides used for normalization |
| `Visibility_ref` | Normalized abundance percentile (`Rank / Ref_num`) |

See examples in:
- `example_data/neoantigen_example_with_hla.tsv`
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
  --input-file example_data/neoantigen_example_with_hla.tsv \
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

https://doi.org/10.5281/zenodo.18611575

Copy the downloaded files into:

```
data/training/
```

## 2. Run training

```bash
python training/train_V3.py \
  --base-dir . \
  --model_name demo_run
```

### Training outputs

- Models are saved to `dl_models/` (or `--model-dir` if specified).
- Training logs are saved to `dl_logs/` (or `--log-dir` if specified).
