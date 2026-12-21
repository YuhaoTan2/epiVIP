# Reproduce the figures

Run the commands from the repository root. Set up the [epiVIP environment](../README.md#environment-setup). Download `epiVIP_training.zip` from the [Zenodo deposit](https://zenodo.org/records/25466642). Download the additional source archives named in the relevant figure sections from the same deposit.

Unpack the Zenodo cohort data after installing the dependencies from the main README.

```sh
SOURCE="$PWD/../epivip-inputs"
OUT="$PWD/../epivip-figures"
mkdir -p "$SOURCE"
unzip epiVIP_training.zip -d "$SOURCE"
mv "$SOURCE/training_open_access" "$SOURCE/data"
```

The figure commands write tables to `$OUT/tables/` and figures to `$OUT/plots/`. Keep `$SOURCE` and `$OUT` defined in your shell for all commands below.

## Figure 2 and resource panels

For Figure 2a, download Supplementary Data 1 and 2 (files `41467_2019_10661_MOESM4_ESM.xlsx` and `41467_2019_10661_MOESM5_ESM.xlsx`) from [Wu et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC6599079/) to `$SOURCE/data/viral/`.

Run the commands to generate Figure 2a and the resource summary panels.

```sh
python -m figures.reproduce figure-2a --source "$SOURCE" --out "$OUT"
python -m figures.reproduce resource --source "$SOURCE" --out "$OUT"
```

For the C1R motifs, put `41467_2020_20166_MOESM6_ESM.xlsx` and `41467_2020_20166_MOESM7_ESM.xlsx` from [Jappe et al.](https://doi.org/10.1038/s41467-020-20166-4) and `PEAKS_C1R-A0201_BB7.2_FDR1.csv` and `PEAKS_C1R-B0702_w632_FDR1.csv` from [PXD017824](https://www.ebi.ac.uk/pride/archive/projects/PXD017824) in `$SOURCE/data/stability/`. Install [NetMHCpan 4.1](https://services.healthtech.dtu.dk/services/NetMHCpan-4.1/) and set `EPIVIP_NETMHCPAN` if its executable is outside `PATH`.

Run the command to generate the C1R motif panels.

```sh
python -m figures.reproduce motifs --source "$SOURCE" --out "$OUT"
```

For Supplementary Figure 1a–d, save [Stopfer et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC7265461/) Supplementary Data 1 as `$SOURCE/data/hipmhc/hipmhc_benchmark.xlsx`. Extract the processed lung and ovarian intensity measurements from `epivip_platform_sources.zip`.

Unpack the intensity measurements and generate Supplementary Figure 1a–d.

```sh
unzip epivip_platform_sources.zip -d "$SOURCE"
python -m figures.reproduce platform --source "$SOURCE" --out "$OUT"
```

For Figure 2i and Supplementary Figure 1h, prepare the lung RNA as described under Figure 3. Download [`SEARCH.zip` from PRIDE PXD034772](https://ftp.pride.ebi.ac.uk/pride/data/archive/2023/03/PXD034772/SEARCH.zip) and extract the noncanonical HLA-I search directory. It contains the original Spectronaut TSV exports and the corresponding search FASTAs.

Extract the search directory and generate the recurrent-peptide panels.

```sh
unzip SEARCH.zip 'SEARCH/SEARCH_non-canonical HLA-I/*' -d "$SOURCE/data/lung"
python -m figures.reproduce recurrent-peptides --source "$SOURCE" --out "$OUT"
```

## Figure 3e and Supplementary Figure 4b–c

Download `epivip_benchmark_models.zip` from Zenodo. It contains the Linear, leave-one-cohort-out and feature-ablation model weights. Extract it into `$SOURCE` once before running the Figure 3 workflows.

```sh
unzip epivip_benchmark_models.zip -d "$SOURCE"
```

Run the command to compare epiVIP, Linear, NetMHCpan EL and mRNA on the same 116 unseen MDA-MB-231 pMHCs used in the eight-method benchmark, and generate the reference-normalization panels.

```sh
python -m figures.reproduce benchmark-cell-line reference --source "$SOURCE" --out "$OUT"
```

The Test-3 abundance scores and reference percentiles are in `$OUT/tables/resource/test3_reference_normalization.tsv`.

## Figure 3c–d and Supplementary Figures 1i and 2–3

Use the epiVIP weights from the repository and the Linear, 11 leave-one-cohort-out and four feature-ablation model fits from `epivip_benchmark_models.zip`. The full benchmark requires the lung cohort's `All_Samples_Quantifications.txt`. Request the expression data through the [Kraemer et al. study](https://doi.org/10.1038/s43018-023-00548-5) and save the file in `$SOURCE/`.

Prepare the lung RNA matrix and generate the leave-one-cohort-out, motif-overlap and ablation panels.

```sh
python -m figures.benchmark.lung_rna \
  --quantifications "$SOURCE/All_Samples_Quantifications.txt" \
  --output "$SOURCE/data/lung/lung_genename_nolog.tsv"
python -m figures.reproduce benchmark-controls --source "$SOURCE" --out "$OUT"
```

For the eight-method benchmark, install the following predictors following their respective installation instructions. Configure the paths for your installations using the environment variables below.

| Predictor | Version or model | Configuration |
| --- | --- | --- |
| [NetMHCpan](https://services.healthtech.dtu.dk/services/NetMHCpan-4.1/) | 4.1 | `EPIVIP_NETMHCPAN` (if outside `PATH`) |
| [BigMHC](https://github.com/KarchinLab/bigmhc/tree/199e890fa69a63646730bcecea0a520e08ca4f02) | EL models, commit `199e890` | `EPIVIP_BIGMHC`; optionally `EPIVIP_BIGMHC_PYTHON` |
| [MHCflurry](https://github.com/openvax/mhcflurry/tree/2.0.6) | 2.0.6, presentation20200611 models | `EPIVIP_MHCFLURRY_PYTHON`; optionally `EPIVIP_MHCFLURRY_MODELS` |
| HLAthena | MSiCE, [Apptainer](https://apptainer.org/) image `docker://ssarkizova/hlathena-external@sha256:e4d9017705271f67d6b555d6cc5e04f952fd13ec3cb7aea5e88434f5de52fca6` | `EPIVIP_HLATHENA_IMAGE` |

Use a separate Python 3.10 environment for MHCflurry. Compatible package versions are listed in [mhcflurry-requirements.txt](benchmark/mhcflurry-requirements.txt). Set the paths to the predictor checkout, Python executable and HLAthena SIF image before running the benchmark.

```sh
export EPIVIP_BIGMHC=/path/to/bigmhc
export EPIVIP_MHCFLURRY_PYTHON=/path/to/mhcflurry-env/bin/python
export EPIVIP_HLATHENA_IMAGE=/path/to/hlathena.sif
```

The context-aware predictors use UniProt and the study-specific search FASTAs. Place the exact FASTAs used for the original database searches under `$SOURCE/data/` using the following paths. Set `EPIVIP_BENCHMARK_FASTAS` if your FASTAs are stored under a separate root.

| Input | Path relative to the FASTA root |
| --- | --- |
| UniProt FASTA for hipMHC and MEK inhibitor | `EDGE/fasta/uniprotkb_taxonomy_id_9606_2024_01_11.fasta` |
| Shared UniProt search FASTA with isoforms, decoys and contaminants | `reference/Uniprot/2024-01-30-decoys-isoforms-contam-UP000005640.fas` |
| Lung specimen-specific FASTAs from PXD034772 | `lung/SEARCH/SEARCH_non-canonical HLA-I/<sample>.fasta` |
| AML specimen-specific FASTAs from PXD018542 | `aml/PXD018542/selected/<sample>/*.fasta` |
| Ovarian specimen-specific FASTAs from PXD014062 | `oc2/PXD014062/selected/<sample>/*.fasta` |

The applicable directories must contain one matching original search FASTA per specimen.

The two generic UniProt FASTAs used in the benchmark are provided in `epivip_benchmark_reference_fastas.zip`. The [search FASTA manifest](benchmark/search_fasta_manifest.tsv) lists the exact filenames and original study download URLs for all specimen-specific search databases.

Extract the generic reference FASTAs into the expected directory.

```sh
unzip epivip_benchmark_reference_fastas.zip -d "$SOURCE"
```

Generate the eight-method benchmark and stratified panels.

```sh
python -m figures.reproduce benchmark benchmark-strata --source "$SOURCE" --out "$OUT"
```

While awaiting access to the lung RNA data, you can run epiVIP prediction for unseen pMHCs from the available benchmark cohorts. The following command excludes lung and outputs the individual predictions. The full benchmark and control figures require the lung RNA matrix.

```sh
python -m figures.benchmark.inference --source "$SOURCE" --exclude-cohort lung --out "$OUT/open_cohorts_epivip.tsv"
```

## Figure 4 and Supplementary Figures 4d and 5

Install NetMHCpan 4.1, NCBI BLAST+ and Biopython. Save the native inputs under `$SOURCE/immunogenicity/`.

- **Alban** — Save [Supplementary Tables 1 and 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC12066197/) as `Alban/rna.xlsx` and `Alban/immunogenicity.xlsx`.
- **Braun** — Save [Supplementary Table 2](https://www.nature.com/articles/s41586-024-08507-5#Sec39) as `Braun/immunogenicity.xlsx`. Apply for tumor RNA-seq access through [dbGaP phs003710](https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs003710). Follow the RNA and HLA preparation steps below.
- **NCI and TESLA assays** — Unpack the [Müller et al. neo-peptide and assay download](https://figshare.com/s/147e67dde683fb769908) as `Neopep_data_org.txt`. Save [Müller et al. Supplemental Table 2](https://doi.org/10.1016/j.immuni.2023.09.002) as `NCI_HLA.xlsx`.
- **NCI and TESLA RNA and HLA** — Apply for tumor RNA-seq access through [NCI dbGaP phs001003](https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs001003) and the [TESLA Phase 1 release on Synapse](https://www.synapse.org/Synapse:syn23446508). Follow the RNA and HLA preparation steps below. The NCI HLA calls are in `NCI_HLA.xlsx`.

### Prepare RNA expression and HLA inputs

For Braun, NCI and TESLA, the repository provides `figures/immunogenicity/preprocess_rna.sh` to align RNA-seq reads with STAR, quantify gene counts with featureCounts and optionally call HLA alleles with OptiType. Install STAR, Subread (featureCounts), RazerS3, SAMtools and OptiType. Use a STAR genome index built from GRCh38 and the GENCODE v45 annotation. For each RNA-seq library, provide the uncompressed FASTQ file(s), STAR index, GTF file and output directory. Set `R2=-` for single-end reads.

Run the script for a library for which HLA calls are already available.

```sh
STAR_INDEX=/path/to/GRCh38_STAR_index
GTF=/path/to/gencode.v45.annotation.gtf
R1=/path/to/reads_1.fastq
R2=/path/to/reads_2.fastq
COUNT_DIR=/path/to/library_counts
bash figures/immunogenicity/preprocess_rna.sh "$STAR_INDEX" "$GTF" "$R1" "$R2" "$COUNT_DIR"
```

For libraries that also require HLA typing, set `HLA_REF` to the OptiType RNA reference FASTA, and supply the HLA output directory and filename prefix in the same command.

```sh
export HLA_REF=/path/to/hla_reference_rna.fasta
OPTITYPE_DIR=/path/to/hla_calls
HLA_PREFIX=library_id
bash figures/immunogenicity/preprocess_rna.sh "$STAR_INDEX" "$GTF" "$R1" "$R2" \
  "$COUNT_DIR" "$OPTITYPE_DIR" "$HLA_PREFIX"
```

Save the per-library outputs and run metadata with these paths relative to `$SOURCE/immunogenicity/`.

| Cohort | Run metadata | featureCounts output | OptiType output |
| --- | --- | --- | --- |
| Braun | `Braun/SraRunTable.csv` | `Braun/tpm/<Run>/Aligned.out.reverse.txt` | `Braun/optitype/<Run>_result.tsv` |
| NCI | `NCI_SraRunTable.csv` | `NCI/<Run>_1/Aligned.out.reverse.txt` | Use `NCI_HLA.xlsx` |
| TESLA | `TESLA_rna_metadata.tsv` | `TESLA/<library>_1/Aligned.out.reverse.txt` | `TESLA/optitype/<library>_result.tsv` |

Download the SRA run tables and TESLA RNA metadata from their respective data repositories. The Braun run table uses `Run` and `biospecimen_repository_sample_id`; the NCI run table uses `Run`, `Assay Type` and `submitted_subject_id`; the TESLA metadata uses `name` and `patientId`. Use the SRA run accession for `<Run>` and the TESLA metadata's library name for `<library>` (excluding the read-pair suffix). Set the corresponding count directory, OptiType output directory and prefix when calling the preprocessing script.

Convert the Braun gene counts to a gene-symbol TPM matrix and combine the HLA calls. The script writes `Braun/braun_genename_nolog.tsv` and `Braun/hlatype.tsv`.

```sh
python -m figures.immunogenicity.braun_rna --runs "$SOURCE/immunogenicity/Braun/SraRunTable.csv" \
  --source "$SOURCE/immunogenicity/Braun" --out "$SOURCE/immunogenicity/Braun"
```

Convert the NCI and TESLA counts to TPM, match the RNA profiles to the assay sample IDs, and combine the cohorts' expression data and TESLA HLA calls. The script writes `NCI_TESLA_genename_nolog.tsv` and `TESLA_hla.tsv`.

```sh
python -m figures.immunogenicity.harmonized_rna --source "$SOURCE/immunogenicity" --out "$SOURCE/immunogenicity"
```

### Generate immunogenicity figures

Download the IEDB peptide reference and generate the immunogenicity panels for all cohorts.

```sh
curl -fL https://raw.githubusercontent.com/LukszaLab/NeoantigenEditing/0126b82b1b4c0d44b6e3f5559c43e6022b8cdbd3/data/iedb.fasta \
  -o "$SOURCE/immunogenicity/iedb.fasta"
python -m figures.reproduce immunogenicity --source "$SOURCE" --out "$OUT"
```

While awaiting access to the other cohorts, the publicly available Alban data can be used independently to generate its Figure 4b–c panels.

```sh
python -m figures.immunogenicity.alban --source "$SOURCE" --out "$OUT"
```

## Figure 5 and spatial Supplementary Figures 6, 7 and 9

The downloaded [SCP3667](https://singlecell.broadinstitute.org/single_cell/study/SCP3667) files should have the following layout under `$SOURCE/data/spatial/SCP3667/`.

| Directory | Files |
| --- | --- |
| `cluster/` | `scp_cluster_spatial.txt` |
| `metadata/` | `scp_metadata.txt` |
| `expression/69f9b20efa49d7e000d9343d/` | `processed_matrix.mtx`, `processed_features.tsv`, `processed_barcodes.tsv` |
| `expression/69f9b16309141bdc33205614/` | `matrix.mtx`, `features.tsv`, `barcodes.tsv` |

Save Supplementary Data 3 from the [Slide-GoTags study](https://www.nature.com/articles/s41587-026-03194-1) as `$SOURCE/data/spatial/41587_2026_3194_MOESM3_ESM.xlsx`.

Run the commands to predict spatial peptide abundance and generate the maps, mutation ranges, regional comparisons and IFN panels.

```sh
python -m figures.spatial.source --source "$SOURCE"
python -m figures.reproduce spatial-maps spatial-mutations spatial-comparisons spatial-ifn --source "$SOURCE" --out "$OUT"
```

## Figure 6, Supplementary Figure 8 and Cox panels

Save the inputs in the corresponding cohort folder under `$SOURCE/icb/`.

- **Liu** — From the [Liu et al. supplementary data](https://pmc.ncbi.nlm.nih.gov/articles/PMC6898788/), save `41591_2019_654_MOESM4_ESM.xlsx`, `41591_2019_654_MOESM2_ESM.xlsx` and the Supplementary Data 2 RNA matrix as `TPM.txt`. Extract `all_muts_12_1_2020_ref_alt_counts_added.maf` from [`data/addData.zip` in the study repository](https://github.com/vanallenlab/schadendorf-pd1/blob/master/data/addData.zip). Apply for sequencing access through [dbGaP phs000452](https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs000452). Save the class I HLA calls for all analyzed samples in `Liu/hla.tsv` with columns `Sample` and `HLA`. Use one row per sample, with comma-separated two-field alleles such as `HLA-A*02:01,HLA-B*07:02,HLA-C*07:02`.
- **SU2C** — Save the [supplementary workbook](https://www.nature.com/articles/s41588-023-01355-5) as `41588_2023_1355_MOESM3_ESM.xlsx`. The workbook supplies the mutation, clonality, HLA and RNA TPM tables. Apply for access to the original sequencing through [dbGaP phs002822](https://www.ncbi.nlm.nih.gov/projects/gap/cgi-bin/study.cgi?study_id=phs002822) if needed.
- **Riaz** — Save [Supplementary Table S2](https://doi.org/10.1016/j.cell.2017.09.028) as `1-s2.0-S0092867417311224-mmc2.xlsx`. Take the pretreatment PyClone tables from the [study repository](https://github.com/riazn/bms038_analysis/tree/master/data/pyclone/pre) and keep them under `bms038_analysis/data/pyclone/pre/`. Download `GSE91061_norm_counts_TPM_GRCh38.p13_NCBI.tsv.gz`, `GSE91061_series_matrix.txt.gz` and `Human.GRCh38.p13.annot.tsv.gz` from [GEO GSE91061](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE91061). Call class I HLA from the public [SRA exomes, PRJNA359359](https://www.ncbi.nlm.nih.gov/bioproject/PRJNA359359) and save the OptiType calls as `optitype/hlatype.tsv` with sample IDs and comma-separated HLA alleles.

Use VEP 113 (GRCh37) and [pVACtools 4.4.1](https://github.com/griffithlab/pVACtools/releases/tag/v4.4.1) with NetMHCpan 4.1 to generate class I neoantigen candidates from the variants and HLA calls. Within each cohort folder, save each sample's report as `<sample>/MHC_Class_I/<sample>.all_epitopes.tsv` under `pvacseq_ba/` for Liu and SU2C or `pre_vacseq_ba/` for Riaz.

The `figures.checkpoint_blockade.variant_inputs` module also generates per-sample VCFs and runs the installed VEP and pVACseq executables. Use its `--help` option for the GRCh37 reference, cache, plugin and IEDB installation arguments.

Run the command to generate `neoantigen_bound_visibility_ref_v3ba.tsv` for Liu and SU2C and `pre_neoantigen_bound_visibility_ref_v3ba.tsv` for Riaz.

```sh
python -m figures.checkpoint_blockade.build_candidates --source "$SOURCE" --output "$SOURCE/icb"
```

Set up an R environment for the enrichment analysis.

```sh
conda create -n epivip-r -c conda-forge -c bioconda r-base=4.2.3 bioconductor-limma bioconductor-fgsea bioconductor-biocparallel -y
```

Run the command from the epiVIP Python environment to predict abundance scores and generate the checkpoint blockade, enrichment and Cox panels. Set `RSCRIPT` to the R executable in the environment above.

```sh
RSCRIPT=/path/to/epivip-r/bin/Rscript
python -m figures.reproduce checkpoint-blockade checkpoint-enrichment checkpoint-covariates --source "$SOURCE" --out "$OUT" --rscript "$RSCRIPT"
```

## Figure 7 and Supplementary Figure 10 computational panels

For Figure 7b and Supplementary Figure 10c, download `HCT116_filtered_dual_guide_cells.h5ad` from [Figshare](https://doi.org/10.25452/figshare.plus.29190726) to `$SOURCE/hct116/`. Use the HCT116 peptide/HLA measurements in `$SOURCE/data/sysmhc5_cell_line/processed/HCT116_peptides_fp.tsv` and the 72 paired EDGE immunopeptidomics and RNA profiles under `$SOURCE/data/EDGE/` from `epiVIP_training.zip`. The repository includes the EDGE-trained median and MAD intensity calibration model (`model/edge_intensity_calibration.npz`).

Run the workflow to aggregate RNA expression by condition, predict HCT116 peptide abundance with epiVIP, estimate median and MAD intensities, and rescale the abundance percentiles. The workflow also refits the EDGE calibration models during bootstrap resampling and generates the HCT116 embedding and peptide-change panels. Run it on a machine with sufficient storage and memory for the H5AD file.

```sh
python -m figures.reproduce hct116 hct116-target --source "$SOURCE" --out "$OUT"
```

For Figure 7a and Supplementary Figure 10b, download `a549_replicate_measurements.tsv.gz` from the [epiVIP Zenodo deposit](https://zenodo.org/records/25466642) and save it under `$SOURCE/data/PSME/`.

Run the command to generate the A549 perturbation panels from the processed measurements.

```sh
python -m figures.reproduce a549 --source "$SOURCE" --out "$OUT"
```

Figure 7d–e and Supplementary Figure 10e–f use the public ImmunoSEQ exports from the [Riaz study](https://doi.org/10.1016/j.cell.2017.09.028) and their matched RNA and HLA inputs. The workflow reuses the GEO RNA files and `optitype/hlatype.tsv` from `$SOURCE/icb/Riaz/` above.

Download the original public ImmunoSEQ archive and prepare the filtered clonotype tables used in the repertoire analysis.

```sh
mkdir -p "$SOURCE/repertoire"
curl -fL https://raw.githubusercontent.com/riazn/bms038_analysis/137111c38a32f8626ee6a436e14ac667bd31b1e7/data/tcr/Immunoseq.tgz \
  -o "$SOURCE/repertoire/Immunoseq.tgz"
python -m figures.repertoire.prepare_immunoseq --archive "$SOURCE/repertoire/Immunoseq.tgz" \
  --out "$SOURCE/repertoire/Immunoseq"
```

Run the command to set up GIANA and generate the TCR repertoire panels.

```sh
git clone https://github.com/s175573/GIANA.git "$SOURCE/GIANA"
git -C "$SOURCE/GIANA" checkout d38aaf508c204d331f329b2f48f8b247448674bd
export EPIVIP_GIANA="$SOURCE/GIANA/GIANA4.py"
python -m figures.reproduce repertoire --source "$SOURCE" --out "$OUT"
```
