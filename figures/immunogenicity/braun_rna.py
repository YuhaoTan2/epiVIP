"""Build Braun figure inputs from native STAR/featureCounts and OptiType outputs."""

import argparse
from pathlib import Path

import pandas as pd

GENE_MAP = Path(__file__).resolve().parents[1] / "benchmark/ensembl_gene_symbols.tsv.gz"


def run_tpm(path):
    counts = pd.read_table(path, comment="#")
    libraries = [column for column in counts if column.endswith(".bam")]
    if len(libraries) != 1:
        raise ValueError("Expected one library per featureCounts export.")
    rpk = counts[libraries[0]].div(counts.Length / 1000)
    genes = counts.Geneid.str.split(".").str[0].rename("ENSEMBL_ID")
    return (rpk.div(rpk.sum()) * 1e6).groupby(genes).sum().rename("TPM")


def build(run_table, source, output):
    runs = pd.read_csv(run_table, usecols=["Run", "biospecimen_repository_sample_id"]).dropna()
    runs = runs.loc[runs.biospecimen_repository_sample_id.str.contains("Tumor_RNA")]
    mapping = pd.read_table(GENE_MAP, usecols=["ENSEMBL_ID", "GENE_NAME"])
    rna, genotypes = {}, {}
    for run, biospecimen in runs.itertuples(index=False, name=None):
        sample = biospecimen.split("-")[1].split("_")[0]
        if sample in rna:
            raise ValueError("Duplicate Braun tumour RNA profile in the run table.")
        tpm = run_tpm(source / "tpm" / run / "Aligned.out.reverse.txt")
        rna[sample] = mapping.merge(tpm, on="ENSEMBL_ID").groupby("GENE_NAME").TPM.sum()
        typing = pd.read_table(source / "optitype" / f"{run}_result.tsv",
                               usecols=["A1", "A2", "B1", "B2", "C1", "C2"])
        genotypes[sample] = ",".join("HLA-" + hla for hla in sorted(set(typing.to_numpy().ravel())))
    if not rna:
        raise ValueError("The SRA run table lists no tumour RNA profiles.")
    output.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rna).T.to_csv(output / "braun_genename_nolog.tsv", sep="\t")
    pd.Series(genotypes, name="HLA").rename_axis("Patient").to_csv(output / "hlatype.tsv", sep="\t")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.runs, args.source, args.out)
