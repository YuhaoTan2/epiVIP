"""Generate the Figure 6 VEP and pVACseq inputs from the study variant calls."""

import argparse
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory

from . import build_candidates as candidates
from .study_data import COHORTS, clinical_data, expression_data
from .target_data import hla_calls

COLUMNS = ["Sample", "Chromosome", "Position", "Reference", "Alternate", "Genotype"]


def genotype(ref, alt, first, second):
    alleles = [ref, *alt.split(",")]
    return "/".join(str(alleles.index(value)) if value in alleles else "." for value in (first, second))


def variant_rows(directory, cohort, samples):
    if cohort == "Riaz":
        mutations, _ = candidates.riaz_mutations(directory, samples)
        fields = mutations.VariantID.str.rsplit("_", n=4, expand=True).iloc[:, 1:]
        fields.columns = COLUMNS[1:5]
        return fields.assign(Sample=mutations.Patient, Genotype="0/1")[COLUMNS].drop_duplicates()

    loader = candidates.liu_variant_rows if cohort == "Liu" else candidates.su2c_variant_rows
    frame = loader(directory, samples).copy()
    if cohort == "SU2C":
        frame["Alternate"] = candidates.alternate_alleles(frame)
    sample = "Patient" if cohort == "Liu" else "Tumor_Sample_Barcode"
    frame = frame.rename(columns={sample: "Sample", "Start_position": "Position", "Reference_Allele": "Reference"})
    frame["Genotype"] = "0/1"
    if cohort == "Liu":
        frame["Genotype"] = [
            genotype(*row) for row in frame[["Reference", "Alternate", "Tumor_Seq_Allele1",
                                             "Tumor_Seq_Allele2"]].itertuples(index=False, name=None)
        ]
    return frame[COLUMNS].drop_duplicates()


def write_vcf(path, sample, variants):
    valid = (variants.Chromosome.astype(str).str.fullmatch(r"[A-Za-z0-9_.-]+", na=False)
             & variants.Reference.str.fullmatch("[ACGTN]+", case=False, na=False)
             & variants.Alternate.str.fullmatch("[ACGTN]+(?:,[ACGTN]+)*", case=False, na=False)
             & variants.Position.astype(str).str.fullmatch("[1-9][0-9]*", na=False))
    if not valid.all():
        raise ValueError(f"{len(variants) - valid.sum()} variant rows cannot be written as VCF substitutions.")
    with path.open("w") as handle:
        handle.write("##fileformat=VCFv4.2\n")
        handle.write('##FORMAT=<ID=GT,Number=1,Type=String,Description="Genotype">\n')
        handle.write(f"#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t{sample}\n")
        for _, chrom, pos, ref, alt, gt in variants.itertuples(index=False, name=None):
            handle.write(f"{chrom}\t{pos}\t.\t{ref}\t{alt}\t.\t.\t.\tGT\t{gt}\n")


def pvac_alleles(alleles):
    formatted = []
    for allele in alleles:
        match = re.fullmatch(r"HLA-([ABC])\*?(\d{2}):(\d{2})", allele)
        if not match:
            raise ValueError("Expected two-field HLA-A, -B or -C calls.")
        formatted.append(f"HLA-{match[1]}*{match[2]}:{match[3]}")
    return ",".join(dict.fromkeys(formatted))


def run_sample(folder, sample, variants, alleles, args):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", sample) or sample in {".", "..", "vcf"}:
        raise ValueError("Expected an original study sample ID suitable for a filename.")
    output = folder / sample
    report = Path("MHC_Class_I") / f"{sample}.all_epitopes.tsv"
    if not args.vcf_only and (output / report).is_file():
        return
    if not args.vcf_only and output.exists():
        raise FileExistsError(f"Move the incomplete pVACseq directory before retrying: {output}")
    inputs = folder / "vcf"
    inputs.mkdir(parents=True, exist_ok=True)
    vcf = inputs / f"{sample}.vcf"
    write_vcf(vcf, sample, variants)
    if args.vcf_only:
        return
    with TemporaryDirectory(dir=folder, prefix=".candidate-") as pending:
        tmp = Path(pending)
        annotated = tmp / "annotated.vcf"
        subprocess.run([
            args.vep, "--input_file", str(vcf), "--output_file", str(annotated), "--format", "vcf", "--vcf",
            "--symbol", "--terms", "SO", "--tsl", "--biotype", "--hgvs", "--fasta", str(args.fasta),
            "--offline", "--cache", "--dir_cache", str(args.vep_cache), "--cache_version", "113",
            "--plugin", "Frameshift", "--plugin", "Wildtype", "--assembly", "GRCh37",
            "--dir_plugins", str(args.vep_plugins),
        ], check=True)
        result = tmp / "pvac"
        subprocess.run([
            args.pvacseq, "run", str(annotated), sample, pvac_alleles(alleles), "NetMHCpan", str(result),
            "-t", str(args.threads), "--iedb-install-directory", str(args.iedb),
        ], check=True)
        if not (result / report).is_file():
            raise FileNotFoundError("pVACseq completed without its class I all-epitopes report.")
        result.replace(output)


def prepare(source, cohort, args):
    directory = source / "icb" / cohort
    samples = clinical_data(directory, cohort).Sample.dropna().unique()
    if args.sample:
        samples = sorted(set(samples) & set(args.sample))
        if not samples:
            raise ValueError(f"Requested samples are absent from the {cohort} clinical cohort.")
    expression = expression_data(directory, cohort, samples, collapse=False)
    variants = variant_rows(directory, cohort, expression.columns)
    if variants.empty:
        raise ValueError(f"No {cohort} study variant calls matched the requested RNA profiles.")
    calls = {}
    if not args.vcf_only:
        calls = hla_calls(directory, cohort, variants.Sample.unique().tolist())
    folder = directory / candidates.PVAC_FOLDERS[cohort]
    for sample, rows in variants.groupby("Sample"):
        run_sample(folder, sample, rows, calls.get(sample), args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cohort", choices=COHORTS, action="append")
    parser.add_argument("--sample", action="append", help="Limit to samples in one selected cohort")
    parser.add_argument("--fasta", type=Path, help="GRCh37 primary assembly FASTA")
    parser.add_argument("--vep-cache", type=Path, help="Directory containing the VEP 113 GRCh37 cache")
    parser.add_argument("--vep-plugins", type=Path, help="Directory with pVACseq Frameshift and Wildtype plugins")
    parser.add_argument("--iedb", type=Path, help="IEDB installation directory containing mhc_i")
    parser.add_argument("--vep", default="vep")
    parser.add_argument("--pvacseq", default="pvacseq")
    parser.add_argument("--threads", type=int, default=6)
    parser.add_argument("--vcf-only", action="store_true", help="Generate only the per-sample genotype VCFs")
    args = parser.parse_args()
    if args.sample and len(args.cohort or []) != 1:
        parser.error("--sample requires exactly one --cohort")
    if not args.vcf_only and not all([args.fasta, args.vep_cache, args.vep_plugins, args.iedb]):
        parser.error("Supply --fasta, --vep-cache, --vep-plugins and --iedb for VEP and pVACseq.")
    for cohort in args.cohort or COHORTS:
        prepare(args.source.resolve(), cohort, args)


if __name__ == "__main__":
    main()
