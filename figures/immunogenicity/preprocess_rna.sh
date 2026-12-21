#!/usr/bin/env bash
set -e

if [[ $# -lt 5 || $# -gt 7 || $# -eq 6 ]]; then
    echo 'Usage: preprocess_rna.sh STAR_INDEX GTF R1 R2 COUNT_DIR [OPTITYPE_DIR HLA_PREFIX]' >&2
    echo 'Use - for R2 with single-end reads. Supply uncompressed FASTQ files.' >&2
    exit 2
fi

index=$1
gtf=$2
read1=$3
read2=$4
counts=$5
reads=("$read1")
pair_flags=()
if [[ "$read2" != "-" ]]; then
    reads+=("$read2")
    pair_flags=(-p --countReadPairs)
fi

mkdir -p "$counts"
STAR --genomeDir "$index" --readFilesIn "${reads[@]}" --runThreadN 8 \
    --outFileNamePrefix "$counts/" --outSAMtype BAM Unsorted
featureCounts -a "$gtf" -t exon -g gene_id -T 8 -s 2 "${pair_flags[@]}" \
    -o "$counts/Aligned.out.reverse.txt" "$counts/Aligned.out.bam"

if [[ $# -eq 7 ]]; then
    : "${HLA_REF:?Set HLA_REF to the OptiType hla_reference_rna.fasta}"
    out=$6
    prefix=$7
    mkdir -p "$out"
    scratch=$(mktemp -d "$out/.fish.XXXXXX")
    trap 'rm -f "$scratch"/read{1,2}.{bam,fq}; rmdir "$scratch"' EXIT

    fish=()
    for i in "${!reads[@]}"; do
        stem="$scratch/read$((i + 1))"
        razers3 -i 95 -m 1 -dr 0 -o "$stem.bam" "$HLA_REF" "${reads[i]}"
        samtools bam2fq "$stem.bam" > "$stem.fq"
        fish+=("$stem.fq")
    done
    OptiTypePipeline.py -i "${fish[@]}" --rna -v -o "$out" --prefix "$prefix"
fi
