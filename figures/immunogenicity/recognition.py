"""Calculate short-peptide recognition scores using the pinned IEDB snapshot."""

from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from Bio import SeqIO
from Bio.Align import PairwiseAligner, substitution_matrices
import numpy as np
import pandas as pd


def recognition(peptides, fasta, scratch):
    if not fasta.is_file():
        raise FileNotFoundError("Obtain data/iedb.fasta from the pinned NeoantigenEditing revision.")
    epitopes = {record.id.split("|")[0]: str(record.seq).upper()
                for record in SeqIO.parse(fasta, "fasta")}
    aligner = PairwiseAligner(mode="local", substitution_matrix=substitution_matrices.load("BLOSUM62"))
    aligner.open_gap_score = -11
    aligner.extend_gap_score = -1
    unique = sorted(set(peptides))
    weights = pd.Series(0., index=unique)
    with TemporaryDirectory(dir=scratch) as directory:
        folder = Path(directory)
        db = folder / "iedb"
        query, hits = folder / "peptides.fasta", folder / "hits.tsv"
        subprocess.run(["makeblastdb", "-in", str(fasta), "-dbtype", "prot", "-out", str(db)],
                       check=True, stdout=subprocess.DEVNULL)
        for start in range(0, len(unique), 100):
            sequences = unique[start:start + 100]
            query.write_text("".join(f">seq_{i}\n{seq}\n" for i, seq in enumerate(sequences)))
            subprocess.run(["blastp", "-db", str(db), "-query", str(query),
                            "-outfmt", "6 qseqid sacc score", "-gapopen", "32767", "-gapextend", "32767",
                            "-evalue", "1e6", "-max_hsps", "1", "-matrix", "BLOSUM62",
                            "-max_target_seqs", "10000000", "-out", str(hits)], check=True)
            if hits.stat().st_size == 0:
                continue
            matches = pd.read_table(hits, names=["query", "epitope", "score"], dtype={"epitope": str})
            matches["epitope"] = matches.epitope.str.split("|", regex=False).str[0]
            for record in matches.drop_duplicates(["query", "epitope"]).itertuples(index=False):
                peptide = sequences[int(record.query.removeprefix("seq_"))]
                score = aligner.score(peptide, epitopes[record.epitope])
                weights.loc[peptide] += np.exp(score - 22.897590714815188)
    return weights / (1 + weights)
