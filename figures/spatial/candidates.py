"""Match published pMHCs to mutation-positive tumor nuclei in SCP3667."""

from pathlib import Path
import re

import pandas as pd

from .regions import CELL_TYPE

DISTANCES = Path(__file__).resolve().parents[1] / "immunogenicity/epitope_distance.tsv"
KEY = ["sample", "anchor_cell", "gene", "protein_change", "peptide", "hla"]


def read_cells(source):
    coords = pd.read_table(source / "cluster/scp_cluster_spatial.txt", skiprows=[1])
    meta = pd.read_table(source / "metadata/scp_metadata.txt", skiprows=[1],
                         usecols=["NAME", "biosample_id", CELL_TYPE])
    cells = coords.merge(meta, on="NAME", how="left", validate="one_to_one")
    if cells[["biosample_id", CELL_TYPE]].isna().any().any():
        raise ValueError("Original SCP3667 coordinate and metadata files have unmatched nuclei.")
    return cells.assign(cell_index=cells.index)


def slide_names(sample, available):
    if sample in available:
        return [sample]
    if sample == "RCC_2met":
        return ["RCC_2_met"] if "RCC_2_met" in available else []
    return sorted(slide for slide in available if slide.startswith(sample + "_"))


def candidate_rows(workbook, cells):
    pmhc = pd.read_excel(workbook, sheet_name="Supplementary Table 32", header=1).dropna(how="all")
    mutations = pd.read_excel(workbook, sheet_name="Supplementary Table 4", header=1).dropna(how="all")
    for frame in (pmhc, mutations):
        frame.columns = frame.columns.str.strip()
    human = mutations.loc[mutations.Species.ffill().eq("Human")]
    variants = set(zip(human.Gene.astype(str).str.upper(), human["Protein change"].astype(str)))
    matrix = pd.read_table(DISTANCES, index_col=0)
    maximum = matrix.to_numpy().max()
    pmhc["Sample"] = pmhc.Sample.ffill().astype(str)
    pmhc["Allele"] = pmhc.Allele.astype(str).str.replace(r"^([ABC])(\d{2})(\d{2})$", r"HLA-\1\2:\3", regex=True)
    pmhc = pmhc.rename(columns={"rank.nmhcEL": "netmhcpan_el_rank", "Rank_status": "netmhcpan_class"})
    tumor = cells.loc[cells[CELL_TYPE].eq("Tumor")]
    available = set(cells.biosample_id)
    out = []
    anchors = {}
    for row in pmhc.itertuples(index=False):
        gene, _, change = str(row.Gene).partition("|")
        substitution = re.fullmatch(r"p\.([A-Z])\d+([A-Z])", change)
        if (gene.upper(), change) not in variants or substitution is None:
            continue
        ref, alt = substitution.groups()
        if ref not in matrix.index or alt not in matrix.columns or gene not in tumor:
            continue
        distance = matrix.loc[ref, alt] / maximum
        for sample in slide_names(row.Sample, available):
            if (sample, gene) not in anchors:
                anchors[sample, gene] = tumor.loc[
                    tumor.biosample_id.eq(sample) & tumor[gene].eq(gene + "_MUT"), "cell_index"
                ].to_numpy()
            for index in anchors[sample, gene]:
                out.append(dict(sample=sample, anchor_cell=index, gene=gene, protein_change=change,
                                peptide=row.Peptide, hla=row.Allele, netmhcpan_el_rank=row.netmhcpan_el_rank,
                                netmhcpan_class=row.netmhcpan_class, epitope_distance=distance))
    if not out:
        raise ValueError("The supplement and SCP3667 metadata produced no mutation-positive anchors.")
    return pd.DataFrame(out).drop_duplicates(KEY)
