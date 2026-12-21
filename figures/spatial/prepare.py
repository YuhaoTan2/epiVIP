"""Join original spatial coordinates, anchor phenotypes and pMHC annotations."""

from hashlib import sha256
import json

import pandas as pd

from figures.common.tables import write_table

from .regional import comparisons as prepare_comparisons, ifn as prepare_ifn

BASE = "spatial_figure_inputs"
ANCHORS = "abundance_anchors.tsv.gz"
PEPTIDES = "mutation_anchor_predictions.tsv.gz"


def maps(root, output):
    base = root / BASE
    public = root / "data/spatial/SCP3667"
    coords = pd.read_table(public / "cluster/scp_cluster_spatial.txt", skiprows=[1], usecols=["NAME", "X", "Y"])
    expected = pd.read_table(base / "coordinate_order_sha256.tsv.gz").sha256.item()
    if sha256("\n".join(coords.NAME).encode()).hexdigest() != expected:
        raise ValueError("Download the original, unsorted SCP3667 spatial-coordinate file.")
    meta = pd.read_table(public / "metadata/scp_metadata.txt", skiprows=[1],
                         usecols=["NAME", "biosample_id", "Merged_Cluster_Name_scevan_broad"])
    cells = coords.merge(meta, how="left", on="NAME", validate="one_to_one")
    cells["cell_index"] = cells.index
    annotation = pd.read_table(base / "rcc_tcell_annotations.tsv.gz",
                               usecols=["cell_index", "cluster_based_CD4_CD8_label"])
    cells = cells.merge(annotation, on="cell_index", how="left", validate="one_to_one")
    cells["display_type"] = cells.Merged_Cluster_Name_scevan_broad
    for phenotype in ("CD8", "CD4"):
        cells.loc[cells.cluster_based_CD4_CD8_label.eq(phenotype + "-like"), "display_type"] = phenotype + " T-cell"
    other = cells.Merged_Cluster_Name_scevan_broad.eq("T-cell") & ~cells.cluster_based_CD4_CD8_label.isin(["CD8-like", "CD4-like"])
    cells.loc[other, "display_type"] = "Other T-cell"
    names = ["RCC_2", "RCC_2_met"]
    write_table(output, cells.loc[cells.biosample_id.isin(names), ["X", "Y", "biosample_id", "display_type"]], "rcc_display_nuclei.tsv.gz")

    abundance = pd.read_table(base / ANCHORS)
    abundance = abundance.loc[abundance["sample"].isin(names)].copy()
    locations = cells.set_index("cell_index").loc[abundance.anchor_cell]
    if not (locations.biosample_id.to_numpy() == abundance["sample"].to_numpy()).all():
        raise ValueError("SCP3667 coordinates and metadata do not match the published RCC anchors.")
    abundance[["anchor_x", "anchor_y"]] = locations[["X", "Y"]].to_numpy()
    mutation = pd.read_table(base / PEPTIDES,
                             usecols=["sample", "anchor_cell", "gene", "protein_change", "raw_umi_total"])
    mutation = mutation.loc[mutation["sample"].isin(names) & mutation.raw_umi_total.gt(50000)].copy()
    mutation["label"] = mutation.gene + " " + mutation.protein_change
    label = mutation.groupby(["sample", "anchor_cell"], as_index=False).label.agg(lambda x: ";".join(sorted(set(x))))
    abundance = abundance.merge(label.rename(columns={"label": "mutation_labels"}), on=["sample", "anchor_cell"],
                                how="left", validate="one_to_one")
    abundance["mutation_labels"] = abundance.mutation_labels.fillna("Unresolved mutation")
    labels = pd.read_table(base / "rcc_met_ld_groups.tsv.gz",
                           usecols=["sample", "cell_index", "group"])
    labels = labels.loc[labels["sample"].eq("RCC_2_met")].rename(columns={"cell_index": "anchor_cell"})
    abundance = abundance.merge(labels, on=["sample", "anchor_cell"], how="left", validate="one_to_one")
    keys = ["sample", "anchor_x", "anchor_y", "epivip_abundance_visibility_ref", "epitope_distance",
            "fourway_class", "self_class", "abundance_class", "mutation_labels", "group"]
    write_table(output, abundance[keys], "rcc_abundance_anchors.tsv")
    binding = pd.read_table(base / "binding_anchors.tsv.gz")
    binding = binding.loc[binding["sample"].eq("RCC_2_met"), ["anchor_x", "anchor_y", "self_class", "binder_class"]]
    write_table(output, binding, "rcc_binding_anchors.tsv")


def mutation_ranges(root, output):
    key = ["sample", "gene", "protein_change"]
    abundance = "epivip_abundance_visibility_ref"
    self_score = "epitope_distance"
    anchors = pd.read_table(root / BASE / ANCHORS, usecols=["sample", "anchor_cell", abundance])
    threshold = float(anchors[abundance].median())
    counts = anchors.groupby("sample").size()
    slides = counts.index[counts.ge(5)].tolist()
    if len(slides) != 9:
        raise ValueError(f"Expected nine slides with at least five physical anchors, found {len(slides)}")
    sites = anchors.loc[anchors["sample"].isin(slides), ["sample", "anchor_cell"]].drop_duplicates()
    candidates = pd.read_table(root / BASE / PEPTIDES, usecols=[*key, "anchor_cell", self_score, abundance])
    selected = candidates.merge(sites, on=["sample", "anchor_cell"], validate="many_to_one")
    if not selected.groupby(key)[self_score].nunique().le(1).all():
        raise ValueError("Expected a single self-discrimination score for each slide and mutation")
    points = selected.groupby([*key, "anchor_cell"], as_index=False).agg(
        **{abundance: (abundance, "max"), self_score: (self_score, "first")})
    ranges = points.groupby(key, as_index=False).agg(
        self_discrimination=(self_score, "first"), n_spatial_sites=("anchor_cell", "nunique"),
        abundance_min=(abundance, "min"), abundance_median=(abundance, "median"), abundance_max=(abundance, "max"))
    write_table(output, points[[*key, abundance]], "spatial_mutation_points.tsv.gz")
    write_table(output, ranges, "spatial_mutation_ranges.tsv")
    (output / "spatial_mutation_config.json").write_text(
        json.dumps({"slides": slides, "threshold": threshold}, indent=2) + "\n")


def comparisons(root, output):
    prepare_comparisons(root / BASE, output)


def ifn(root, output):
    prepare_ifn(root / BASE, output)
