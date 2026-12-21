"""Construct the published slide-specific KDE regions and their measurement tables."""

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from figures.common.tables import write_table
from .regional import SCORES

KEY = ["sample", "anchor_cell"]
CELL_TYPE = "Merged_Cluster_Name_scevan_broad"
LABEL = "cluster_based_CD4_CD8_label"
ABUNDANCE = "epivip_abundance_visibility_ref"
SELF = "epitope_distance"
REGIONAL = ["scheme", "sample", "region"]
BROAD_TYPES = ("B_cell", "Endothelial", "Fibroblast", "Myeloid", "NK", "Neurones", "Tumor", "Vascular_cells")


def physical_anchors(predictions, cells, tumor_predictions):
    candidates = predictions.loc[predictions.raw_umi_total.gt(50000)].copy()
    candidates = candidates.dropna(subset=[SELF, ABUNDANCE])
    anchors = candidates.groupby(KEY, as_index=False).agg({ABUNDANCE: "max", SELF: "max"})
    locations = cells.set_index("cell_index").loc[anchors.anchor_cell]
    if not np.array_equal(anchors["sample"], locations["sample"]):
        raise ValueError("Spatial anchor indices do not match the original coordinate order.")
    anchors[["anchor_x", "anchor_y"]] = locations[["X", "Y"]].to_numpy()
    threshold = anchors[ABUNDANCE].median()
    anchors["self_class"] = np.where(anchors[SELF].gt(0.494403), "HD", "LD")
    anchors["abundance_class"] = np.where(anchors[ABUNDANCE].ge(threshold), "HA", "LA")
    anchors["fourway_class"] = anchors.abundance_class + "-" + anchors.self_class

    rank = "netmhcpan_el_rank"
    mutation = ["sample", "gene", "protein_change"]
    best_mutations = candidates.merge(
        predictions.groupby(mutation)[rank].min().rename("best_rank"), on=mutation, validate="many_to_one",
    )
    best = best_mutations.groupby(KEY, as_index=False).best_rank.min()
    if not best.best_rank.lt(2).all():
        raise ValueError("The historical anchor universe requires mutation EL ranks below 2.")
    binding = anchors.merge(best, on=KEY, validate="one_to_one")
    binding["binder_class"] = np.where(binding.best_rank.lt(.5), "Strong", "Weak_only")
    tumor = anchors.drop(columns=ABUNDANCE).merge(
        tumor_predictions.groupby(KEY, as_index=False)[ABUNDANCE].max(), on=KEY, how="left", validate="one_to_one",
    )
    if tumor[ABUNDANCE].isna().any():
        raise ValueError("Some eligible anchors lack tumor-only predictions.")
    tumor["abundance_class"] = np.where(tumor[ABUNDANCE].ge(threshold), "HA", "LA")
    return candidates, anchors, binding, tumor


def kde_mask(coords, anchor_coords):
    kde = gaussian_kde(anchor_coords.T)
    low, high = coords.min(axis=0), coords.max(axis=0)
    gx, gy = np.mgrid[low[0]:high[0]:300j, low[1]:high[1]:300j]
    cutoff = np.quantile(kde(np.vstack([gx.ravel(), gy.ravel()])), .90)
    return kde(coords.T) > cutoff


def assignments(cells, anchors, prefix, column, labels, strata):
    eligible = []
    for sample, slide in cells.groupby("sample", sort=False):
        slide_anchors = anchors.loc[anchors["sample"].eq(sample)]
        xy = slide[["X", "Y"]].to_numpy()
        for stratum in strata:
            groups = slide_anchors.loc[slide_anchors.self_class.eq(stratum)]
            masks = []
            for label in labels:
                points = groups.loc[groups[column].eq(label), ["anchor_x", "anchor_y"]].to_numpy()
                if len(points) >= 5:
                    try:
                        masks.append((label, kde_mask(xy, points)))
                    except np.linalg.LinAlgError:
                        continue
            if not masks:
                continue
            exclusive = np.sum([mask for _, mask in masks], axis=0) == 1
            for label, mask in masks:
                eligible.append(slide.loc[mask & exclusive].assign(scheme=f"{prefix}_{stratum.lower()}", region=label))
    if not eligible:
        raise ValueError(f"No eligible {prefix} KDE regions were constructed.")
    # The historical fits received cells in original coordinate order within each slide.
    order = {sample: index for index, sample in enumerate(cells["sample"].unique())}
    ordered = pd.concat(eligible, ignore_index=True)
    return ordered.assign(slide_order=ordered["sample"].map(order)).sort_values(
        ["slide_order", "cell_index"], kind="stable"
    ).drop(columns="slide_order").reset_index(drop=True)


def intersections(abundance_regions, binding_regions):
    ld = abundance_regions.loc[abundance_regions.scheme.eq("abundance_ld")]
    bind = binding_regions[["cell_index", "region"]].rename(columns={"region": "binding_region"})
    result = ld.merge(bind, on="cell_index", validate="one_to_one")
    result["group"] = result.region + "_" + result.binding_region.replace({"Weak_only": "Weak"})
    return result


def measure_regions(source, cells, tumor_regions, joined, raw_counts):
    from .expression import region_ifn

    abundance_ifn = region_ifn(tumor_regions, raw_counts, cells, REGIONAL)
    binding_ifn = region_ifn(joined, raw_counts, cells, ["sample", "group"])
    types = tumor_regions[CELL_TYPE].str.replace(r"[- ]", "_", regex=True)
    counts = []
    memberships = {f"broad_{label}": types.eq(label) for label in BROAD_TYPES}
    memberships.update({f"allcells_{label}_like": tumor_regions[LABEL].eq(f"{label}-like") for label in ("CD4", "CD8")})
    for name, member in memberships.items():
        summarized = tumor_regions.assign(member=member).groupby(REGIONAL).member.agg(count="sum", total="size")
        counts.append(summarized.reset_index().assign(cell_type=name))
    counts = pd.concat(counts, ignore_index=True)
    # The published family contains cell types observed in at least one region of each scheme.
    counts = counts.loc[counts.groupby(["scheme", "cell_type"])["count"].transform("sum").gt(0)]
    counts = counts.merge(abundance_ifn, on=REGIONAL, how="left", validate="many_to_one")
    if counts.IFN.isna().any():
        raise ValueError("An eligible abundance region lacks tumor IFN.")
    write_table(source, counts, "regional_cell_counts.tsv.gz")
    modules = tumor_regions.loc[tumor_regions[LABEL].eq("CD8-like"), REGIONAL + list(SCORES)]
    write_table(source, modules.merge(abundance_ifn, on=REGIONAL, how="left", validate="many_to_one"), "regional_cd8_scores.tsv.gz")
    modules = joined.loc[joined[LABEL].eq("CD8-like"), ["sample", "group", "cell_index", *SCORES]]
    scores = modules.merge(binding_ifn, on=["sample", "group"], how="left", validate="many_to_one")
    if scores[list(SCORES) + ["IFN"]].isna().any().any():
        raise ValueError("An eligible CD8-like nucleus lacks a module or regional IFN measurement.")
    write_table(source, scores, "ld_intersection_cd8_scores.tsv.gz")
