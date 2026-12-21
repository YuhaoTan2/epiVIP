"""Regenerate the representative Figure 5 spatial maps from public plotted coordinates."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Wedge
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from figures.common.style import set_pub_style

GREY = "#dedede"
TOP_DENSITY_QUANTILE = .90


COLORS = {"HA-HD": "#762a83", "LA-HD": "#e66101", "HA-LD": "#1b9e77", "LA-LD": "#377eb8"}
ORDER = ["HA-HD", "LA-HD", "HA-LD", "LA-LD"]
CELL_COLORS = {"Tumor":"#8da0cb", "CD8 T-cell":"#d73027", "CD4 T-cell":"#1a9850", "Other T-cell":"#984ea3", "Myeloid":"#e6ab02", "B-cell":"#66c2a5", "NK":"#e7298a", "Fibroblast":"#a6761d", "Endothelial":"#1b9e77", "Vascular cells":"#7570b3", "Neurones":"#666666", "Oligodendrocyte":"#bdbdbd"}
PAD, GRID, MIN_ANCHORS = 125, 300, 5

def style(ax, limits):
    ax.set(xlim=limits[:2], ylim=limits[2:], xticks=[], yticks=[], aspect="equal")
    for spine in ax.spines.values(): spine.set_visible(False)

def draw_mutations(ax, anchors, colors):
    for r in anchors.itertuples(index=False):
        labels = r.mutation_labels.split(";")
        if len(labels) == 1:
            ax.scatter(r.anchor_x, r.anchor_y, s=17, color=colors[labels[0]], edgecolor="white", linewidth=.22, zorder=15)
        else:
            angles=np.linspace(0,360,len(labels)+1)
            for label,start,end in zip(labels,angles[:-1],angles[1:]):
                ax.add_patch(Wedge((r.anchor_x,r.anchor_y),38,start,end,facecolor=colors[label],edgecolor="white",linewidth=.2,zorder=15))

def region_masks(slide, anchors):
    xy=slide[["X","Y"]].to_numpy(float); lo,hi=xy.min(0),xy.max(0)
    gx,gy=np.mgrid[lo[0]:hi[0]:complex(0,GRID),lo[1]:hi[1]:complex(0,GRID)]
    grid=np.column_stack([gx.ravel(),gy.ravel()]); masks={}
    for label in ORDER:
        group=anchors[anchors.fourway_class.eq(label)]
        if len(group)<MIN_ANCHORS: masks[label]=np.zeros(len(grid),bool); continue
        kde=gaussian_kde(group[["anchor_x","anchor_y"]].to_numpy(float).T)
        density=kde(grid.T); masks[label]=density>np.quantile(density,.90)
    # HA/LA exclusivity is enforced only within HD and within LD.
    hd_ha, hd_la = masks["HA-HD"].copy(), masks["LA-HD"].copy()
    ld_ha, ld_la = masks["HA-LD"].copy(), masks["LA-LD"].copy()
    masks["HA-HD"], masks["LA-HD"] = hd_ha & ~hd_la, hd_la & ~hd_ha
    masks["HA-LD"], masks["LA-LD"] = ld_ha & ~ld_la, ld_la & ~ld_ha
    return gx,gy,{key:value.reshape(gx.shape) for key,value in masks.items()}

def mask_at_points(gx: np.ndarray, gy: np.ndarray, mask: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Nearest-grid membership, adequate for the 300 x 300 rendered mask."""
    ix = np.clip(np.searchsorted(gx[:, 0], x), 0, gx.shape[0] - 1)
    iy = np.clip(np.searchsorted(gy[0, :], y), 0, gy.shape[1] - 1)
    return mask[ix, iy]


def nonwhite_sequential_cmap(name: str, low: float = .28) -> LinearSegmentedColormap:
    """Retain a visible coloured minimum rather than a white map endpoint."""
    parent = plt.get_cmap(name)
    return LinearSegmentedColormap.from_list(
        f"{name}_visible_low", parent(np.linspace(low, 1, 256)), N=256,
    )


def self_discrimination_cmap() -> LinearSegmentedColormap:
    """High-contrast purple scale with no near-white values."""
    return LinearSegmentedColormap.from_list(
        "self_discrimination_visible_low",
        ["#9e9ac8", "#6a3d9a", "#2d004b"],
        N=256,
    )


def abundance_scale(ax: plt.Axes, xmin: float, ymin: float) -> None:
    """500-um scalebar with a clear gap between the bar and its label."""
    # Keep the label clear of the tightly cropped left canvas edge.
    ax.plot([xmin + 600, xmin + 1100], [ymin + 75, ymin + 75], color="black", lw=1, zorder=40)
    ax.text(xmin + 850, ymin + 145, "500 µm", fontsize=6, ha="center")


def plot_kde(ax: plt.Axes, anchors: pd.DataFrame, gx: np.ndarray, gy: np.ndarray, masks: dict[str, np.ndarray], stratum: str) -> None:
    labels = [f"HA-{stratum}", f"LA-{stratum}"]
    for z, label in enumerate(labels, start=2):
        mask = masks[label]
        if mask.any():
            ax.contourf(gx, gy, mask.astype(float), levels=[.5, 1.5], colors=[COLORS[label]], alpha=.34, zorder=z)
            ax.contour(gx, gy, mask.astype(float), levels=[.5], colors=[COLORS[label]], linewidths=.5, zorder=z + 5)
    # Every physical anchor is a mutant anchor.  Draw only anchors inside this
    # panel's HA/LA KDE masks, coloured by the region they occupy.
    for label, short in zip(labels, ["HA", "LA"]):
        included = mask_at_points(gx, gy, masks[label], anchors.anchor_x.to_numpy(), anchors.anchor_y.to_numpy())
        d = anchors.loc[included]
        if len(d):
            ax.scatter(d.anchor_x, d.anchor_y, s=11, color=COLORS[label], edgecolor="white", linewidth=.3, rasterized=True, zorder=20)
    handles = [
        Patch(facecolor=COLORS[labels[0]], alpha=.34, edgecolor=COLORS[labels[0]], label="High abundance"),
        Patch(facecolor=COLORS[labels[1]], alpha=.34, edgecolor=COLORS[labels[1]], label="Low abundance"),
    ]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.04), ncol=1, fontsize=6, frameon=False, columnspacing=.45, handletextpad=.2)


def plot_continuous(ax: plt.Axes, fig: plt.Figure, slide: pd.DataFrame, anchors: pd.DataFrame, field: str, cmap: str, norm: Normalize | None = None) -> None:
    """Plot an anchor field on its observed range for this representative slide."""
    if norm is None:
        values = anchors[field].dropna().to_numpy(float)
        if not len(values):
            raise ValueError(f"No finite {field} values available for RCC_2")
        low, high = float(values.min()), float(values.max())
        # A non-zero span is required by Matplotlib's colour normalisation.
        norm = Normalize(low, high if high > low else low + 1e-8)
    ax.scatter(slide.X, slide.Y, s=1.8, color=GREY, linewidths=0, rasterized=True)
    ax.scatter(anchors.anchor_x, anchors.anchor_y, s=20, c=anchors[field], cmap=cmap, norm=norm, edgecolor="white", linewidth=.25, rasterized=True, zorder=10)
    cax = ax.inset_axes([.17, -.115, .66, .032])
    cb = fig.colorbar(ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_ticks(np.linspace(norm.vmin, norm.vmax, 3))
    cb.ax.tick_params(labelsize=6, length=1.5, pad=1)


def save(fig: plt.Figure, stem: Path) -> None:
    for ext in ["png", "pdf", "svg"]:
        # Preserve the prescribed physical canvas dimensions (especially the
        # 7.5-inch main figure), rather than shrinking them with a tight crop.
        fig.savefig(stem.with_suffix("." + ext), dpi=600, transparent=True)
    plt.close(fig)


GROUPS = {
    "HA_Strong": {"colour": "#e7298a", "label": "High abundance +\nstrong binder"},
    "HA_Weak": {"colour": "#a65628", "label": "High abundance +\nweak binder"},
    "LA_Strong": {"colour": "#66a61e", "label": "Low abundance +\nstrong binder"},
    "LA_Weak": {"colour": "#17becf", "label": "Low abundance +\nweak binder"},
}


def binding_scale(ax: plt.Axes, xmin: float, ymin: float) -> None:
    ax.plot([xmin + 75, xmin + 575], [ymin + 75, ymin + 75],
            color="black", lw=1, zorder=40)
    ax.text(xmin + 325, ymin + 145, "500 µm", fontsize=6,
            ha="center", va="bottom")


def display_grid(slide: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xy = slide[["X", "Y"]].to_numpy(float)
    low, high = xy.min(axis=0), xy.max(axis=0)
    gx, gy = np.mgrid[
        low[0]:high[0]:complex(0, GRID),
        low[1]:high[1]:complex(0, GRID),
    ]
    return gx, gy, np.vstack([gx.ravel(), gy.ravel()])


def single_mask(grid_xy: np.ndarray, anchors: pd.DataFrame) -> np.ndarray:
    if len(anchors) < 5:
        return np.zeros(grid_xy.shape[1], dtype=bool)
    kde = gaussian_kde(anchors[["anchor_x", "anchor_y"]].to_numpy(float).T)
    density = kde(grid_xy)
    return density > np.quantile(density, TOP_DENSITY_QUANTILE)


def make_masks(slide: pd.DataFrame, abundance: pd.DataFrame,
               binding: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    gx, gy, grid_xy = display_grid(slide)
    abundance = abundance[abundance.self_class.eq("LD")].copy()
    binding = binding[binding.self_class.eq("LD")].copy()

    raw_ha = single_mask(grid_xy, abundance[abundance.abundance_class.eq("HA")])
    raw_la = single_mask(grid_xy, abundance[abundance.abundance_class.eq("LA")])
    raw_strong = single_mask(grid_xy, binding[binding.binder_class.eq("Strong")])
    raw_weak = single_mask(grid_xy, binding[binding.binder_class.eq("Weak_only")])

    ha, la = raw_ha & ~raw_la, raw_la & ~raw_ha
    strong, weak = raw_strong & ~raw_weak, raw_weak & ~raw_strong
    masks = {
        "HA_Strong": ha & strong,
        "HA_Weak": ha & weak,
        "LA_Strong": la & strong,
        "LA_Weak": la & weak,
    }
    return gx, gy, {
        name: mask.reshape(gx.shape) for name, mask in masks.items()
    }




def abundance_maps(slide, anchors, mutation_colors, output):
    sample = "RCC_2"
    xmin, xmax = slide.X.min() - PAD, slide.X.max() + PAD
    ymin, ymax = slide.Y.min() - PAD, slide.Y.max() + PAD
    limits = (xmin, xmax, ymin, ymax)
    gx, gy, masks = region_masks(slide, anchors)

    # Compact, equal-aspect layout: no fixed width is required.
    fig, axes = plt.subplots(1, 4, figsize=(5.8, 2.15), sharex=True, sharey=True)
    fig.subplots_adjust(left=.008, right=.992, bottom=.20, top=.84, wspace=.025)
    fig.suptitle(sample, fontsize=7, y=.985)
    titles = ["epiVIP prediction", "Self-discrimination", "HD neoantigen regions", "LD neoantigen regions"]
    for ax, title in zip(axes, titles):
        style(ax, limits); ax.set_title(title, loc="center", fontsize=6.5, pad=2)
    # Sequential blue scale, with a visible blue at its low endpoint and dark
    # navy at high values (not white against the light-gray nuclei).
    plot_continuous(axes[0], fig, slide, anchors, "epivip_abundance_visibility_ref", nonwhite_sequential_cmap("Blues"))
    abundance_scale(axes[0], xmin, ymin)
    # Use a distinct sequential scale for self-discrimination: low values are
    # Medium lavender at the minimum, saturated purple in the middle, and
    # near-black violet at the maximum; no anchor blends into the background.
    plot_continuous(axes[1], fig, slide, anchors, "epitope_distance", self_discrimination_cmap())
    for ax, stratum in zip(axes[2:], ["HD", "LD"]):
        ax.scatter(slide.X, slide.Y, s=1.8, color=GREY, linewidths=0, rasterized=True, zorder=1)
        plot_kde(ax, anchors, gx, gy, masks, stratum)
    save(fig, output / "fig5_RCC_2_top10_main_four_panel")

    # Supplement: one vertical context column.  Each map has the same visual
    # height as an individual main-figure column, with its legend in the row gap.
    fig, axes = plt.subplots(2, 1, figsize=(2.3, 5.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=.035, right=.985, bottom=.115, top=.955, hspace=.58)
    fig.suptitle(sample, fontsize=7, y=.995)
    titles = ["Cell type annotation", "Targeted genotyping"]
    for ax, title in zip(axes, titles):
        style(ax, limits); ax.set_title(title, loc="center", fontsize=6.3, pad=2)
    for cell_type, d in slide.groupby("display_type", sort=True):
        axes[0].scatter(d.X, d.Y, s=1.8, color=CELL_COLORS.get(cell_type, "#999999"), linewidths=0, rasterized=True)
    abundance_scale(axes[0], xmin, ymin)
    types = set(slide.display_type)
    cell_handles = [Line2D([], [], marker="o", linestyle="", markersize=2.7, markerfacecolor=CELL_COLORS[k], markeredgewidth=0, label=k) for k in CELL_COLORS if k in types]
    axes[0].legend(handles=cell_handles, loc="upper center", bbox_to_anchor=(.5, -.07), ncol=3, fontsize=6, frameon=False, columnspacing=.35, handletextpad=.15)
    axes[1].scatter(slide.X, slide.Y, s=1.8, color=GREY, linewidths=0, rasterized=True)
    draw_mutations(axes[1], anchors, mutation_colors)
    axes[1].legend(handles=[Patch(facecolor=mutation_colors[x], edgecolor="none", label=x) for x in mutation_colors], loc="upper center", bbox_to_anchor=(.5, -.07), ncol=2, fontsize=6, frameon=False, columnspacing=.35, handletextpad=.15)
    save(fig, output / "fig5_RCC_2_top10_supplement_two_panel")


def binding_map(slide, abundance, binding, anchors, output):
    gx, gy, masks = make_masks(slide, abundance, binding)
    xmin, xmax = slide.X.min() - PAD, slide.X.max() + PAD
    ymin, ymax = slide.Y.min() - PAD, slide.Y.max() + PAD

    fig, ax = plt.subplots(figsize=(4.8, 1.8))
    fig.subplots_adjust(left=.015, right=.52, bottom=.07, top=.85)
    style(ax, (xmin, xmax, ymin, ymax))
    ax.set_title("RCC_2_met: LD neoantigen regions", fontsize=6.7,
                 pad=2, loc="center")
    ax.scatter(slide.X, slide.Y, s=1.8, color=GREY, linewidths=0,
               rasterized=True, zorder=1)
    for z, (name, specification) in enumerate(GROUPS.items(), start=2):
        mask = masks[name]
        if mask.any():
            ax.contourf(gx, gy, mask.astype(float), levels=[.5, 1.5],
                        colors=[specification["colour"]], alpha=.36, zorder=z)
            ax.contour(gx, gy, mask.astype(float), levels=[.5],
                       colors=[specification["colour"]], linewidths=.55,
                       zorder=z + 6)
        group_anchors = anchors[anchors.group.eq(name)]
        if len(group_anchors):
            ax.scatter(group_anchors.anchor_x, group_anchors.anchor_y, s=13,
                       color=specification["colour"], edgecolor="white",
                       linewidth=.3, rasterized=True, zorder=20)
    binding_scale(ax, xmin, ymin)
    handles = [
        Patch(facecolor=specification["colour"], alpha=.36,
              edgecolor=specification["colour"], label=specification["label"])
        for specification in GROUPS.values()
    ]
    ax.legend(
        handles=handles, loc="center left", bbox_to_anchor=(1.015, .5),
        ncol=1, fontsize=6, frameon=False, borderaxespad=0,
        handletextpad=.22, handlelength=1.0, labelspacing=.85,
    )
    stem = output / "fig5_RCC_2_met_LD_exact_abundance_binding_four_nonoverlapping_KDE"
    save(fig, stem)



def render(inputs, output):
    set_pub_style()
    cells = pd.read_table(inputs / "rcc_display_nuclei.tsv.gz")
    data = pd.read_table(inputs / "rcc_abundance_anchors.tsv")
    binders = pd.read_table(inputs / "rcc_binding_anchors.tsv")
    primary = data.loc[data["sample"].eq("RCC_2")]
    names = sorted(set(";".join(primary.mutation_labels).split(";")))
    cmap = plt.get_cmap("Set2", max(1, len(names)))
    abundance_maps(cells.loc[cells.biosample_id.eq("RCC_2")], primary,
                   {name: cmap(i) for i, name in enumerate(names)}, output)
    metastasis = data.loc[data["sample"].eq("RCC_2_met")]
    binding_map(cells.loc[cells.biosample_id.eq("RCC_2_met")], metastasis, binders,
                metastasis.loc[metastasis.self_class.eq("LD")], output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(args.inputs, args.out)
