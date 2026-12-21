"""Regenerate Figure 7d–e and the related supplementary panels from gridded densities."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd
from scipy.ndimage import label as label_regions

from figures.common.style import set_pub_style

COORDS = ("tSNE1", "tSNE2")


def plot_main_ratio_1x3_shared_cbar(
    cache,
    label_with="Samples with K/R-favoring HLA",
    label_wo="Samples without K/R-favoring HLA",
    figsize=(5.8, 2.2),
    wspace=0.28,
    cbar_pad=0.015,
    cbar_fraction=0.035,
    out_prefix=None,
):
    import matplotlib.pyplot as plt
    import numpy as np

    extent = cache["extent"]
    v = cache["ratio_v"]
    genes = list(cache["genes"])

    cmap_ratio = plt.cm.coolwarm.copy()
    cmap_ratio.set_bad("white")

    panels = [
        (cache["hla"]["R"], "Samples with vs without\nK/R-favoring HLA"),
    ]
    for gene in genes:
        panels.append((cache["gene"][gene]["R"], f"{label_with}\n{gene} High vs Low"))

    fig, axes = plt.subplots(
        1, len(panels),
        figsize=figsize,
        squeeze=False,
        gridspec_kw=dict(wspace=wspace),
    )
    axes = axes[0]

    ims = []
    for ax, (ratio_map, title) in zip(axes, panels):
        ims.append(ax.imshow(ratio_map, origin="lower", extent=extent, aspect="auto",
                             cmap=cmap_ratio, vmin=-v, vmax=v))
        ax.set_title(title)

    for i, ax in enumerate(axes):
        ax.set_xlabel("tSNE1")
        ax.set_ylabel("tSNE2" if i == 0 else "")
        ax.tick_params(length=2.5, width=0.6)

    cbar = fig.colorbar(
        ims[0],
        ax=axes,
        fraction=cbar_fraction,
        pad=cbar_pad,
    )
    cbar.set_label("Log2 Density Ratio")

    if out_prefix:
        plt.savefig(f"{out_prefix}.svg", bbox_inches="tight", transparent=True)

    return fig


def plot_supp_density_3x2(
    cache,
    label_with="Samples with K/R-favoring HLA",
    label_wo="Samples without K/R-favoring HLA",
    figsize=(5, 4.4),
    hspace=0.32,
    wspace=0.18,
    cbar_pad=0.015,
    cbar_fraction=0.045,
    out_prefix=None,
):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.ticker import ScalarFormatter

    extent = cache["extent"]
    genes = list(cache["genes"])

    cmap = plt.cm.viridis.copy()
    cmap.set_bad("white")

    rows = [("hla", label_with, label_wo)]
    rows.extend((gene, f"{label_with}\n{gene} high", f"{label_with}\n{gene} low") for gene in genes)

    fig, axes = plt.subplots(
        len(rows), 2,
        figsize=figsize,
        squeeze=False,
        gridspec_kw=dict(hspace=hspace, wspace=wspace),
    )

    for r, (key, tA, tB) in enumerate(rows):
        axA = axes[r, 0]
        axB = axes[r, 1]

        if key == "hla":
            zA = cache["hla"]["zA_plot"]
            zB = cache["hla"]["zB_plot"]
        else:
            zA = cache["gene"][key]["zA_plot"]
            zB = cache["gene"][key]["zB_plot"]

        vmax = float(np.nanmax([np.nanmax(zA), np.nanmax(zB)]))
        if not np.isfinite(vmax) or vmax <= 0:
            vmax = 1.0

        imA = axA.imshow(zA, origin="lower", extent=extent, aspect="auto",
                         cmap=cmap, vmin=0, vmax=vmax)
        axB.imshow(zB, origin="lower", extent=extent, aspect="auto",
                   cmap=cmap, vmin=0, vmax=vmax)

        axA.set_title(tA)
        axB.set_title(tB)

        for ax in (axA, axB):
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.tick_params(length=2.5, width=0.6)

        axA.set_ylabel("tSNE2")
        axB.set_ylabel("")

        if r < len(rows) - 1:
            axA.set_xlabel("")
            axB.set_xlabel("")
        else:
            axA.set_xlabel("tSNE1")
            axB.set_xlabel("tSNE1")

        cbar = fig.colorbar(
            imA,
            ax=[axA, axB],
            fraction=cbar_fraction,
            pad=cbar_pad,
        )
        cbar.set_label("Density")

        fmt = ScalarFormatter(useMathText=True)
        fmt.set_powerlimits((-2, 2))
        cbar.formatter = fmt
        cbar.update_ticks()
        cbar.ax.yaxis.get_offset_text().set_x(3.5)

    if out_prefix:
        plt.savefig(f"{out_prefix}.svg", bbox_inches="tight", transparent=True)

    return fig


def plot_full_density_ratio_3x3(
    cache,
    label_with="K/R-favoring HLA",
    label_wo="Non–K/R-favoring HLA",
    figsize=(7.5, 4.4),
    hspace=0.32,
    wspace=0.10,
    spacer_width=0.18,
    den_cbar_pad=0.015,
    den_cbar_fraction=0.040,
    ratio_cbar_pad=0.020,
    ratio_cbar_fraction=0.040,
    offset_text_x=3.5,
    out_prefix=None,
):
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.gridspec import GridSpec
    from matplotlib.ticker import ScalarFormatter

    extent = cache["extent"]
    genes = list(cache["genes"])

    cmap_den = plt.cm.viridis.copy()
    cmap_den.set_bad("white")

    cmap_ratio = plt.cm.coolwarm.copy()
    cmap_ratio.set_bad("white")

    rows = [
        (
            cache["hla"]["zA_plot"],
            cache["hla"]["zB_plot"],
            cache["hla"]["R"],
            label_with,
            label_wo,
            f"Samples with vs without\n{label_with}",
        )
    ]
    rows.extend(
        (
            cache["gene"][gene]["zA_plot"],
            cache["gene"][gene]["zB_plot"],
            cache["gene"][gene]["R"],
            f"{label_with}\n{gene} High",
            f"{label_with}\n{gene} Low",
            f"{label_with}\n{gene} High/Low",
        )
        for gene in genes
    )

    fig = plt.figure(figsize=figsize)

    gs = GridSpec(
        len(rows), 4,
        figure=fig,
        hspace=hspace,
        wspace=wspace,
        width_ratios=[1.0, 1.0, spacer_width, 1.0],
    )

    for r, (zA, zB, R, tA, tB, tR) in enumerate(rows):
        axA = fig.add_subplot(gs[r, 0])
        axB = fig.add_subplot(gs[r, 1])

        axS = fig.add_subplot(gs[r, 2])
        axS.axis("off")

        axR = fig.add_subplot(gs[r, 3])

        vmax = float(np.nanmax([np.nanmax(zA), np.nanmax(zB)]))
        if not np.isfinite(vmax) or vmax <= 0:
            vmax = 1.0

        imA = axA.imshow(zA, origin="lower", extent=extent, aspect="auto",
                         cmap=cmap_den, vmin=0, vmax=vmax)
        axB.imshow(zB, origin="lower", extent=extent, aspect="auto",
                   cmap=cmap_den, vmin=0, vmax=vmax)

        vals = np.abs(R[np.isfinite(R)])
        v_row = float(np.nanquantile(vals, 0.99)) if vals.size else 1.0
        if not np.isfinite(v_row) or v_row <= 0:
            v_row = 1.0

        imR = axR.imshow(R, origin="lower", extent=extent, aspect="auto",
                         cmap=cmap_ratio, vmin=-v_row, vmax=v_row)

        axA.set_title(tA)
        axB.set_title(tB)
        axR.set_title(tR)

        for c, ax in enumerate([axA, axB, axR]):
            ax.set_xlim(extent[0], extent[1])
            ax.set_ylim(extent[2], extent[3])
            ax.tick_params(length=2.5, width=0.6)
            if r < len(rows) - 1:
                ax.set_xlabel("")
            else:
                ax.set_xlabel("tSNE1")

            if c == 0:
                ax.set_ylabel("tSNE2")
            else:
                ax.set_ylabel("")

        cb_den = fig.colorbar(
            imA,
            ax=[axA, axB],
            fraction=den_cbar_fraction,
            pad=den_cbar_pad,
        )
        cb_den.set_label("Density")

        fmt = ScalarFormatter(useMathText=True)
        fmt.set_powerlimits((-2, 2))
        cb_den.formatter = fmt
        cb_den.update_ticks()
        cb_den.ax.yaxis.get_offset_text().set_x(offset_text_x)

        cb_rat = fig.colorbar(
            imR,
            ax=axR,
            fraction=ratio_cbar_fraction,
            pad=ratio_cbar_pad,
        )
        cb_rat.set_label("Log2 Density Ratio")

    if out_prefix:
        plt.savefig(f"{out_prefix}.svg", bbox_inches="tight", transparent=True)

    return fig


def render_maps(plotted, condition, panel, output):
    x, y = (plotted[coord].unique() for coord in COORDS)
    shape = (len(y), len(x))
    maps = {
        name: {key: plotted[f"{name}_{key}"].to_numpy().reshape(shape)
               for key in ("zA_plot", "zB_plot", "R")}
        for name in ("hla", "PSME4")
    }
    hla, psme4 = (maps[name]["R"] for name in ("hla", "PSME4"))
    shared = (hla >= np.nanquantile(hla, .8)) & (psme4 >= np.nanquantile(psme4, .8))
    regions, n_regions = label_regions(shared)
    assert n_regions > 0
    largest = 1 + np.bincount(regions.ravel())[1:].argmax()
    points = plotted.loc[(regions == largest).ravel(), COORDS].to_numpy()
    center = points.mean(axis=0)
    variances, directions = np.linalg.eigh(np.cov(points.T))
    radius = np.linalg.norm(((points - center) @ directions) / np.sqrt(variances), axis=1)
    width, height = 2 * np.sqrt(variances) * radius.max()
    angle = np.degrees(np.arctan2(directions[1, 0], directions[0, 0]))

    cache = {"extent": [x[0], x[-1], y[0], y[-1]], "genes": ["PSME4"],
             "hla": maps["hla"], "gene": maps}
    fig = plot_full_density_ratio_3x3(
        cache, label_with="K/R-favoring HLA", label_wo="Other HLA",
        figsize=(7.4, 4.5), wspace=.30, spacer_width=0., out_prefix=None)
    # The rightmost image axes in each row show the two log-ratio maps.
    image_axes = [ax for ax in fig.axes if ax.images]
    for ax in image_axes[2::3]:
        ax.add_patch(Ellipse(center, width, height, angle=angle, fill=False,
                             edgecolor="black", linestyle="--", linewidth=.9))
    if condition == "pre":
        fig.savefig(output / "supplementary_figure10f.svg", bbox_inches="tight", transparent=True)
    label = "Pretreatment" if condition == "pre" else "On-treatment"
    fig.text(.035, .91, panel, weight="bold", fontsize=9)
    fig.text(.50, .93, label, ha="center", fontsize=8)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"patient_density_{condition}.{extension}", bbox_inches="tight", transparent=True)
    plt.close(fig)
    if condition == "on":
        ratios = np.concatenate([np.abs(ratio[np.isfinite(ratio)]) for ratio in (hla, psme4)])
        cache["ratio_v"] = float(np.quantile(ratios, .99))
        main = plot_main_ratio_1x3_shared_cbar(
            cache, label_with="K/R-favoring HLA", figsize=(5.2, 2.3), wspace=.28, cbar_pad=.04)
        for ax in [ax for ax in main.axes if ax.images]:
            ax.add_patch(Ellipse(center, width, height, angle=angle, fill=False,
                                 edgecolor="black", linestyle="--", linewidth=.9))
        supplement = plot_supp_density_3x2(
            cache, label_with="K/R-favoring HLA", label_wo="Other HLA",
            figsize=(5, 4.5), hspace=.35, wspace=.25)
        for fig, stem in ((main, "figure7de"), (supplement, "supplementary_figure10e")):
            fig.savefig(output / f"{stem}.svg", bbox_inches="tight", transparent=True)
            plt.close(fig)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pre", type=Path, required=True)
    parser.add_argument("--on", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    set_pub_style()
    render_maps(pd.read_table(args.pre), "pre", "a", args.out)
    render_maps(pd.read_table(args.on), "on", "b", args.out)
