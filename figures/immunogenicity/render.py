"""Plot the immunogenicity and vaccination panels from computed statistics."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, gaussian_kde, spearmanr, ttest_ind
import seaborn as sns

from figures.common.style import set_pub_style


def save(fig, stem):
    for ext in ("svg", "png", "pdf"):
        fig.savefig(stem.with_suffix("." + ext), bbox_inches="tight", transparent=True)
    plt.close(fig)


def plot_original_forest(results: pd.DataFrame, output: Path) -> None:
    aggregate = (
        results.groupby(["dataset", "stratify_by"], as_index=False)
        .agg(mean_coef=("coef", "mean"), lo=("ci_low", "min"), hi=("ci_high", "max"), min_p=("p_two_sided", "min"))
    )
    summary = aggregate.groupby("stratify_by").agg(
        overall_mean_coef=("mean_coef", "mean"), min_p_any=("min_p", "min")
    )
    negative = summary.index[summary["overall_mean_coef"] < 0].tolist()
    positive = summary.index[summary["overall_mean_coef"] >= 0].tolist()
    negative = summary.loc[negative, "min_p_any"].sort_values().index.tolist()
    positive = summary.loc[positive, "min_p_any"].sort_values().index.tolist()
    limits = np.r_[aggregate["lo"].to_numpy(), aggregate["hi"].to_numpy(), aggregate["mean_coef"].to_numpy()]
    y_max = max(float(np.max(np.abs(limits[np.abs(limits) < 3]))), 1e-6)

    set_pub_style()
    figure, axes = plt.subplots(
        1, 2, figsize=(4, 1.5), sharey=True,
        gridspec_kw={"width_ratios": [max(len(negative), 1), max(len(positive), 1)], "wspace": 0.15},
    )
    colors = {"NCI": "C0", "TESLA": "C1"}
    dodge = {"NCI": -0.15, "TESLA": 0.15}

    for axis, order, title in zip(axes, [negative, positive], ["Negative interaction", "Positive interaction"]):
        panel = aggregate[aggregate["stratify_by"].isin(order)].copy()
        location = {feature: index for index, feature in enumerate(order)}
        axis.axhline(0, color="black", lw=0.6, ls="--")
        for cohort, subset in panel.groupby("dataset"):
            x = np.array([location[feature] for feature in subset["stratify_by"]]) + dodge[cohort]
            y = np.clip(subset["mean_coef"].to_numpy(), -y_max, y_max)
            low = np.maximum(subset["lo"].to_numpy(), -y_max)
            high = np.minimum(subset["hi"].to_numpy(), y_max)
            axis.errorbar(
                x, y, yerr=np.vstack([y - low, high - y]), fmt="o", capsize=2,
                linewidth=0.6, markersize=3, color=colors[cohort], label=cohort,
            )
        axis.set_xlim(-0.6, len(order) - 0.4)
        axis.set_ylim(-y_max, y_max)
        axis.set_xticks(np.arange(len(order)), order, rotation=30, ha="right")
        axis.set_title(title)
    axes[0].set_ylabel(r"Interaction coefficient ($\beta_3$)")
    axes[0].legend(loc="upper right", ncol=2)
    figure.tight_layout()
    save(figure, output / "figure-4a")
    plt.close(figure)


def _safe_kde2d(df, rank_type, dist_type, positions):
    """Robust 2-D KDE evaluator; returns zeros on failure."""
    if df is None or df.shape[0] < 2:
        return np.zeros(positions.shape[1], dtype=float)
    xy = df[[rank_type, dist_type]].dropna()
    if xy.shape[0] < 2:
        return np.zeros(positions.shape[1], dtype=float)
    try:
        return gaussian_kde(xy.T)(positions)
    except Exception:
        return np.zeros(positions.shape[1], dtype=float)

def compute_kde_fixed_grid(detectable, undetectable, rank_type, dist_type, grid_n=100):
    """
    Compute KDEs on a fixed [0,1]x[0,1] grid.
    Returns X, Y, detectable_density, undetectable_density.
    """
    x_grid = np.linspace(0.0, 1.0, grid_n)
    y_grid = np.linspace(0.0, 1.0, grid_n)
    X, Y = np.meshgrid(x_grid, y_grid)
    positions = np.vstack([X.ravel(), Y.ravel()])
    det = _safe_kde2d(detectable, rank_type, dist_type, positions).reshape(X.shape)
    und = _safe_kde2d(undetectable, rank_type, dist_type, positions).reshape(X.shape)
    return X, Y, det, und

def _bh_fdr_pvalues(p_flat):
    """Benjamini-Hochberg FDR correction on 1-D finite p-values."""
    p = np.asarray(p_flat, dtype=float)
    n = p.size
    if n == 0:
        return p
    order = np.argsort(p)
    sorted_p = p[order]
    q = np.empty(n, dtype=float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        q[i] = min(prev, sorted_p[i] * n / (i + 1))
        prev = q[i]
    out = np.empty(n, dtype=float)
    out[order] = q
    return np.clip(out, 0.0, 1.0)

def _fisher_bin_edges(grid_n):
    """Bin edges for a [0,1] histogram with `grid_n` equal bins."""
    return np.linspace(0.0, 1.0, grid_n + 1)

def _annotate_fisher_p_stars(ax, xe, ye, p_grid):
    """Draw significance stars (*** ** *) at each Fisher-grid cell center."""
    ny, nx = p_grid.shape
    for iy in range(ny):
        for ix in range(nx):
            p = p_grid[iy, ix]
            if not np.isfinite(p):
                continue
            if p < 0.001:
                label = "***"
            elif p < 0.01:
                label = "**"
            elif p < 0.05:
                label = "*"
            else:
                continue
            xc = 0.5 * (float(xe[ix]) + float(xe[ix + 1]))
            yc = 0.5 * (float(ye[iy]) + float(ye[iy + 1]))
            ax.text(xc, yc, label, ha="center", va="center",
                    fontsize=8, fontweight="bold", color="white", zorder=12)

def compute_gridcell_fisher_p_and_or(
    df_A, df_B,
    rank_type, dist_type,
    grid_n=5,
    dataset_name="",
    min_A=2, min_B=2,
    grid_n_min=2,
    apply_fdr=False,
    odds_pseudocount=0.5,
):
    """
    2-D Fisher test on equal [0,1]^2 bins comparing group A vs group B.

    At each cell: two-sided Fisher on A vs B × inside cell vs outside.
    OR = ((a+pc)*(d+pc)) / ((b+pc)*(c+pc)) with pseudocount `odds_pseudocount`.

    Returns X, Y, p_grid, or_grid  (all shape [grid_n, grid_n]).
    """
    if grid_n < grid_n_min:
        raise ValueError(f"{dataset_name}: grid_n={grid_n} < grid_n_min={grid_n_min}")

    xy_a = df_A[[rank_type, dist_type]].dropna().to_numpy(dtype=float)
    xy_b = df_B[[rank_type, dist_type]].dropna().to_numpy(dtype=float)
    N_A, N_B = int(xy_a.shape[0]), int(xy_b.shape[0])

    if N_A < min_A:
        raise ValueError(f"{dataset_name}: N_A={N_A} < min_A={min_A}")
    if N_B < min_B:
        raise ValueError(f"{dataset_name}: N_B={N_B} < min_B={min_B}")

    N = N_A + N_B
    H_A, _, _ = np.histogram2d(xy_a[:, 0], xy_a[:, 1], bins=grid_n, range=[[0, 1], [0, 1]])
    H_B, _, _ = np.histogram2d(xy_b[:, 0], xy_b[:, 1], bins=grid_n, range=[[0, 1], [0, 1]])

    p_grid  = np.empty((grid_n, grid_n), dtype=float)
    or_grid = np.empty((grid_n, grid_n), dtype=float)
    pc = float(odds_pseudocount)

    for iy in range(grid_n):
        for ix in range(grid_n):
            # histogram2d indexes [x_bin, y_bin]; plot grid is [row=y, col=x]
            a = int(H_A[ix, iy])
            c = int(H_B[ix, iy])
            n_in = a + c
            if n_in == 0 or n_in == N:
                p_grid[iy, ix] = or_grid[iy, ix] = np.nan
                continue
            b = N_A - a
            d = N_B - c
            _, p = fisher_exact([[a, b], [c, d]], alternative="two-sided")
            p_grid[iy, ix]  = p
            or_grid[iy, ix] = ((a + pc) * (d + pc)) / ((b + pc) * (c + pc))

    if apply_fdr:
        flat = p_grid.ravel()
        fin  = np.isfinite(flat)
        if np.any(fin):
            flat2 = flat.copy()
            flat2[fin] = _bh_fdr_pvalues(flat[fin])
            p_grid = flat2.reshape(p_grid.shape)

    x_edges = np.linspace(0.0, 1.0, grid_n + 1)
    y_edges = np.linspace(0.0, 1.0, grid_n + 1)
    xc = (x_edges[:-1] + x_edges[1:]) / 2.0
    yc = (y_edges[:-1] + y_edges[1:]) / 2.0
    X, Y = np.meshgrid(xc, yc)
    return X, Y, p_grid, or_grid

def plot_contour_ax(fig, ax, X, Y, Z, xlab, ylab, title,
                    vmin, vmax, dataset_name="", n=0, cmap="crest", n_levels=30):
    contour = ax.contourf(X, Y, Z, levels=n_levels, cmap=cmap, vmin=vmin, vmax=vmax)
    lines = ax.contour(X, Y, Z, levels=n_levels, colors="black", linewidths=0.5)
    ax.clabel(lines, inline=True, fontsize=6, fmt="%.2f")
    ax.set_xlabel(xlab, labelpad=2, fontsize=6)
    ax.set_ylabel(ylab, labelpad=1, fontsize=6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    suffix = {"Non-immunogenic": f"NI, n={n}", "Immunogenic": f"I, n={n}"}.get(title, f"n={n}")
    ax.set_title(f"{dataset_name}: {title} ({suffix})", fontsize=7, pad=3)
    cbar = fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(f"Density ({title})", fontsize=6, labelpad=2)
    cbar.ax.tick_params(labelsize=6)

def plot_density_ratio_ax(fig, ax, X, Y, df1_density, df2_density,
                           xlab, ylab, df1_name, df2_name, dataset_name="",
                           n_levels=20, eps=1e-6):
    """log2(df2/df1) contour with symmetric color scale."""
    ratio = np.log2((df2_density + eps) / (df1_density + eps))
    max_abs = float(max(abs(ratio.min()), abs(ratio.max()))) or 1.0
    norm = TwoSlopeNorm(vmin=-max_abs, vcenter=0.0, vmax=max_abs)
    contour = ax.contourf(X, Y, ratio, levels=n_levels, cmap="coolwarm", norm=norm)
    lines = ax.contour(X, Y, ratio, levels=n_levels, colors="black", linewidths=0.5)
    ax.clabel(lines, inline=True, fontsize=6, fmt="%.2f")
    ax.set_xlabel(xlab, labelpad=2, fontsize=6)
    ax.set_ylabel(ylab, labelpad=1, fontsize=6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    title_str = (f"{dataset_name}: I / NI" if df2_name == "Immunogenic" and df1_name == "Non-immunogenic"
                 else f"{dataset_name}: {df2_name} / {df1_name}")
    ax.set_title(title_str, fontsize=7, pad=3)
    cbar = fig.colorbar(contour, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label("Log2 Density Ratio", fontsize=6, labelpad=1)
    cbar.ax.tick_params(labelsize=6)

def plot_logodds_p_significance_ax(
    fig, ax, or_grid, p_grid,
    xlab, ylab,
    dataset_name="",
    panel_title=None,
    cbar_label="Log2 odds ratio",
    vmax_log2_or=None,
):
    """
    log2(OR) block heatmap with Fisher significance stars.

    vmax_log2_or: symmetric color limit. If None, derived from the data
                  as max(abs(log2(or_grid))), rounded up to the nearest 0.5.
    """
    if or_grid.shape != p_grid.shape:
        raise ValueError(f"or_grid {or_grid.shape} vs p_grid {p_grid.shape}")

    grid_n = int(or_grid.shape[0])
    xe = _fisher_bin_edges(grid_n)
    ye = _fisher_bin_edges(grid_n)

    with np.errstate(divide="ignore", invalid="ignore"):
        Z = np.log2(or_grid)
    Z = np.ma.masked_invalid(Z)

    if vmax_log2_or is None:
        finite_vals = Z.compressed()
        if finite_vals.size > 0:
            raw = float(np.max(np.abs(finite_vals)))
            vmax_log2_or = np.ceil(raw * 2) / 2  # round up to nearest 0.5
        else:
            vmax_log2_or = 1.0
    vmax = float(vmax_log2_or)

    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    cmap = plt.cm.coolwarm.copy()
    cmap.set_bad("#c8c8c8")
    pcm = ax.pcolormesh(xe, ye, Z, shading="flat", cmap=cmap, norm=norm, zorder=1)
    _annotate_fisher_p_stars(ax, xe, ye, p_grid)

    ax.set_xlabel(xlab, labelpad=2, fontsize=6)
    ax.set_ylabel(ylab, labelpad=1, fontsize=6)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_title(dataset_name if panel_title is None else panel_title, fontsize=7, pad=3)

    cbar = fig.colorbar(pcm, ax=ax, fraction=0.046, pad=0.02)
    cbar.set_label(cbar_label, fontsize=6, labelpad=1)
    cbar.ax.tick_params(labelsize=6)


def plot_panel(ax, df, ycol, title, show_ylabel,
               alternative="less", rotation=0, ylabel="Predicted abundance", ylim=1.08,
               hide_xticks=False, pval_y=0.92):
    # order & palette
    counts = df["RespBin"].value_counts()
    n_neg = counts.get("Negative", 0)
    n_pos = counts.get("Positive", 0)

    lbl = response_labels_with_counts(df)
    order = ["Negative", "Positive"]
    xvals = [lbl[o] for o in order]
    pal = {xvals[0]: "#629A9D", xvals[1]: "#D3AD8A"}

    d = df.copy()
    d["xcat"] = d["RespBin"].map(lbl)

    sns.violinplot(
        data=d, x="xcat", y=ycol,
        order=xvals, inner="box", cut=0, linewidth=0.6,
        hue="xcat", hue_order=xvals, palette=pal, legend=False, ax=ax,
    )
    sns.despine(ax=ax, top=True, right=True)

    # concise titles & ticks
    ax.set_title(title, fontsize=6)
    ax.set_xlabel("", fontsize=6)
    ax.set_ylabel(ylabel if show_ylabel else "", fontsize=6)

    if hide_xticks:
        ax.set_xticklabels([])
        ax.tick_params(axis="x", length=0)
        # Annotate n= just below each violin
        trans = ax.get_xaxis_transform()
        ax.text(0, -0.06, f"n={n_neg}", ha="center", va="top", fontsize=5,
                transform=trans, clip_on=False)
        ax.text(1, -0.06, f"n={n_pos}", ha="center", va="top", fontsize=5,
                transform=trans, clip_on=False)
    else:
        if rotation != 0:
            ax.tick_params(axis="x", pad=0)
        plt.setp(ax.get_xticklabels(), rotation=rotation, ha='right')

    ax.set_ylim(0, ylim)

    p = ttest_welch(df, ycol, alternative=alternative)
    ptxt = format_p_for_plot(p) if np.isfinite(p) else r"$\mathrm{p} = \mathrm{n/a}$"
    ax.text(0.5, pval_y, ptxt, ha="center", va="bottom", fontsize=6, transform=ax.transAxes)

def format_p_for_plot(p, small_thresh=1e-2, sigfigs=2, use_mathrm=True):
    if p < small_thresh and p > 0:
        base, exp = f"{p:.{sigfigs}e}".split("e")
        mant = float(base); exp = int(exp)
        p_sym = r"\mathrm{p}" if use_mathrm else "p"
        return rf"${p_sym} = {mant:.{sigfigs}f} \times 10^{{{exp}}}$"
    else:
        p_sym = r"\mathrm{p}" if use_mathrm else "p"
        return rf"${p_sym} = {p:.2f}$"

def response_labels_with_counts(df):
    counts = df["RespBin"].value_counts()
    return {
        "Negative": f"Non-immunogenic\n(n = {counts.get('Negative',0)})",
        "Positive": f"Immunogenic\n(n = {counts.get('Positive',0)})",
    }

def ttest_welch(df, ycol, alternative="less"):
    g0 = df.loc[df["RespBin"]=="Negative", ycol].dropna()
    g1 = df.loc[df["RespBin"]=="Positive", ycol].dropna()
    if len(g0)==0 or len(g1)==0:
        return np.nan
    _, p = ttest_ind(g0, g1, equal_var=False, alternative=alternative)
    return p


def _split_I_NI(df, resp_col="RespBin"):
    df_I  = df[df[resp_col].eq("Positive")].copy()
    df_NI = df[df[resp_col].eq("Negative")].copy()
    return df_I, df_NI

def make_main_and_supp_immunogenicity_panels_v3(
    nci,
    tesla,
    braun_m,
    alban_m,
    rank_type="Visibility_rank",
    dist_type="Dist_epidist",
    resp_col="RespBin",
    xlab="Abundance",
    ylab="Self-discrimination",
    grid_n_kde=100,
    grid_n_fisher=5,
    apply_fdr=False,
    dpi=300,
    main_figsize=(7.2, 4.0),
    supp1_figsize=(7.2, 4.4),
    supp2_figsize=(7.2, 4.0),
    save_dir=None,
    main_save_name="main_immunogenicity_nci_tesla_alban_ratio_with_p.svg",
    supp1_save_name="supp_immunogenicity_nci_tesla_alban_I_NI.svg",
    supp2_save_name="supp_immunogenicity_braun_I_NI_ratio_with_p.svg",
):
    """
    Main 1x3: log2 KDE I/NI for NCI, TESLA, and Alban.
    Supp1 unchanged. Supp2 Braun 1x3 with I, NI, and I/NI.
    """
    fig_main, axes_main = plt.subplots(1, 3, figsize=main_figsize, dpi=dpi, constrained_layout=True)
    for j, (ds_df, ds_name) in enumerate([(nci, "NCI"), (tesla, "TESLA"), (alban_m, "Alban")]):
        df_I, df_NI = _split_I_NI(ds_df, resp_col=resp_col)
        X, Y, I_den, NI_den = compute_kde_fixed_grid(
            df_I, df_NI, rank_type, dist_type, grid_n=grid_n_kde
        )
        plot_density_ratio_ax(
            fig_main,
            axes_main[j],
            X,
            Y,
            df1_density=NI_den,
            df2_density=I_den,
            xlab=xlab,
            ylab=ylab,
            df1_name="Non-immunogenic",
            df2_name="Immunogenic",
            dataset_name=ds_name,
        )
        if j != 0:
            axes_main[j].set_ylabel("")

    if save_dir is not None:
        fig_main.savefig(f"{save_dir}/{main_save_name}", bbox_inches="tight", transparent=True)

    fig_supp1, axes_supp1 = plt.subplots(2, 3, figsize=supp1_figsize, dpi=dpi, constrained_layout=True)
    for j, (ds_df, ds_name) in enumerate([(nci, "NCI"), (tesla, "TESLA"), (alban_m, "Alban")]):
        df_I, df_NI = _split_I_NI(ds_df, resp_col=resp_col)
        X, Y, I_den, NI_den = compute_kde_fixed_grid(
            df_I, df_NI, rank_type, dist_type, grid_n=grid_n_kde
        )

        vmin = float(min(I_den.min(), NI_den.min()))
        vmax = float(max(I_den.max(), NI_den.max()))
        if vmax == vmin:
            vmax = vmin + 1e-12

        plot_contour_ax(
            fig_supp1,
            axes_supp1[0, j],
            X,
            Y,
            NI_den,
            xlab,
            ylab,
            title="Non-immunogenic",
            vmin=vmin,
            vmax=vmax,
            dataset_name=ds_name,
            n=int(df_NI.shape[0]),
        )
        plot_contour_ax(
            fig_supp1,
            axes_supp1[1, j],
            X,
            Y,
            I_den,
            xlab,
            ylab,
            title="Immunogenic",
            vmin=vmin,
            vmax=vmax,
            dataset_name=ds_name,
            n=int(df_I.shape[0]),
        )

    if save_dir is not None:
        fig_supp1.savefig(f"{save_dir}/{supp1_save_name}", bbox_inches="tight", transparent=True)

    fig_supp2, axes_supp2 = plt.subplots(1, 3, figsize=supp2_figsize, dpi=dpi, constrained_layout=True)
    df_I, df_NI = _split_I_NI(braun_m, resp_col=resp_col)
    X, Y, I_den, NI_den = compute_kde_fixed_grid(
        df_I, df_NI, rank_type, dist_type, grid_n=grid_n_kde
    )
    vmin = float(min(I_den.min(), NI_den.min()))
    vmax = float(max(I_den.max(), NI_den.max()))
    if vmax == vmin:
        vmax = vmin + 1e-12

    plot_contour_ax(
        fig_supp2,
        axes_supp2[0],
        X,
        Y,
        I_den,
        xlab,
        ylab,
        title="Immunogenic",
        vmin=vmin,
        vmax=vmax,
        dataset_name="Braun",
        n=int(df_I.shape[0]),
    )
    plot_contour_ax(
        fig_supp2,
        axes_supp2[1],
        X,
        Y,
        NI_den,
        xlab,
        ylab,
        title="Non-immunogenic",
        vmin=vmin,
        vmax=vmax,
        dataset_name="Braun",
        n=int(df_NI.shape[0]),
    )
    plot_density_ratio_ax(
        fig_supp2,
        axes_supp2[2],
        X,
        Y,
        df1_density=NI_den,
        df2_density=I_den,
        xlab=xlab,
        ylab=ylab,
        df1_name="Non-immunogenic",
        df2_name="Immunogenic",
        dataset_name="Braun",
    )
    for j in range(3):
        axes_supp2[j].set_xlabel("")
    axes_supp2[1].set_ylabel("")
    axes_supp2[2].set_ylabel("")

    if save_dir is not None:
        fig_supp2.savefig(f"{save_dir}/{supp2_save_name}", bbox_inches="tight", transparent=True)

def show_one_row_logodds_p_significance(
    nci,
    tesla,
    alban_m,
    rank_type="Visibility_rank",
    dist_type="Dist_epidist",
    resp_col="RespBin",
    xlab="Abundance",
    ylab="Self-discrimination",
    grid_n_fisher=5,
    apply_fdr=False,
    figsize=(7.2, 2.3),
    dpi=300,
    save_dir=None,
    save_name="main_immunogenicity_nci_tesla_alban_log2_or_significance.svg",
):
    """One row: immunogenicity enrichment log2 odds ratio with Fisher significance stars."""
    fig, axes = plt.subplots(1, 3, figsize=figsize, dpi=dpi, constrained_layout=True)
    fig.suptitle("Immunogenic neoantigen enrichment", fontsize=8, y=0.95)
    for j, (ds_df, ds_name) in enumerate([(nci, "NCI"), (tesla, "TESLA"), (alban_m, "Alban")]):
        df_I, df_NI = _split_I_NI(ds_df, resp_col=resp_col)
        _, _, p_grid, or_grid = compute_gridcell_fisher_p_and_or(
            df_I,
            df_NI,
            rank_type,
            dist_type,
            grid_n=grid_n_fisher,
            dataset_name=ds_name,
            apply_fdr=apply_fdr,
        )
        print(ds_name)
        print(or_grid)
        print(p_grid)
        plot_logodds_p_significance_ax(
            fig,
            axes[j],
            or_grid,
            p_grid,
            xlab,
            ylab,
            dataset_name=ds_name,
            panel_title=ds_name,
        )
    if save_dir is not None:
        fig.savefig(f"{save_dir}/{save_name}", bbox_inches="tight", transparent=True)


def _scatter_regpanel(
    ax,
    df,
    title,
    x="Visibility_rank",
    y="PeptideStim_Diff",
    xlab="Abundance",
    ylab="",
    scatter_kws=None,
    line_kws=None,
    fontsize=6,
):
    if scatter_kws is None:
        scatter_kws = {"s": 5, "alpha": 0.6}   # match code #1
    if line_kws is None:
        line_kws = {"color": "red"}

    d = df[[x, y]].dropna()
    if d.shape[0] == 0:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center", va="center", fontsize=6)
        ax.set_title(title, fontsize=7)
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        return None

    sns.regplot(
        data=d,
        x=x,
        y=y,
        ax=ax,
        seed=0,
        scatter_kws=scatter_kws,
        line_kws=line_kws,
    )

    rho, pval = spearmanr(d[x], d[y], nan_policy="omit")

    ax.set_title(title, fontsize=7)
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)

    return rho, pval

def distributions(data, output):
    nci, tesla, alban_m = (data[data.dataset.eq(label)] for label in ("NCI", "TESLA", "Alban"))
    nci_low, nci_high = (nci[nci.stratum.eq(label)] for label in ("LD", "HD"))
    tesla_low, tesla_high = (tesla[tesla.stratum.eq(label)] for label in ("LD", "HD"))
    alban_low, alban_high = (alban_m[alban_m.stratum.eq(label)] for label in ("LD", "HD"))
    col = "Visibility_rank"
    fig, axes = plt.subplots(2, 3, figsize=(4, 3.5))
    plt.subplots_adjust(left=0.18, bottom=0.18, top=0.88, hspace=0.35, wspace=0.55)

    row0_top = max(ax.get_position().y1 for ax in axes[0, :])
    row1_top = max(ax.get_position().y1 for ax in axes[1, :])
    fig.text(0.5, row0_top + 0.03, "Self-discrimination: Low", ha="center", va="bottom", fontsize=6, fontweight="bold")
    fig.text(0.5, row1_top + 0.03, "Self-discrimination: High", ha="center", va="bottom", fontsize=6, fontweight="bold")

    grid = [
        ("NCI", nci_low), ("TESLA", tesla_low), ("Alban", alban_low),
        ("NCI", nci_high), ("TESLA", tesla_high), ("Alban", alban_high),
    ]

    for i, (name, dfi) in enumerate(grid):
        r = 0 if i < 3 else 1
        c = i % 3
        plot_panel(axes[r, c], dfi, col, title=name, show_ylabel=(c == 0), hide_xticks=True, pval_y=0.92)

    # Single shared legend at the bottom
    legend_handles = [
        Patch(facecolor="#629A9D", label="Non-immunogenic (NI)"),
        Patch(facecolor="#D3AD8A", label="Immunogenic (I)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2, fontsize=6,
               frameon=False, bbox_to_anchor=(0.5, 0.07))

    save(fig, output / "figure-4b")

    # Additional 1-row violin plot: only NCI/TESLA/Alban
    fig, axes = plt.subplots(1, 3, figsize=(4, 1.6))
    plt.subplots_adjust(left=0.18, wspace=0.6, bottom=0.20)

    grid = [
        ("NCI", nci),
        ("TESLA", tesla),
        ("Alban", alban_m),
    ]

    for i, (name, dfi) in enumerate(grid):
        plot_panel(axes[i], dfi, col, title=name, show_ylabel=(i == 0), hide_xticks=True, pval_y=0.92)

    # Single shared legend at the bottom
    legend_handles = [
        Patch(facecolor="#629A9D", label="Non-immunogenic (NI)"),
        Patch(facecolor="#D3AD8A", label="Immunogenic (I)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=2, fontsize=6,
               frameon=False, bbox_to_anchor=(0.5, 0.0))

    save(fig, output / "supplementary-figure-4d")


def vaccine(topk, tumor, output):
    fig, ax = plt.subplots(figsize=(2.3, 1.9))
    methods = {"epiVIP": "#E07B54", "NetMHCpan": "#5B8DB8", "mRNA": "#6AAB6A"}
    for label, color in methods.items():
        ax.plot(topk.k, topk[label], color=color, marker="o", markersize=2.5, linewidth=1, label=label)
    ax.axhline(topk.baseline.iloc[0], color="black", linestyle="--", linewidth=.7, label="Baseline")
    ax.set(xlabel="Top-k pMHC per patient", ylabel="Immunogenic percentage", xticks=range(1, 9))
    ax.xaxis.label.set_fontsize(6)
    ax.yaxis.label.set_fontsize(6)
    values = topk[list(methods)].to_numpy()
    ax.set_ylim(max(0, values.min() - .05), min(1, values.max() + .08))
    ax.tick_params(labelsize=6)
    ax.legend(fontsize=6, frameon=False)
    sns.despine(ax=ax)
    fig.tight_layout()
    save(fig, output / "figure-4d")

    fig, axes = plt.subplots(1, 2, figsize=(3.6, 1.8))
    for ax, stratum, text in zip(axes, ("LD", "HD"), ("Low", "High")):
        result = _scatter_regpanel(ax, tumor[tumor.stratum.eq(stratum)],
                                   f"{text} self-discrimination ({stratum})",
                                   x="Visibility_rank", y="TumorStim_Diff", xlab="epiVIP", ylab="Tumor reactivity")
        if result is not None:
            rho, p = result
            ax.annotate(f"Spearman $\\rho$ = {rho:.2f}\n{format_p_for_plot(p)}", xy=(.02, .90),
                        xycoords="axes fraction", ha="left", va="top", fontsize=6)
    fig.tight_layout()
    save(fig, output / "figure-4e")

    fig, axes = plt.subplots(1, 3, figsize=(5.4, 1.8))
    tumor = tumor.assign(Log_HLA_MIN_RANK=np.log1p(tumor.HLA_MIN_RANK))
    for ax, column, label in zip(axes, ("Visibility_rank", "Log_HLA_MIN_RANK", "TPM"),
                                 ("epiVIP", "NetMHCpan (Log)", "mRNA")):
        result = _scatter_regpanel(ax, tumor, "", x=column, y="TumorStim_Diff", xlab=label, ylab="Tumor reactivity")
        if result is not None:
            rho, p = result
            ax.annotate(f"Spearman $\\rho$ = {rho:.2f}\n{format_p_for_plot(p)}", xy=(.02, .90),
                        xycoords="axes fraction", ha="left", va="top", fontsize=6)
    fig.tight_layout()
    save(fig, output / "supplementary-figure-5b")


def render(inputs, output):
    set_pub_style()
    plot_original_forest(pd.read_table(inputs / "immunogenicity_interactions.tsv"), output)
    data = pd.read_table(inputs / "immunogenicity_values.tsv.gz")
    distributions(data, output)
    nci, tesla, alban, braun = (data[data.dataset.eq(label)] for label in ("NCI", "TESLA", "Alban", "Braun"))
    show_one_row_logodds_p_significance(nci, tesla, alban, save_dir=output, save_name="figure-4c.svg")
    make_main_and_supp_immunogenicity_panels_v3(
        nci=nci, tesla=tesla, alban_m=alban, braun_m=braun, apply_fdr=False,
        save_dir=output, main_save_name="immunogenicity-kde-ratio.svg",
        supp1_save_name="supplementary-figure-5a.svg", supp2_save_name="braun-kde.svg")
    vaccine(pd.read_table(inputs / "braun_topk.tsv"), pd.read_table(inputs / "braun_tumor_reactivity.tsv"), output)
    plt.close("all")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(args.inputs, args.out)
