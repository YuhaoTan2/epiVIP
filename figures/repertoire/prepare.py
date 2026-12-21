"""Embed the original clonotypes and compute patient-weighted KDE contrasts."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

from figures.common.tables import write_table
from .inputs import COORDS, KEY, embed, giana_command, load_condition

THRESH = .05


def kde2d_on_grid(x, y, grid_x, grid_y, bw_method="scott"):
    xy = np.vstack([x, y])
    kde = gaussian_kde(xy, bw_method=bw_method)
    xx, yy = np.meshgrid(grid_x, grid_y, indexing="xy")
    z = kde(np.vstack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    return xx, yy, z


def build_fixed_grid_and_support_mask(
    df_ref: pd.DataFrame,
    N: int = 220,
    bw_method: str = "scott",
    thresh: float = THRESH,
    quantile_lims=(0.005, 0.995),
    pad_frac=0.05,
):
    """
    df_ref: reference points that define what region is "shown"
            (typically ALL points on this embedding)
    Returns: grid_x, grid_y, extent, support_mask, (xx, yy, z_ref)
    """
    x = df_ref["tSNE1"].to_numpy()
    y = df_ref["tSNE2"].to_numpy()

    xlo, xhi = np.quantile(x, quantile_lims)
    ylo, yhi = np.quantile(y, quantile_lims)

    pad_x = pad_frac * (xhi - xlo)
    pad_y = pad_frac * (yhi - ylo)
    xlo, xhi = xlo - pad_x, xhi + pad_x
    ylo, yhi = ylo - pad_y, yhi + pad_y

    grid_x = np.linspace(xlo, xhi, N)
    grid_y = np.linspace(ylo, yhi, N)

    # reference KDE on fixed grid
    xx, yy, z_ref = kde2d_on_grid(x, y, grid_x, grid_y, bw_method=bw_method)

    # seaborn-like cutoff, but on the reference KDE
    thr_abs = float(thresh) * float(np.nanmax(z_ref))
    support_mask = z_ref >= thr_abs

    extent = [xlo, xhi, ylo, yhi]
    return grid_x, grid_y, extent, support_mask, (xx, yy, z_ref, thr_abs)


def apply_fixed_support(z, support_mask):
    z_plot = z.copy()
    z_plot[~support_mask] = np.nan
    return z_plot


def log2_ratio_on_fixed_support(zA, zB, support_mask, eps=1e-300):
    """
    Compute ratio only on fixed support.
    Optionally require finite/positive densities to avoid -inf/inf.
    """
    ratio = np.full_like(zA, np.nan, dtype=float)

    # require support + finite + positive (eps avoids divide-by-zero)
    ok = support_mask & np.isfinite(zA) & np.isfinite(zB) & (zA > 0) & (zB > 0)
    ratio[ok] = np.log2((zA[ok] + eps) / (zB[ok] + eps))
    return ratio, ok


def patient_maps(records, groups, grid, support, funcs, equal_weight):
    maps = {}
    for name, group_a, group_b in groups:
        densities = []
        for members in (group_a, group_b):
            selected = records[records.Patient.isin(members)]
            weights = None
            if equal_weight:
                counts = selected.groupby("Patient").Patient.transform("size")
                weights = 1 / counts.to_numpy() / len(members)
                assert set(selected.Patient) == set(members)
                assert np.allclose(pd.Series(weights, index=selected.index)
                                   .groupby(selected.Patient).sum(), 1 / len(members))
            density = gaussian_kde(selected[COORDS].to_numpy().T, weights=weights)(grid)
            densities.append(density.reshape(support.shape))
        ratio, valid = funcs["log2_ratio_on_fixed_support"](*densities, support)
        assert np.array_equal(valid, support)
        maps[name] = {"zA_plot": funcs["apply_fixed_support"](densities[0], support),
                      "zB_plot": funcs["apply_fixed_support"](densities[1], support),
                      "R": ratio}
    return maps


def prepare(root, output):
    folder = root / "repertoire"
    giana = giana_command()
    alleles = set(Path(__file__).with_name("kr_favoring_alleles.txt").read_text().splitlines())
    routines = {"log2_ratio_on_fixed_support": log2_ratio_on_fixed_support,
                "apply_fixed_support": apply_fixed_support}
    for condition in ("pre", "on"):
        cohort, clones = load_condition(folder, condition, root / "icb/Riaz")
        cohort["carrier"] = cohort.HLA.str.split(";").map(lambda values: bool(alleles.intersection(values)))
        embedded = embed(clones, giana, output)
        records = clones.merge(embedded, on=KEY, how="left", validate="many_to_one")
        if records[COORDS].isna().any().any() or set(records.Patient) != set(cohort.Patient):
            raise ValueError(f"Missing coordinate or patient match in {condition}")
        carriers, other = cohort.loc[cohort.carrier], cohort.loc[~cohort.carrier]
        median = carriers.PSME4.median()
        groups = [("hla", carriers.Patient, other.Patient),
                  ("PSME4", carriers.loc[carriers.PSME4.ge(median),"Patient"],
                   carriers.loc[carriers.PSME4.lt(median),"Patient"])]
        _, _, _, support, (xx, yy, _, _) = build_fixed_grid_and_support_mask(embedded, N=100)
        grid = np.vstack([xx.ravel(), yy.ravel()])
        densities = patient_maps(records, groups, grid, support, routines, True)
        table = pd.DataFrame(dict(zip(COORDS, grid)))
        for comparison, values in densities.items():
            for key_name, array in values.items():
                table[f"{comparison}_{key_name}"] = array.ravel()
        write_table(output, table, f"{condition}_plotted_data.tsv.gz")
