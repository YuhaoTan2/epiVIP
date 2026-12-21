"""Regenerate the LFQ and targeted-MS comparison from the Wu et al. source workbooks."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import seaborn as sns

from figures.common.style import set_pub_style


def workbook_points(input_dir):
    # -------------------------
    # 1. Helper to aggregate intensities from MOESM4
    # -------------------------
    def aggregate_intensity(xlsx_path, sheet_names):
        dfs = []
        for sh in sheet_names:
            df = pd.read_excel(xlsx_path, sheet_name=sh)
            sub = df[["Sequence", "Intensity (Peptide)"]].copy()
            sub["Intensity (Peptide)"] = pd.to_numeric(
                sub["Intensity (Peptide)"], errors="coerce"
            )
            sub = sub.dropna()
            sub = sub[sub["Intensity (Peptide)"] != 0]
            sub["Intensity (Peptide)"] = np.log10(sub["Intensity (Peptide)"] + 1)
            sub["Intensity (Peptide)"] = (sub["Intensity (Peptide)"] - sub["Intensity (Peptide)"].mean()) / sub["Intensity (Peptide)"].std()
            dfs.append(sub)

        all_df = pd.concat(dfs, ignore_index=True)

        agg = (
            all_df.groupby("Sequence", as_index=False)["Intensity (Peptide)"]
            .mean()
            .rename(columns={"Intensity (Peptide)": "Intensity"})
        )
        return agg

    moesm4_path = Path(input_dir, "41467_2019_10661_MOESM4_ESM.xlsx")

    kb_sheets = [
        "DC24_Kb_infected_i",
        "DC24_Kb_infected_ii",
        "DC24_Kb_infected_iii",
        "DC24_Kb_infected_iv",
    ]
    db_sheets = [
        "DC24_Db_infected_i",
        "DC24_Db_infected_ii",
        "DC24_Db_infected_iii"
    ]

    kb_intensity = aggregate_intensity(moesm4_path, kb_sheets)
    kb_intensity["Allele"] = "Kb"

    db_intensity = aggregate_intensity(moesm4_path, db_sheets)
    db_intensity["Allele"] = "Db"

    intensity_df = pd.concat([kb_intensity, db_intensity], ignore_index=True)

    # -------------------------
    # 2. Read MOESM5, rows 2–5 (Excel) and compute means ignoring "N.T."
    # -------------------------
    moesm5_path = Path(input_dir, "41467_2019_10661_MOESM5_ESM.xlsx")

    # header = first row (index=0); Excel rows 2–5 -> pandas iloc[1:5]
    raw5 = pd.read_excel(moesm5_path, header=0, skiprows=1, index_col=0)
    sub5 = raw5.iloc[1:3].copy()

    # 3. Replace "N.T." with NaN and convert to numeric
    sub5 = sub5.replace("N.T.", np.nan)
    sub5 = sub5.apply(pd.to_numeric, errors="coerce")

    # 4. log10 transform
    sub5 = np.log10(sub5 + 1)

    # 5. Row-wise Z-normalization
    row_mean = sub5.mean(axis=1)
    row_std = sub5.std(axis=1)
    sub5_z = sub5.sub(row_mean, axis=0).div(row_std, axis=0)

    # 6. Column-wise mean (final output)
    mean_series = sub5_z.mean(axis=0, skipna=True)


    # -------------------------
    # 3. Map columns -> Sequence & Allele using the provided table
    # -------------------------
    col_to_peptide = {
        "NP36-43 Kb":       {"Sequence": "IGRFYIQM",      "Allele": "Kb"},
        "NP55-63 Db":       {"Sequence": "RLIQNSLTI",     "Allele": "Db"},
        "NP366-374 Db":     {"Sequence": "ASNENMETM",     "Allele": "Db"},
        "PA224-233 Db":     {"Sequence": "SSLENFRAYV",    "Allele": "Db"},
        "PB1653-660 Kb":    {"Sequence": "KNMEYDAV",      "Allele": "Kb"},
        "PB1703-711 Kb":    {"Sequence": "SSYRRPVGI",     "Allele": "Kb"},
        "PB1F262-70 Db":    {"Sequence": "LSLRNPILV",     "Allele": "Db"},
        "PB2227-234 Kb":    {"Sequence": "VYIEVLHL",      "Allele": "Kb"},
        "NS28-16 Kb":       {"Sequence": "SFQDILLRM",     "Allele": "Kb"},
        "NS2114-121 Kb":    {"Sequence": "RTFSFQLI",      "Allele": "Kb"},
        "M1128-135 Kb":     {"Sequence": "MGLIYNRM",      "Allele": "Kb"},
        "M1207-216 Db":     {"Sequence": "SQARQMVQAM",    "Allele": "Db"},
        "M1227-237 Db":     {"Sequence": "AGLKNDLLENL",   "Allele": "Db"},
        "HA41-49 Db":       {"Sequence": "VTVTHSVNL",     "Allele": "Db"},
        "HA41-49 Kb":       {"Sequence": "VTVTHSVNL",     "Allele": "Kb"},
        "HA304-311 Kb":     {"Sequence": "SSLPYQNI",      "Allele": "Kb"},
        "HA308-316 Db":     {"Sequence": "YQNIHPVTI",     "Allele": "Db"},
        "HA389-399 Db":     {"Sequence": "NGITNKVNTVI",   "Allele": "Db"},
        "HA402-409 Kb":     {"Sequence": "MNIQFTAV",      "Allele": "Kb"},
        "NA181-190 Db":     {"Sequence": "SGPDNGAVAV",    "Allele": "Db"},
        "NA181-191 Db":     {"Sequence": "SGPDNGAVAVL",   "Allele": "Db"},
    }

    means_list = []
    for col, val in mean_series.items():
        col_stripped = str(col).strip()
        if col_stripped in col_to_peptide:
            info = col_to_peptide[col_stripped]
            means_list.append(
                {
                    "Column": col_stripped,
                    "Sequence": info["Sequence"],
                    "Allele": info["Allele"],
                    "mean": val,
                }
            )

    mean_df = pd.DataFrame(means_list)

    # -------------------------
    # 4. Merge the two mean tables on Sequence + Allele
    # -------------------------
    merged = mean_df.merge(intensity_df, on=["Sequence", "Allele"], how="inner")
    if len(merged) != 13:
        raise ValueError(f"Expected 13 matched epitopes, found {len(merged)}")

    # -------------------------
    # Manual mapping: Column -> pretty label
    # -------------------------
    label_map = {
        "NS2114-121 Kb":  r"NS2$_{114-121}$ K$^{b}$",
        "PB1F262-70 Db":  r"PB1F2$_{62-70}$ D$^{b}$",
        "PB1703-711 Kb":  r"PB1$_{703-711}$ K$^{b}$",
        "M1207-216 Db":   r"M1$_{207-216}$ D$^{b}$",
        "M1128-135 Kb":   r"M1$_{128-135}$ K$^{b}$",
        "NS28-16 Kb":     r"NS2$_{8-16}$ K$^{b}$",
        "HA389-399 Db":   r"HA$_{389-399}$ D$^{b}$",
        "HA41-49 Db":     r"HA$_{41-49}$ D$^{b}$",
        "HA41-49 Kb":     r"HA$_{41-49}$ K$^{b}$",
        "PB2227-234 Kb":  r"PB2$_{227-234}$ K$^{b}$",
        "M1227-237 Db":   r"M1$_{227-237}$ D$^{b}$",
        "HA308-316 Db":   r"HA$_{308-316}$ D$^{b}$",
        "PA224-233 Db":   r"PA$_{224-233}$ D$^{b}$",
    }

    merged["Label"] = merged["Column"].map(label_map)
    return merged


def render(input_dir, output_dir):
    set_pub_style()
    points = input_dir / "figure_2a_points.tsv"
    merged = pd.read_table(points) if points.is_file() else workbook_points(input_dir)

    # -------------------------
    # Correlations
    # -------------------------
    rho, pval_s = spearmanr(merged["Intensity"], merged["mean"], nan_policy="omit")
    print(f"Spearman r = {rho:.3f}, p-value = {pval_s:.3e}")

    r, p = pearsonr(merged["Intensity"], merged["mean"])
    print(f"Pearson r = {r:.3f}, p-value = {p:.3e}")

    # -------------------------
    # Plot style
    # -------------------------
    palette = sns.color_palette("tab20", n_colors=merged.shape[0])

    fig, ax = plt.subplots(figsize=(3, 2.2))

    # Scatter with seaborn
    sns.scatterplot(
        data=merged,
        x="Intensity",
        y="mean",
        hue="Label",
        palette=palette,
        s=12,
        ax=ax,
        edgecolor="none",
    )
    sns.regplot(data=merged, x="Intensity", y="mean", scatter=False, ax=ax, seed=0, line_kws={"linewidth":0.7, "color":"black"})

    # Axis labels & ticks (5–7 pt)
    ax.set_xlabel("DDA-LFQ", fontsize=7)
    ax.set_ylabel("Absolute quantification", fontsize=7)
    ax.set_title("Normalized abundance", fontsize=7)

    ax.tick_params(direction="out", length=2, width=0.5, labelsize=5.5)

    # -------------------------
    # Pearson r, p in top-left
    # -------------------------
    ax.text(
        0.05,
        0.95,
        f"r = {r:.2f}\n$p$ = {p:.2g}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.5,
    )

    # -------------------------
    # Legend
    # -------------------------
    leg = ax.legend(
        title="",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        borderaxespad=0.0,
        frameon=False,
        fontsize=5,
        title_fontsize=5.5,
    )

    plt.tight_layout()
    for ext in ("svg", "png", "pdf"):
        fig.savefig(output_dir / f"figure-2a.{ext}", transparent=True, bbox_inches="tight")

    plt.close(fig)

    merged.to_csv(output_dir / "figure-2a.tsv", sep="\t", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    render(args.inputs, args.out)
