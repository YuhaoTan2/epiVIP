import numpy as np
import pandas as pd


def parse_netmhcpan(netmhcpan_fn, require_binding=False):
    pep_netmhcpan = pd.read_table(netmhcpan_fn, header=[0, 1])
    pep_netmhcpan.columns = ["_".join(col).strip() for col in pep_netmhcpan.columns.values]
    nb_col = [col for col in pep_netmhcpan.columns if "NB" in col][0]
    if require_binding:
        pep_netmhcpan = pep_netmhcpan[pep_netmhcpan[nb_col] > 0]

    if pep_netmhcpan.shape[0] == 0:
        return pd.DataFrame()

    hla_to_el_rank = {}
    for idx, col in enumerate(pep_netmhcpan.columns):
        if "_core" in col:
            hla_allele = col.split("_")[0]
            el_rank_col = pep_netmhcpan.columns[idx + 3]
            hla_to_el_rank[hla_allele] = el_rank_col

    el_rank_to_hla = {v: k for k, v in hla_to_el_rank.items()}
    el_rank_to_hla["Unnamed: 1_level_0_Peptide"] = "PEP_SEQ"
    sub_df = pep_netmhcpan[["Unnamed: 1_level_0_Peptide"] + list(hla_to_el_rank.values())]
    sub_df = sub_df.rename(el_rank_to_hla, axis=1).drop_duplicates()
    return sub_df


def netmhcpan_qc(pep_ind_mean_col, netmhcpan_fn, hla_min_df=None, require_binding=True, multiple=False):
    pep_netmhcpan = pd.read_table(netmhcpan_fn, header=[0, 1])
    pep_netmhcpan.columns = ["_".join(col).strip() for col in pep_netmhcpan.columns.values]
    nb_col = [col for col in pep_netmhcpan.columns if "NB" in col][0]
    if require_binding:
        pep_netmhcpan = pep_netmhcpan[pep_netmhcpan[nb_col] > 0]

    if pep_netmhcpan.shape[0] == 0:
        return pd.DataFrame()

    hla_to_el_score = {}
    hla_to_el_rank = {}
    for idx, col in enumerate(pep_netmhcpan.columns):
        if "_core" in col:
            hla_allele = col.split("_")[0]
            el_score_col = pep_netmhcpan.columns[idx + 2]
            hla_to_el_score[hla_allele] = el_score_col
            el_rank_col = pep_netmhcpan.columns[idx + 3]
            hla_to_el_rank[hla_allele] = el_rank_col

    for hla_allele, el_score_col in hla_to_el_score.items():
        new_col_name = f"{hla_allele}_{el_score_col}"
        pep_netmhcpan.rename(columns={el_score_col: new_col_name}, inplace=True)

    sub_df = pep_netmhcpan[list(hla_to_el_rank.values())]

    if multiple:
        if require_binding:
            sub_df = sub_df[sub_df < 2.0]
        filtered_rows = sub_df.stack().reset_index()
        filtered_rows.columns = ["original_index", "HLA_MIN", "HLA_MIN_RANK"]
        filtered_rows["HLA_MIN"] = filtered_rows["HLA_MIN"].map({v: k for k, v in hla_to_el_rank.items()})
        final_df = pep_netmhcpan.loc[filtered_rows["original_index"]].reset_index(drop=True)
        final_df["HLA_MIN_RANK"] = filtered_rows["HLA_MIN_RANK"].values
        final_df["HLA_MIN"] = filtered_rows["HLA_MIN"].values
    else:
        if hla_min_df is not None:
            pep_netmhcpan = pd.merge(
                pep_netmhcpan,
                hla_min_df,
                left_on="Unnamed: 1_level_0_Peptide",
                right_on="PEP_SEQ",
                how="inner",
            )
            pep_netmhcpan["HLA_MIN_RANK"] = pep_netmhcpan.apply(
                lambda row: row[hla_to_el_rank[row["HLA_MIN"]]], axis=1
            )
        else:
            pep_netmhcpan["HLA_MIN_RANK"] = sub_df.min(axis=1)
            min_col = sub_df.idxmin(axis=1)
            pep_netmhcpan["HLA_MIN"] = min_col.map({v: k for k, v in hla_to_el_rank.items()})

        final_df = pep_netmhcpan

    def ensure_two_alleles(scores):
        if len(scores) == 0:
            return np.array([0, 0])
        if len(scores) == 1:
            return scores * 2
        return scores

    for hla_type in ["A", "B", "C"]:
        hla_columns = [
            col
            for col in final_df.columns
            if col.startswith(f"HLA-{hla_type}") and "EL-score" in col
        ]

        if len(hla_columns) == 0:
            final_df[f"HLA-{hla_type}1_EL-score"], final_df[f"HLA-{hla_type}2_EL-score"] = 0, 0
        else:
            hla_scores = final_df[hla_columns].apply(lambda x: ensure_two_alleles(x.dropna().tolist()), axis=1)
            final_df[f"HLA-{hla_type}1_EL-score"], final_df[f"HLA-{hla_type}2_EL-score"] = zip(*hla_scores)

    final_columns = (
        ["Unnamed: 1_level_0_Peptide", "HLA_MIN_RANK", "HLA_MIN"]
        + [f"HLA-{hla_type}{i}_EL-score" for hla_type in ["A", "B", "C"] for i in [1, 2]]
    )
    final_df = final_df[final_columns]
    final_df.columns = (
        ["PEP_SEQ", "HLA_MIN_RANK", "HLA_MIN"]
        + [f"{hla_type}{i}_EL" for hla_type in ["A", "B", "C"] for i in [1, 2]]
    )
    pep_ind_mean_col = pd.merge(pep_ind_mean_col, final_df.drop_duplicates(), how="inner")

    return pep_ind_mean_col
