"""Score the MDA-MB-231 pMHCs in the eight-method common-support benchmark."""

from pathlib import Path

from figures.common.tables import read, write_table
from .inference import score_profiles
from .inputs import load_benchmark


def benchmark_cell_line(root, output):
    data, metadata, reference = load_benchmark(root)
    selected = data.loc[
        data.Test_set.eq("independent_test2")
        & data.Dataset_name.eq("hipmhc")
        & data.Sample_name.eq("mdamb231")
        & ~data.PEP_SEQ.isin(reference)
        & data.PEP_SEQ.str.len().between(8, 11)
    ].copy()
    # The public cell-line membership table records the eight-method benchmark's
    # common-support pMHC keys. All abundance predictions are computed below.
    membership = read(Path(__file__).with_name("figure3e_common_support.tsv"))
    selected = selected.merge(membership, on=["PEP_SEQ", "HLA_MIN"], validate="one_to_one")
    if len(selected) != 116 or len(membership) != 116:
        raise ValueError("Expected all 116 MDA-MB-231 pMHCs from the eight-method benchmark.")

    key = ["Sample_name", "PEP_SEQ", "HLA_MIN"]
    full = selected.assign(PRED=score_profiles(root, selected, metadata))
    linear = selected.assign(PRED=score_profiles(root, selected, metadata, "linear"))
    write_table(output, full[key + ["PRED", "PEP_RAW", "HLA_MIN_RANK", "TPM_ORI"]], "mdamb231_epivip.tsv")
    write_table(output, linear[key + ["PRED"]], "mdamb231_linear.tsv")
