"""Prepare Figure 5 and supplementary spatial panels from SCP3667 and the published workbook."""

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from figures.common.tables import read, write_table
from .candidates import candidate_rows, read_cells
from .expression import annotate_t_cells, raw_ifn_counts
from .prepare import ANCHORS, BASE, PEPTIDES
from .regions import LABEL, assignments, intersections, measure_regions, physical_anchors


def prepare_figures(directory, cells, predictions, tumor_predictions, raw):
    candidates, anchors, binding, tumor = physical_anchors(predictions, cells, tumor_predictions)
    abundance_regions = assignments(cells, anchors, "abundance", "abundance_class", ("HA", "LA"), ("LD",))
    binding_regions = assignments(
        cells, binding, "binding", "binder_class", ("Strong", "Weak_only"), ("LD",),
    )
    tumor_regions = assignments(cells, tumor, "abundance", "abundance_class", ("HA", "LA"), ("HD", "LD"))
    original_intersections = intersections(abundance_regions, binding_regions)
    tumor_intersections = intersections(tumor_regions, binding_regions)
    measure_regions(directory, cells, tumor_regions, tumor_intersections, raw)

    write_table(directory, candidates, PEPTIDES)
    write_table(directory, anchors, ANCHORS)
    write_table(directory, binding, "binding_anchors.tsv.gz")
    write_table(directory, original_intersections[["sample", "cell_index", "group"]], "rcc_met_ld_groups.tsv.gz")
    write_table(directory, cells[["cell_index", LABEL]].dropna(), "rcc_tcell_annotations.tsv.gz")
    digest = sha256("\n".join(cells.NAME).encode()).hexdigest()
    write_table(directory, pd.DataFrame({"sha256": [digest]}), "coordinate_order_sha256.tsv.gz")


def prepare(root):
    from .predict import prepare as predict

    data = root / "data/spatial"
    study = data / "SCP3667"
    workbook = data / "41587_2026_3194_MOESM3_ESM.xlsx"
    processed_dir = study / "expression/69f9b20efa49d7e000d9343d"
    raw_dir = study / "expression/69f9b16309141bdc33205614"
    cells = read_cells(study)
    candidates = candidate_rows(workbook, cells)
    raw = raw_ifn_counts(cells, raw_dir)
    production = root / BASE
    with TemporaryDirectory(dir=root, prefix=".spatial-preparation-") as temp:
        work = Path(temp)
        model_cells = cells.rename(columns={"NAME": "barcode", "biosample_id": "sample",
                                             "Merged_Cluster_Name_scevan_broad": "cell_type",
                                             "cell_index": "anchor_cell"})
        write_table(work, model_cells[["barcode", "sample", "anchor_cell", "X", "Y", "cell_type"]], "cells.tsv")
        write_table(work, candidates, "candidates.tsv")
        totals = raw.total_UMI.set_axis(cells.NAME)
        predictions = predict(work / "cells.tsv", work / "candidates.tsv", processed_dir, raw_dir, work,
                              tumor_only=True, raw_totals=totals)
        tumor_predictions = read(work / "candidate_predictions_tumor.tsv")
        annotations = annotate_t_cells(cells, processed_dir)
        cells = cells.join(annotations).assign(sample=cells.biosample_id)
        tables = work / "tables"
        tables.mkdir()
        prepare_figures(tables, cells, predictions, tumor_predictions, raw)
        production.mkdir(exist_ok=True)
        for path in tables.iterdir():
            path.replace(production / path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    prepare(parser.parse_args().source.resolve())
