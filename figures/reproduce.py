"""Reproduce each computational figure using its documented starting input."""

import argparse
from importlib import import_module
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent

# Panel renderers and arguments, shared by the source workflows below.
PLOTS = {
    "figure-2a": ("resource", "render_viral", {}),
    "resource": ("resource", "render_resource", {"panel": "resource"}),
    "platform": ("resource", "render_resource", {"panel": "platform"}),
    "reference": ("resource", "render_resource", {"panel": "reference"}),
    "motifs": ("resource", "render_motifs", {}),
    "recurrent-peptides": ("resource", "render_recurrent", {}),
    "benchmark": ("benchmark", "render_comparison", {
        "metrics": "benchmark_metrics.tsv.gz", "verification": "benchmark_verification.json",
    }),
    "benchmark-cell-line": ("benchmark", "render_exemplar", {
        "epivip": "mdamb231_epivip.tsv", "linear": "mdamb231_linear.tsv",
    }),
    "benchmark-strata": ("benchmark", "render_supplement", {"panel": "strata"}),
    "benchmark-controls": ("benchmark", "render_supplement", {"panel": "controls"}),
    "immunogenicity": ("immunogenicity", "render", {}),
    "spatial-maps": ("spatial", "render_maps", {}),
    "spatial-mutations": ("spatial", "render_mutations", {}),
    "spatial-comparisons": ("spatial", "render_comparisons", {}),
    "spatial-ifn": ("spatial", "render_ifn", {}),
    "checkpoint-blockade": ("checkpoint_blockade", "render", {}),
    "checkpoint-enrichment": ("checkpoint_blockade", "render_enrichment", {}),
    "checkpoint-covariates": ("spatial", "render_covariates", {}),
    "a549": ("perturbation", "render_changes", {"panel": "a549"}),
    "hct116": ("perturbation", "render_embedding", {
        "points": "hct116_tsne.tsv.gz", "residues": "hct116_residue_changes.tsv.gz",
    }),
    "hct116-target": ("perturbation", "render_changes", {"panel": "hct116"}),
    "repertoire": ("repertoire", "render", {
        "pre": "pre_plotted_data.tsv.gz", "on": "on_plotted_data.tsv.gz",
    }),
}
STAGES = {
    "resource": ("resource", "prepare_resource", "resource"),
    "platform": ("resource", "prepare_resource", "platform"),
    "reference": ("resource", "prepare_resource", "reference_comparison"),
    "viral": ("resource", "prepare_resource", "viral"),
    "motifs": ("resource", "prepare_resource", "motifs"),
    "partial-correlation": ("resource", "prepare_recurrent", "prepare"),
    "benchmark": ("benchmark", "prepare_comparison", "prepare"),
    "benchmark-controls": ("benchmark", "prepare_controls", "prepare"),
    "benchmark-cell-line": ("benchmark", "prepare_exemplar", "benchmark_cell_line"),
    "immunogenicity": ("immunogenicity", "prepare", "prepare"),
    "spatial-maps": ("spatial", "prepare", "maps"),
    "spatial-mutations": ("spatial", "prepare", "mutation_ranges"),
    "spatial-comparisons": ("spatial", "prepare", "comparisons"),
    "spatial-ifn": ("spatial", "prepare", "ifn"),
    "a549": ("perturbation", "prepare", "a549"),
    "hct116": ("perturbation", "prepare", "hct116"),
    "repertoire": ("repertoire", "prepare", "prepare"),
}


# Several sets of panels share the same preparation.
PLOT_STAGES = {
    "figure-2a": "viral",
    "recurrent-peptides": "partial-correlation",
    "benchmark-strata": "benchmark",
    "hct116-target": "hct116",
}
ICB_GROUPS = {"checkpoint-blockade", "checkpoint-enrichment", "checkpoint-covariates"}

FILE_OPTIONS = {"metrics", "verification", "epivip", "linear", "points", "residues", "pre", "on"}
PLOT_TABLES = {
    "figure-2a": ("figure_2a_points.tsv",),
    "resource": ("resource_counts_for_plot.tsv", "resource_abundance_correlations.tsv"),
    "platform": ("platform_lfq_plex.tsv", "platform_dda_dia.tsv", "ovarian_pipeline_counts.tsv",
                 "ovarian_pipeline_correlations.tsv"),
    "reference": ("test3_reference_normalization.tsv",),
    "motifs": ("c1r_nine_mer_motif_inputs.tsv",),
    "recurrent-peptides": ("lung_partial_correlations.tsv.gz", "regulatory_gene_annotations.tsv"),
    "benchmark-strata": ("benchmark_strata.tsv",),
    "benchmark-controls": ("loco_summary.tsv", "loco_values.tsv", "motif_overlap_values.tsv",
                           "ablation_values.tsv", "ablation_order.tsv", "ablation_pvalues.tsv"),
    "immunogenicity": ("immunogenicity_interactions.tsv", "immunogenicity_values.tsv.gz",
                       "braun_topk.tsv", "braun_tumor_reactivity.tsv"),
    "spatial-maps": ("rcc_display_nuclei.tsv.gz", "rcc_abundance_anchors.tsv", "rcc_binding_anchors.tsv"),
    "spatial-mutations": ("spatial_mutation_ranges.tsv", "spatial_mutation_points.tsv.gz",
                          "spatial_mutation_config.json"),
    "spatial-comparisons": ("spatial_cd8_fractions.tsv", "spatial_abundance_scores.tsv.gz",
                            "spatial_abundance_tests.tsv", "spatial_binding_scores.tsv.gz",
                            "spatial_binding_tests.tsv"),
    "spatial-ifn": ("spatial_ifn_abundance_effects.tsv", "spatial_ifn_binding_effects.tsv"),
    "checkpoint-blockade": ("icb_response_curves.tsv.gz", "icb_logrank.tsv", "icb_kaplan_meier.tsv"),
    "checkpoint-enrichment": ("icb_gsea_results.tsv", "icb_gsea_ranks.tsv.gz", "icb_gsea_modules.tsv"),
    "checkpoint-covariates": ("icb_covariate_forest.tsv",),
    "a549": ("a549_abundance_changes.tsv",),
    "hct116-target": ("hct116_relative_intensity.tsv",),
}


def prepared_files(group):
    topic, _, options = PLOTS[group]
    files = PLOT_TABLES.get(group, ())
    files += tuple(value for option, value in options.items() if option in FILE_OPTIONS)
    return tuple(Path(topic) / filename for filename in files)

def prepare(stage, source, tables):
    topic, module, function = STAGES[stage]
    output = tables / topic
    output.mkdir(parents=True, exist_ok=True)
    runner = getattr(import_module(f"figures.{topic}.{module}"), function)
    print(f"Preparing {stage} → {output}", flush=True)
    runner(source, output)


def render(group, inputs, output, env, *, source_topic=None):
    topic, module, options = PLOTS[group]
    source = inputs / (source_topic or topic)
    args = []
    for option, value in options.items():
        args.extend([f"--{option}", source / value if option in FILE_OPTIONS else value])
    if not FILE_OPTIONS.intersection(options):
        args.extend(["--inputs", source])
    target = output / topic / group
    print(f"Rendering {group} → {target}", flush=True)
    subprocess.run([sys.executable, "-m", f"figures.{topic}.{module}", *args, "--out", target],
                   check=True, env=env, cwd=HERE.parent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+", choices=["all", *PLOTS], metavar="GROUP",
                        help="Use all or select figure groups: " + ", ".join(PLOTS))
    parser.add_argument("--source", type=Path, help="Original analysis inputs")
    parser.add_argument("--prepared", type=Path, help="Directory of locally generated plotting tables")
    parser.add_argument("--out", type=Path, required=True, help="Directory for tables and figures")
    parser.add_argument("--rscript", default="Rscript", help="R executable for the enrichment workflow")
    args = parser.parse_args()
    groups = list(PLOTS) if "all" in args.groups else list(dict.fromkeys(args.groups))
    use_prepared = set()
    if args.prepared is not None:
        prepared = args.prepared.resolve(strict=True)
        for group in groups:
            required = prepared_files(group)
            present = {name for name in required if (prepared / name).is_file()}
            if present == set(required):
                use_prepared.add(group)
            elif present:
                missing = ", ".join(str(name) for name in required if name not in present)
                parser.error(f"The plotting tables are incomplete for {group}. Missing {missing}")
    source_groups = set(groups) - use_prepared
    if source_groups:
        if args.source is None:
            parser.error("--source or complete locally generated plotting tables are required for " + ", ".join(sorted(source_groups)))
        source = args.source.resolve(strict=True)

    tables = args.out.resolve() / "tables"
    plots = args.out.resolve() / "plots"
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    env.setdefault("OMP_NUM_THREADS", "1")
    completed = set()
    icb_groups = ICB_GROUPS.intersection(source_groups)
    for group in groups:
        if group in use_prepared:
            render(group, prepared, plots, env)
            continue
        if group in icb_groups:
            if "icb" not in completed:
                from figures.checkpoint_blockade.prepare import prepare_workflow

                prepare_workflow(source, tables / "checkpoint_blockade", icb_groups, args.rscript, env)
                completed.add("icb")
            render(group, tables, plots, env, source_topic="checkpoint_blockade")
            continue
        stage = PLOT_STAGES.get(group, group)
        if stage not in completed:
            prepare(stage, source, tables)
            completed.add(stage)
        render(group, tables, plots, env)


if __name__ == "__main__":
    main()
