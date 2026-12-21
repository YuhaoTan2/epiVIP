#!/usr/bin/env Rscript
# Compute the limma statistics and preranked GSEA for Figure 6 and Supplementary Figure 8.
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 3) stop("Usage: icb_gsea.R <input-directory> <module-definition.tsv> <output-directory>")
source_dir <- normalizePath(args[[1]], mustWork = TRUE)
output <- args[[3]]
dir.create(output, recursive = TRUE, showWarnings = FALSE)
set.seed(20260809)
BiocParallel::register(BiocParallel::SerialParam())
gsea_manifest <- expand.grid(marker = c("LD-T10CA", "HD-T10CA", "T10CA"),
                             cohort = c("Liu", "SU2C", "Riaz"), stringsAsFactors = FALSE)
gsea_manifest$expression_path <- file.path(source_dir, paste0(gsea_manifest$cohort, "_log2_TPM.tsv"))
gsea_manifest$sample_metadata_path <- file.path(source_dir, paste0(gsea_manifest$cohort, "_",
                                                    gsea_manifest$marker, "_samples.tsv"))
modules <- read.delim(args[[2]], check.names = FALSE)
pathways <- setNames(strsplit(modules$genes, ";", fixed = TRUE), modules$module)
gsea_output <- file.path(output, "icb_gsea_results.tsv")
rank_stats_output <- file.path(output, "icb_gsea_ranks.tsv.gz")
file.copy(args[[2]], file.path(output, "icb_gsea_modules.tsv"), overwrite = TRUE)

gsea_rows <- list()
rank_rows <- list()
for (i in seq_len(nrow(gsea_manifest))) {
  entry <- gsea_manifest[i, ]
  cohort <- entry$cohort
  expr <- as.matrix(read.delim(entry$expression_path, row.names = 1, check.names = FALSE))
  mode(expr) <- "numeric"
  sample_meta <- read.delim(entry$sample_metadata_path, check.names = FALSE, stringsAsFactors = FALSE)
  sample_meta <- sample_meta[match(colnames(expr), sample_meta$Sample), , drop = FALSE]
  if (anyNA(sample_meta$Sample)) stop("Sample metadata mismatch for ", cohort)
  sample_meta$Group <- factor(sample_meta$Group, levels = c("Low", "High"))
  design <- model.matrix(~ Group, data = sample_meta)
  fit <- limma::eBayes(limma::lmFit(expr, design))
  stat <- fit$t[, "GroupHigh"]
  stat <- stat[is.finite(stat)]
  stat <- sort(stat, decreasing = TRUE)
  rank_rows[[length(rank_rows) + 1L]] <- data.frame(
    gene = names(stat), statistic = as.numeric(stat), cohort = cohort, marker = entry$marker,
    stringsAsFactors = FALSE
  )
  fg <- fgsea::fgseaMultilevel(pathways = pathways, stats = stat, minSize = 1, maxSize = 500)
  fg <- as.data.frame(fg)
  fg$cohort <- cohort
  fg$marker <- entry$marker
  fg$direction <- "High_minus_Low"
  fg$leadingEdge <- vapply(fg$leadingEdge, paste, collapse = ";", character(1))
  gsea_rows[[length(gsea_rows) + 1L]] <- fg
}
gsea_results <- do.call(rbind, gsea_rows)
gsea_results$FDR_BH_within_cohort <- ave(
  gsea_results$pval, interaction(gsea_results$cohort, gsea_results$marker, drop = TRUE),
  FUN = function(x) p.adjust(x, method = "BH")
)
write.table(gsea_results, gsea_output, sep = "\t", quote = FALSE, row.names = FALSE)
rank_stats <- do.call(rbind, rank_rows)
out_gz <- gzfile(rank_stats_output, open = "wt")
write.table(rank_stats, out_gz, sep = "\t", quote = FALSE, row.names = FALSE)
close(out_gz)
