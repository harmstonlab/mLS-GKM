#### Supplemental Figures ####
# S1  - CTCF binding site motif
# S2  - DCE motif
# S3  - CCAT motif
# S4  - Synthetic test motifs: A_0, B_0, C_0
# S5  - Confusion matrices with and without class weighting (-wb)
# S6  - One-vs-rest ROC curves with and without class weighting
# S7  - One-vs-rest precision-recall curves with and without class weighting
# S8  - Synthetic benchmark: OvR AUROC and AUPRC by training-set share (-P)
# S9  - Synthetic benchmark: per-class recall by training-set share (-D)
# S10 - Synthetic benchmark: per-class recall by training-set share (-P)
# S11 - Promoter CpG observed/expected ratio vs GC content (high/low CpG split)
# S12 - One-vs-rest ROC curves with promoters split by CpG content
# S13 - Confusion matrix with promoters split by CpG content
# S14 - Motifs recovered from low-CpG promoters: CCAAT box, DCE, NRF1, CREM
# S15 - gkmpredict: Peak Memory (RSS)
#
# Every figure is saved as a PDF and a PNG in OUT_DIR (supplemental_figures/, next to this script).
#
# Requires: ggplot2, dplyr, readr, stringr, patchwork, universalmotif, plus scales, pROC and
#           Biostrings (S11). These last three are called as pkg::fun() and never attached, so
#           they cannot mask dplyr functions.

library(ggplot2)
library(dplyr)
library(readr)
library(stringr)
library(patchwork)
library(universalmotif)
for (pkg in c("scales", "pROC", "Biostrings")) {
  if (!requireNamespace(pkg, quietly = TRUE)) stop("Package '", pkg, "' is required but not installed")
}

# Set working directory to the script's directory.
# If running inside RStudio, use the rstudioapi; otherwise infer from commandArgs.
set_script_wd <- function() {
  script_dir <- NULL
  if (interactive() && requireNamespace("rstudioapi", quietly = TRUE) && rstudioapi::isAvailable()) {
    path <- rstudioapi::getActiveDocumentContext()$path
    if (nzchar(path)) {
      script_dir <- dirname(path)
    }
  } else {
    args <- commandArgs(trailingOnly = FALSE)
    file_arg <- "--file="
    matches <- grep(file_arg, args)
    if (length(matches) > 0) {
      path <- sub("^--file=", "", args[matches][1])
      script_dir <- dirname(normalizePath(path))
    } else {
      # Fallback: use current working directory
      script_dir <- getwd()
    }
  }
  if (!is.null(script_dir) && dir.exists(script_dir)) {
    setwd(script_dir)
    invisible(script_dir)
  } else {
    invisible(NULL)
  }
}
set_script_wd()

#### 1. File Paths ####
# S1-S4: motifs
PATH_MEME_CTCF     <- "./multiclass/regulatory_features/motifs_P/CTCF_binding_site_pos_1.meme"
PATH_MEME_PROM_ENH <- "./multiclass/regulatory_features/gkmexplain/BASE_PARAMS/promoter_vs_enhancer_P/promoter_vs_enhancer_P_patterns.meme"
PATH_MEME_A        <- "./multiclass/synthetic/gkmexplain/BASE_PARAMS/AvsB_P/AvsB_P_patterns.meme"
PATH_MEME_B        <- "./multiclass/synthetic/gkmexplain/BASE_PARAMS/BvsC_D/BvsC_D_patterns.meme"
PATH_MEME_C        <- "./multiclass/synthetic/gkmexplain/BASE_PARAMS/CvsB_D/CvsB_D_patterns.meme"

# S5-S7, S12-S13: model runs. Each directory holds one *_vs_*.model.txt, whose name gives the
# class order of the probability columns, and the -P test-set predictions in PRED_FILE
RUN_UNWEIGHTED <- "./multiclass/regulatory_features"               # enhancer/promoter/CTCF, no weights
RUN_WEIGHTED   <- "./multiclass/regulatory_features_imbalance"  # same classes, gkmtrain -wb
RUN_CPG_SPLIT  <- "./multiclass/regulatory_features_CpG_split"      # promoters split into HCpG/LCpG
PRED_FILE      <- "predictions_P/combined_test_scores.txt"

# S8-S10: synthetic imbalance benchmark, as summarised by its evaluate_performance.R
PATH_SYNTH_METRICS   <- "./multiclass/synthetic_imbalance/summary/per_class_metrics.csv"
PATH_SYNTH_SCENARIOS <- "./multiclass/synthetic_imbalance/FASTAs/scenarios.tsv"

# S11: every promoter, in the two CpG classes written by make_FASTAs.R
PATH_FA_HCPG <- "./multiclass/regulatory_features_CpG_split/FASTAs/HCpG_Promoter_FULL.fa"
PATH_FA_LCPG <- "./multiclass/regulatory_features_CpG_split/FASTAs/LCpG_Promoter_FULL.fa"

# S14: TF-MoDISco patterns, LCpG promoter vs enhancer (-P)
PATH_MEME_LCPG <- "./multiclass/regulatory_features_CpG_split/gkmexplain/BASE_PARAMS/LCpGProm_vs_enhancer_P/LCpGProm_vs_enhancer_P_patterns.meme"

# S15: speed benchmark
PATH_SPEED <- "./SPEEDUP/ENCODE_DATA/Speed_EVAL/plots/run_level_summary.csv"

OUT_DIR <- "./supplemental_figures"
OUT_DPI <- 600

dir.create(OUT_DIR, showWarnings = FALSE)

# Saves a figure as OUT_DIR/<stem>.pdf and OUT_DIR/<stem>.png (width and height in inches)
save_fig <- function(plot, stem, width, height) {
  path <- file.path(OUT_DIR, stem)
  ggsave(paste0(path, ".pdf"), plot, width = width, height = height, device = "pdf")
  ggsave(paste0(path, ".png"), plot, width = width, height = height, dpi = OUT_DPI, device = "png")
  message("Saved: ", path, ".pdf / .png")
}

#### 2. Shared Theme & Colour Palette ####
# Plot text is kept to plain ASCII: the pdf() device cannot draw en dashes, >= signs and the like
COL_OLD <- "#4477AA"
COL_NEW <- "#EE6677"
COL_VERSION <- c("LS-GKM" = COL_OLD, "mLS-GKM" = COL_NEW)
COL_DNA <- c(A = "#2CA02C", C = "#1F77B4", G = "#DDAA33", `T` = "#BB5566")
logo_colours <- c(A = COL_DNA[["A"]], C = COL_DNA[["C"]],
                  G = COL_DNA[["G"]], `T` = COL_DNA[["T"]])

LABEL_OLD <- "LS-GKM"
LABEL_NEW <- "mLS-GKM"

# Classes, by their names in the model files: colours as in Figure 1, the two CpG promoter
# classes in promoter red and orange, and the names shown in the figures
COL_CLASS <- c(enhancer = "#228B22", promoter = "#CC3311", CTCF = "#0077BB",
               HCpGProm = "#CC3311", LCpGProm = "#EE7733")
CLASS_LABELS <- c(enhancer = "Enhancer", promoter = "Promoter", CTCF = "CTCF",
                  HCpGProm = "HCpG promoter", LCpGProm = "LCpG promoter")
class_label <- function(x) unname(CLASS_LABELS[as.character(x)])

COL_TEAL <- "#009194"   # confusion-matrix fill and S11 points

# Class weighting of the gkmtrain runs (none = no weights, wb = -wb)
WEIGHT_LABELS  <- c(none = "Unweighted", wb = "Class-weighted (-wb)")
WEIGHT_COLOURS <- setNames(c("#7F7F7F", "#D55E00"), WEIGHT_LABELS)

THEME_SUPP <- theme_classic(base_size = 12) +
  theme(
    plot.title       = element_text(face = "bold", size = 12),
    axis.title       = element_text(size = 11),
    axis.text        = element_text(size = 10),
    legend.title     = element_text(size = 10),
    legend.text      = element_text(size = 10),
    legend.key.size  = unit(0.5, "cm"),
    strip.text       = element_text(size = 10),
    plot.tag         = element_text(face = "bold", size = 14),
    plot.background  = element_rect(fill = "white", colour = NA),
    panel.background = element_rect(fill = "white", colour = NA)
  )
# Panels of a multi-panel figure: plain panel titles under the figure's bold title
THEME_PANEL <- theme(plot.title = element_text(face = "plain", size = 11))

# Figure title and A, B, C... panel tags for a patchwork of panels
annotate_panels <- function(title) {
  plot_annotation(
    title      = title,
    tag_levels = "A",
    theme      = theme(plot.title      = element_text(face = "bold", size = 13),
                       plot.background = element_rect(fill = "white", colour = NA))
  )
}

# Legend inside the panel at `pos` (0-1 panel coordinates), anchored at its `just` corner
legend_inside <- function(pos, just) {
  box <- element_rect(fill = "white", colour = "grey80", linewidth = 0.3)
  if (utils::packageVersion("ggplot2") >= "3.5.0") {
    theme(legend.position = "inside", legend.position.inside = pos,
          legend.justification = just, legend.background = box)
  } else {
    theme(legend.position = pos, legend.justification = just, legend.background = box)
  }
}

#### 3. Helpers: multi-class predictions (S5-S7, S12-S13) ####
# Class of each test sequence from its source= tag. Matching ignores case and underscores, so
# source=HCpG_Promoter maps to the model class HCpGProm and CTCF_binding_site to CTCF
map_to_class <- function(labels, class_levels) {
  squash <- function(x) str_remove_all(tolower(x), "_")
  lookup <- unique(labels)
  hits <- vapply(lookup, function(lbl) {
    if (is.na(lbl)) return(NA_character_)
    hit <- which(str_starts(squash(lbl), squash(class_levels)))
    if (length(hit) == 0) NA_character_ else class_levels[hit[1]]
  }, character(1), USE.NAMES = FALSE)
  hits[match(labels, lookup)]
}

# One run's -P test-set predictions: true class, one probability per class (columns in the
# model's class order) and the predicted class (most probable; ties go to the first class)
load_run <- function(run_dir) {
  model_file <- list.files(run_dir, pattern = "_vs_.*\\.model\\.txt$")
  if (length(model_file) != 1) stop("Expected one *_vs_*.model.txt in ", run_dir)
  classes <- str_split(sub("\\..*$", "", model_file), "_vs_")[[1]]

  pred_path <- file.path(run_dir, PRED_FILE)
  if (!file.exists(pred_path)) stop("Predictions not found: ", pred_path)
  df <- read_tsv(pred_path, col_names = FALSE,
                 col_types = cols(X1 = col_character(), .default = col_double()))
  if (ncol(df) != length(classes) + 1) {
    stop(pred_path, " has ", ncol(df), " columns; expected the sequence ID and ",
         length(classes), " class probabilities")
  }
  names(df) <- c("seq_id", classes)

  truth <- map_to_class(str_match(df$seq_id, "source=([^|]+)")[, 2], classes)
  if (anyNA(truth)) stop(sum(is.na(truth)), " sequences in ", pred_path, " have no known source= class")
  scores <- as.matrix(df[, classes])

  list(classes = classes,
       seq_id  = df$seq_id,
       truth   = factor(truth, levels = classes),
       scores  = scores,
       pred    = factor(classes[max.col(scores, ties.method = "first")], levels = classes))
}

# Confusion matrix, one row per (true, predicted) class pair, with the share of the true class
cm_data <- function(run) {
  as.data.frame(table(true = run$truth, pred = run$pred), responseName = "n") |>
    group_by(true) |>
    mutate(pct = n / sum(n)) |>
    ungroup()
}

# One-vs-rest ROC curve and AUC per class. Points are sorted by FPR, then TPR, so each curve
# is drawn as a staircase from (0, 0) to (1, 1)
roc_curves <- function(run) {
  bind_rows(lapply(run$classes, function(cls) {
    r <- pROC::roc(response = as.integer(run$truth == cls), predictor = run$scores[, cls],
                   quiet = TRUE, direction = "<")
    tibble(class = cls, auc = as.numeric(r$auc),
           fpr = 1 - r$specificities, tpr = r$sensitivities) |>
      arrange(fpr, tpr)
  })) |>
    mutate(class = factor(class, levels = run$classes))
}

# Precision-recall points for one class, one point per distinct score: tied sequences share a
# threshold, so their order in the file cannot change the curve (-P prints many probabilities
# identically). From the synthetic benchmark's evaluate_performance.R
compute_pr_df <- function(scores, labels) {
  labels <- as.integer(labels)
  pos_total <- sum(labels == 1L)
  if (pos_total == 0 || pos_total == length(labels)) {
    return(tibble(recall = numeric(0), precision = numeric(0)))
  }
  ord <- order(scores, decreasing = TRUE)
  lab_ord <- labels[ord]
  scr_ord <- scores[ord]
  cum_tp <- cumsum(lab_ord == 1L)
  cum_fp <- cumsum(lab_ord == 0L)
  last_of_tie <- c(scr_ord[-1] != scr_ord[-length(scr_ord)], TRUE)
  cum_tp <- cum_tp[last_of_tie]
  cum_fp <- cum_fp[last_of_tie]
  tibble(recall = cum_tp / pos_total, precision = cum_tp / (cum_tp + cum_fp))
}

# One-vs-rest precision-recall curve and AUPRC per class (step-wise area under the curve,
# i.e. average precision)
pr_curves <- function(run) {
  bind_rows(lapply(run$classes, function(cls) {
    pr <- compute_pr_df(run$scores[, cls], run$truth == cls)
    if (nrow(pr) == 0) return(NULL)
    auprc <- sum(diff(c(0, pr$recall)) * pr$precision)
    # Each curve starts on the y-axis, at the first threshold's precision, as the step-wise AUPRC
    # assumes. Without this point a class whose top scores are tied starts part-way along the
    # x-axis: most CTCF sites share a -P probability of exactly 1, so their first point is at
    # recall ~0.9
    bind_rows(tibble(recall = 0, precision = pr$precision[1]), pr) |>
      mutate(class = cls, auprc = auprc, .before = 1)
  })) |>
    mutate(class = factor(class, levels = run$classes))
}

# Prints one value per class (e.g. AUC), for the figure legends
report_metric <- function(curves, metric, label) {
  vals <- distinct(curves, class, value = .data[[metric]])
  message(label, ": ", paste(sprintf("%s %.3f", class_label(vals$class), vals$value), collapse = ", "))
}

# Confusion matrix tiles labelled with the count and the % of the true class. True class on x
# (left to right) and predicted class on y (bottom to top), both in the model's class order, so
# correct calls run along the diagonal from the bottom left
plot_cm <- function(cm, title = NULL) {
  ggplot(cm, aes(x = true, y = pred, fill = pct)) +
    geom_tile(colour = "grey85") +
    geom_text(aes(label = paste0(scales::comma(n), "\n", scales::percent(pct, accuracy = 0.1))),
              size = 3.5, lineheight = 0.9) +
    scale_x_discrete(labels = class_label, expand = c(0, 0)) +
    scale_y_discrete(labels = class_label, expand = c(0, 0)) +
    scale_fill_gradient(low = "white", high = COL_TEAL, limits = c(0, 1),
                        labels = scales::percent_format(accuracy = 1), name = "% of true\nclass") +
    coord_fixed() +
    labs(title = title, x = "True class", y = "Predicted class") +
    THEME_SUPP +
    theme(axis.line = element_blank(), axis.ticks = element_blank())
}

# One-vs-rest ROC curves in the style of Figure 1E: AUC in the legend, dashed chance line
plot_roc <- function(roc, title = NULL) {
  classes <- levels(roc$class)
  aucs <- distinct(roc, class, auc)
  legend_labels <- setNames(sprintf("%s (AUC = %.3f)", class_label(aucs$class), aucs$auc),
                            as.character(aucs$class))
  ggplot(roc, aes(x = fpr, y = tpr, colour = class)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey60", linewidth = 0.5) +
    geom_path(linewidth = 0.9) +
    scale_colour_manual(values = COL_CLASS, breaks = classes,
                        labels = unname(legend_labels[classes]), name = NULL) +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE, clip = "off") +
    labs(title = title, x = "False positive rate", y = "True positive rate") +
    THEME_SUPP +
    legend_inside(c(0.98, 0.02), c(1, 0))
}

# One-vs-rest precision-recall curves, AUPRC in the legend
plot_pr <- function(pr, title = NULL) {
  classes <- levels(pr$class)
  auprcs <- distinct(pr, class, auprc)
  legend_labels <- setNames(sprintf("%s (AUPRC = %.3f)", class_label(auprcs$class), auprcs$auprc),
                            as.character(auprcs$class))
  ggplot(pr, aes(x = recall, y = precision, colour = class)) +
    geom_path(linewidth = 0.9) +
    scale_colour_manual(values = COL_CLASS, breaks = classes,
                        labels = unname(legend_labels[classes]), name = NULL) +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE, clip = "off") +
    labs(title = title, x = "Recall", y = "Precision") +
    THEME_SUPP +
    legend_inside(c(0.02, 0.02), c(0, 0))
}

#### 4. Helpers: synthetic benchmark (S8-S10) ####
# Same layout as the benchmark's evaluate_performance.R, with each section as its own panel
SYNTH_SKIP_FAMILIES <- "regulatory"          # scaled-down regulatory split: same ratio as "regulatory (exact)"
SYNTH_NAMED_FAMILY  <- "regulatory (exact)"  # synthetic A/B/C motifs at the real dataset's class sizes
SYNTH_CLASS_ROLES   <- c(A = "enhancer", B = "promoter", C = "CTCF")

# Where each scenario's class sits on the binned training-share axis. Section "ratio" has one
# bin per distinct share (2 significant figures), in order of share but evenly spaced; section
# "named" has one bin per class, in order of share. Inside a bin each scenario's class has its
# own slot, so no point hides another, and where a slot sits inside its bin means nothing.
# "Unweighted" and "-wb" for the same class share a slot. Bins are numbered across both sections
make_share_slots <- function(per_class) {
  per_class |>
    distinct(scenario, family, class, train_share) |>
    mutate(named     = family == SYNTH_NAMED_FAMILY,
           section   = factor(if_else(named, "named", "ratio"), levels = c("ratio", "named")),
           share_bin = signif(train_share, 2)) |>
    arrange(section, share_bin, class, scenario) |>
    # a bin is one share in the ratio section and one class in the named section
    mutate(bin = cumsum(!duplicated(paste(section, if_else(named, class, as.character(share_bin)))))) |>
    group_by(bin) |>
    mutate(slot = row_number(), n_slots = n()) |>
    ungroup() |>
    mutate(x = bin + (slot - (n_slots + 1) / 2) * 0.9 / max(n_slots),
           # 2 significant figures too: 0.099%, 0.90%, 9.0%, 24%, ...
           share_label = vapply(share_bin, function(s) scales::percent(s, accuracy = 10^(floor(log10(100 * s)) - 1)),
                                character(1)),
           # e.g. "B as promoter": still synthetic class B, at the size of the real promoter class
           bin_label = if_else(named, paste0(class, "\nas ", SYNTH_CLASS_ROLES[class], "\n", share_label),
                               share_label))
}

# One section of the binned plot: one value per scenario's class at its slot, hollow =
# unweighted, filled = -wb, joined by a grey line; every other bin shaded. `d` has scenario,
# class, mode ("none"/"wb") and value
plot_share_section <- function(d, slots, sec, title, y_lab, x_lab = "Training-set share of the class") {
  slots <- filter(slots, section == sec)
  bins  <- slots |> distinct(bin, bin_label) |> arrange(bin)
  bands <- bins |> filter((bin - min(bin)) %% 2 == 1)
  d <- inner_join(d, select(slots, scenario, class, x), by = c("scenario", "class"))
  links <- inner_join(d |> filter(mode == "none") |> select(scenario, class, x, value_none = value),
                      d |> filter(mode == "wb") |> select(scenario, class, value_wb = value),
                      by = c("scenario", "class"))
  d <- mutate(d, mode = factor(WEIGHT_LABELS[mode], levels = WEIGHT_LABELS))
  wb_colour <- WEIGHT_COLOURS[[WEIGHT_LABELS[["wb"]]]]

  ggplot(d, aes(x = x, y = value)) +
    geom_rect(data = bands, aes(xmin = bin - 0.5, xmax = bin + 0.5, ymin = -Inf, ymax = Inf),
              inherit.aes = FALSE, fill = "grey60", alpha = 0.12) +
    geom_segment(data = links, aes(x = x, xend = x, y = value_none, yend = value_wb),
                 inherit.aes = FALSE, colour = "grey60", linewidth = 0.4) +
    geom_point(data = filter(d, mode == WEIGHT_LABELS[["none"]]), aes(shape = class, colour = mode),
               fill = "white", size = 3, stroke = 0.8) +
    geom_point(data = filter(d, mode == WEIGHT_LABELS[["wb"]]), aes(shape = class, colour = mode),
               fill = wb_colour, size = 1.8, stroke = 0.8) +
    scale_x_continuous(breaks = bins$bin, labels = bins$bin_label,
                       limits = c(min(bins$bin) - 0.5, max(bins$bin) + 0.5), expand = c(0, 0)) +
    scale_y_continuous(limits = c(0, 1)) +
    scale_shape_manual(values = c(A = 21, B = 24, C = 22)) +
    # drop = FALSE keeps both keys, so the two-value override.aes always matches
    scale_colour_manual(values = WEIGHT_COLOURS, drop = FALSE) +
    guides(shape  = guide_legend(order = 1, override.aes = list(colour = "grey30", fill = "grey30", size = 2.5)),
           colour = guide_legend(order = 2, override.aes = list(shape = 21, fill = c("white", wb_colour),
                                                                 size = c(3, 1.8)))) +
    labs(title = title, x = x_lab, y = y_lab, colour = NULL, shape = "Class") +
    THEME_SUPP + THEME_PANEL +
    theme(panel.grid.major.y = element_line(colour = "grey90", linewidth = 0.3))
}

#### 5. Helpers: motifs (S14) ####
# Keeps `rows` (positions, 1-based as in the .meme file) of a motif and reverse-complements the
# result if `reverse`. The pseudocount, background and site count are kept, so the information
# content is computed as for the full motif.
# The matrix is passed without rownames and the reverse complement is done here, not with
# motif_rc(): a matrix with A/C/G/T rownames can give create_motif() a custom "ACGT" alphabet,
# which motif_rc() rejects ("Only DNA/RNA motifs are allowed")
trim_motif <- function(motif, rows, reverse, name) {
  mat <- unname(motif["motif"][, rows, drop = FALSE])   # rows A, C, G, T
  bkg <- unname(motif["bkg"][1:4])
  if (reverse) {
    # reverse complement: positions in reverse order, A <-> T and C <-> G (rows 4:1)
    mat <- mat[4:1, ncol(mat):1, drop = FALSE]
    bkg <- rev(bkg)
  }
  create_motif(mat, alphabet = "DNA", type = "PPM", name = name,
               pseudocount = motif["pseudocount"], nsites = motif["nsites"], bkg = bkg)
}

# Sequence logo with the same settings as S1-S3
plot_logo <- function(motif, title) {
  view_motifs(
      motif,
      use.type            = "ICM",
      show.positions.once = TRUE,
      show.names          = FALSE,
      tryRC               = FALSE,
      relative_entropy    = TRUE,
      colour.scheme       = logo_colours
    ) +
    labs(title = title, x = "Position", y = "IC (bits)") +
    THEME_SUPP + THEME_PANEL +
    theme(legend.position = "none")
}

#### S1 - CTCF Motif ####
CTCF_motif <- read_meme(PATH_MEME_CTCF)[[1]]
CTCF_motif["name"] <- "CTCF"

fig_s01 <- view_motifs(
    CTCF_motif,
    use.type            = "ICM",
    show.positions.once = TRUE,
    show.names          = TRUE,
    tryRC               = FALSE,
    relative_entropy    = TRUE,
    colour.scheme       = logo_colours
  ) +
  labs(title = "CTCF Binding Site Motif",
       x = "Position", y = "IC (bits)") +
  THEME_SUPP +
  theme(legend.position = "none")

save_fig(fig_s01, "S01_ctcf_motif", width = 7, height = 3)

#### S2 - DCE Motif (promoter_vs_enhancer pattern_2) ####
prom_enh_motifs <- read_meme(PATH_MEME_PROM_ENH)

DCE_motif <- prom_enh_motifs[[3]]   # pattern_2
DCE_motif["name"] <- "DCE"

fig_s02 <- view_motifs(
    trim_motifs(DCE_motif, min.ic = 0.15),
    use.type            = "ICM",
    show.positions.once = TRUE,
    show.names          = TRUE,
    tryRC               = FALSE,
    relative_entropy    = TRUE,
    colour.scheme       = logo_colours
  ) +
  labs(title = "DCE Motif",
       x = "Position", y = "IC (bits)") +
  THEME_SUPP +
  theme(legend.position = "none")

save_fig(fig_s02, "S02_dce_motif", width = 7, height = 3)

#### S3 - CCAAT Motif (promoter_vs_enhancer pattern_3) ####
CCAT_motif <- prom_enh_motifs[[4]]   # pattern_3
CCAT_motif["name"] <- "CCAAT"

fig_s03 <- view_motifs(
    trim_motifs(CCAT_motif, min.ic = 0.3),
    use.type            = "ICM",
    show.positions.once = TRUE,
    show.names          = TRUE,
    tryRC               = FALSE,
    relative_entropy    = TRUE,
    colour.scheme       = logo_colours
  ) +
  labs(title = "CCAAT Motif",
       x = "Position", y = "IC (bits)") +
  THEME_SUPP +
  theme(legend.position = "none")

save_fig(fig_s03, "S03_ccaat_motif", width = 7, height = 3)

#### S4 - Synthetic Test Motifs ####
motifs_A <- read_meme(PATH_MEME_A)
motifs_B <- read_meme(PATH_MEME_B)
motifs_C <- read_meme(PATH_MEME_C)

all_motifs <- c(motifs_A[[1]], motifs_B[[1]], motifs_C[[1]])
all_motifs[[1]]["name"] <- "A_0"
all_motifs[[2]]["name"] <- "B_0"
all_motifs[[3]]["name"] <- "C_0"

fig_s04 <- view_motifs(
    trim_motifs(all_motifs, min.ic = 0.1),
    use.type            = "ICM",
    show.positions.once = TRUE,
    show.names          = TRUE,
    tryRC               = FALSE,
    relative_entropy    = TRUE,
    min.overlap         = 50,
    colour.scheme       = logo_colours
  ) +
  labs(title = "Recovered Synthetic Motifs",
       x = "Position", y = "IC (bits)") +
  THEME_SUPP +
  theme(legend.position = "none")

save_fig(fig_s04, "S04_synthetic_motifs", width = 7, height = 9)

#### S5-S7 - Class weighting: unweighted vs -wb (enhancer / promoter / CTCF) ####
run_unweighted <- load_run(RUN_UNWEIGHTED)
run_weighted   <- load_run(RUN_WEIGHTED)
if (!identical(run_unweighted$classes, run_weighted$classes)) {
  stop("The unweighted and -wb runs have different classes")
}
if (!setequal(run_unweighted$seq_id, run_weighted$seq_id)) {
  stop("The unweighted and -wb runs were tested on different sequences")
}
# Panel A = unweighted, panel B = -wb; the names are the panel titles
weight_runs <- setNames(list(run_unweighted, run_weighted), WEIGHT_LABELS)

# S5: confusion matrices
fig_s05 <- wrap_plots(lapply(names(weight_runs), function(title) {
    plot_cm(cm_data(weight_runs[[title]]), title) + THEME_PANEL
  }), ncol = 2, guides = "collect") +
  annotate_panels("Confusion matrices with and without class weighting")

save_fig(fig_s05, "S05_weighting_confusion_matrix", width = 11, height = 5)

# S6: ROC curves
roc_weight <- lapply(weight_runs, roc_curves)
for (run_title in names(roc_weight)) report_metric(roc_weight[[run_title]], "auc", paste("S6 AUC,", run_title))

fig_s06 <- wrap_plots(lapply(names(roc_weight), function(title) {
    plot_roc(roc_weight[[title]], title) + THEME_PANEL
  }), ncol = 2) +
  annotate_panels("One-vs-rest ROC curves with and without class weighting")

save_fig(fig_s06, "S06_weighting_roc", width = 10, height = 5.2)

# S7: precision-recall curves
pr_weight <- lapply(weight_runs, pr_curves)
for (run_title in names(pr_weight)) report_metric(pr_weight[[run_title]], "auprc", paste("S7 AUPRC,", run_title))

fig_s07 <- wrap_plots(lapply(names(pr_weight), function(title) {
    plot_pr(pr_weight[[title]], title) + THEME_PANEL
  }), ncol = 2) +
  annotate_panels("One-vs-rest precision-recall curves with and without class weighting")

save_fig(fig_s07, "S07_weighting_pr", width = 10, height = 5.2)

#### S8-S10 - Synthetic imbalance benchmark ####
synth_scenarios <- read_tsv(PATH_SYNTH_SCENARIOS, show_col_types = FALSE)
synth_class <- read_csv(PATH_SYNTH_METRICS, show_col_types = FALSE) |>
  filter(!family %in% SYNTH_SKIP_FAMILIES)

share_slots    <- make_share_slots(synth_class)
# panel widths in bins, so every bin has the same width in both sections
section_widths <- share_slots |> distinct(section, bin) |> count(section) |> arrange(section) |> pull(n)

ratio_families <- setdiff(unique(synth_scenarios$family), c(SYNTH_NAMED_FAMILY, SYNTH_SKIP_FAMILIES))
SECTION_TITLES <- c(ratio = paste("Class ratios", paste(ratio_families, collapse = ", ")),
                    named = "Regulatory dataset class sizes")

# One metric for one prediction type ("P" or "D"): scenario, class, mode and value
synth_values <- function(pred_type, metric) {
  synth_class |>
    filter(prediction == pred_type) |>
    select(scenario, class, mode, value = all_of(metric))
}

# S8: AUROC (A, B) above AUPRC (C, D), from the -P probabilities
auroc <- synth_values("P", "auroc")
auprc <- synth_values("P", "auprc")
fig_s08 <- wrap_plots(list(
    plot_share_section(auroc, share_slots, "ratio", SECTION_TITLES[["ratio"]], "AUROC", x_lab = NULL),
    plot_share_section(auroc, share_slots, "named", SECTION_TITLES[["named"]], "AUROC", x_lab = NULL),
    plot_share_section(auprc, share_slots, "ratio", SECTION_TITLES[["ratio"]], "AUPRC"),
    plot_share_section(auprc, share_slots, "named", SECTION_TITLES[["named"]], "AUPRC")
  ), ncol = 2, widths = section_widths, guides = "collect") +
  annotate_panels("Synthetic benchmark: OvR AUROC and AUPRC by training-set share (-P)")

save_fig(fig_s08, "S08_synthetic_auroc_auprc", width = 11, height = 7.5)

# S9, S10: per-class recall, ratio scenarios (A) and regulatory class sizes (B)
recall_figure <- function(pred_type, title) {
  recall <- synth_values(pred_type, "recall")
  wrap_plots(list(
      plot_share_section(recall, share_slots, "ratio", SECTION_TITLES[["ratio"]], "Recall"),
      plot_share_section(recall, share_slots, "named", SECTION_TITLES[["named"]], "Recall")
    ), ncol = 2, widths = section_widths, guides = "collect") +
    annotate_panels(title)
}

fig_s09 <- recall_figure("D", "Synthetic benchmark: per-class recall by training-set share (-D, one-vs-one vote)")
save_fig(fig_s09, "S09_synthetic_recall_D", width = 11, height = 4.5)

fig_s10 <- recall_figure("P", "Synthetic benchmark: per-class recall by training-set share (-P, most probable class)")
save_fig(fig_s10, "S10_synthetic_recall_P", width = 11, height = 4.5)

#### S11 - Promoter %GC vs CpG O/E ####
SPLIT_OE <- 0.5         # HCpG promoter: CpG O/E >= SPLIT_OE and %GC >= SPLIT_GC (make_FASTAs.R);
SPLIT_GC <- 55          # every other promoter is LCpG
OE_YLIM  <- c(0, 1.5)   # y-axis zoom only: every promoter is still used and counted

# %GC and CpG observed/expected ratio (Gardiner-Garden & Frommer 1987), as in plot_CpG.R:
# O/E = (n_CpG * L) / (n_C * n_G), with L counting A/C/G/T only; undefined (NA) with no C or no G
cpg_stats <- function(path, cpg_class) {
  seqs  <- Biostrings::readDNAStringSet(path)
  bases <- Biostrings::letterFrequency(seqs, letters = c("A", "C", "G", "T"))
  n_C   <- as.numeric(bases[, "C"])
  n_G   <- as.numeric(bases[, "G"])
  L     <- rowSums(bases)
  n_CpG <- Biostrings::dinucleotideFrequency(seqs)[, "CG"]
  tibble(cpg_class = cpg_class,
         pct_GC    = 100 * (n_C + n_G) / L,
         obs_exp   = ifelse(n_C > 0 & n_G > 0, (n_CpG * L) / (n_C * n_G), NA_real_))
}
prom_cpg <- bind_rows(cpg_stats(PATH_FA_HCPG, "HCpG"), cpg_stats(PATH_FA_LCPG, "LCpG"))

# The FASTA classes must follow the split drawn in the figure
rule_class <- if_else(!is.na(prom_cpg$obs_exp) & prom_cpg$obs_exp >= SPLIT_OE & prom_cpg$pct_GC >= SPLIT_GC,
                      "HCpG", "LCpG")
n_mismatch <- sum(rule_class != prom_cpg$cpg_class)
if (n_mismatch > 0) {
  stop(n_mismatch, " promoters are in a CpG class that does not match O/E >= ", SPLIT_OE,
       " and %GC >= ", SPLIT_GC, "; check SPLIT_OE/SPLIT_GC against make_FASTAs.R")
}

n_hcpg      <- sum(prom_cpg$cpg_class == "HCpG")
n_lcpg      <- sum(prom_cpg$cpg_class == "LCpG")
n_undefined <- sum(is.na(prom_cpg$obs_exp))
n_above     <- sum(prom_cpg$obs_exp > OE_YLIM[2], na.rm = TRUE)
message(sprintf(paste0("S11: %s promoters (%s HCpG, %s LCpG); %s plotted; %s not plotted (O/E undefined: ",
                       "no C or no G); %s above O/E %.1f (outside the y-axis range)"),
                scales::comma(nrow(prom_cpg)), scales::comma(n_hcpg), scales::comma(n_lcpg),
                scales::comma(nrow(prom_cpg) - n_undefined), scales::comma(n_undefined),
                scales::comma(n_above), OE_YLIM[2]))

fig_s11 <- ggplot(filter(prom_cpg, !is.na(obs_exp)), aes(x = pct_GC, y = obs_exp)) +
  geom_point(shape = 16, size = 0.6, alpha = 0.15, colour = COL_TEAL) +
  geom_density_2d(colour = "grey25", linewidth = 0.3) +
  # edges of the HCpG region, O/E >= SPLIT_OE and %GC >= SPLIT_GC
  annotate("segment", x = SPLIT_GC, xend = SPLIT_GC, y = SPLIT_OE, yend = Inf,
           linetype = "dotted", linewidth = 0.8) +
  annotate("segment", x = SPLIT_GC, xend = Inf, y = SPLIT_OE, yend = SPLIT_OE,
           linetype = "dotted", linewidth = 0.8) +
  annotate("text", x = Inf, y = Inf, hjust = 1.05, vjust = 1.5, size = 3.5,
           label = paste0("HCpG promoters (n = ", scales::comma(n_hcpg), ")")) +
  annotate("text", x = -Inf, y = Inf, hjust = -0.05, vjust = 1.5, size = 3.5,
           label = paste0("LCpG promoters (n = ", scales::comma(n_lcpg), ")")) +
  coord_cartesian(ylim = OE_YLIM) +
  scale_x_continuous(breaks = seq(0, 100, by = 10)) +
  scale_y_continuous(breaks = seq(0, 3, by = 0.25)) +
  labs(title = "Promoter CpG observed/expected ratio vs GC content",
       x = "GC content (%)", y = "CpG observed/expected ratio") +
  THEME_SUPP

save_fig(fig_s11, "S11_promoter_gc_vs_cpg_oe", width = 7, height = 5.5)

#### S12-S13 - Promoters split by CpG content (enhancer / HCpG / LCpG / CTCF) ####
run_cpg <- load_run(RUN_CPG_SPLIT)

# S12: ROC curves
roc_cpg <- roc_curves(run_cpg)
report_metric(roc_cpg, "auc", "S12 AUC")

fig_s12 <- plot_roc(roc_cpg, "One-vs-rest ROC curves with promoters split by CpG content")
save_fig(fig_s12, "S12_cpg_split_roc", width = 6.5, height = 6)

# S13: confusion matrix
fig_s13 <- plot_cm(cm_data(run_cpg), "Confusion matrix with promoters split by CpG content")
save_fig(fig_s13, "S13_cpg_split_confusion_matrix", width = 7.5, height = 6.5)

#### S14 - Motifs recovered from low-CpG promoters ####
# rows: positions kept, 1-based as in the .meme file (read off the TF-MoDISco logos in
# patterns/LCpG_Promoter_N.png); reverse: shown as the reverse complement
LCPG_MOTIFS <- list(
  list(pattern = "LCpGProm_vs_enhancer_P_pattern_1", title = "CCAAT box",         rows = 7:17, reverse = FALSE),
  list(pattern = "LCpGProm_vs_enhancer_P_pattern_2", title = "DCE",               rows = 8:15, reverse = TRUE),
  list(pattern = "LCpGProm_vs_enhancer_P_pattern_4", title = "NRF1 binding site", rows = 8:17, reverse = TRUE),
  list(pattern = "LCpGProm_vs_enhancer_P_pattern_5", title = "CREM binding site", rows = 5:16, reverse = TRUE)
)

lcpg_motifs <- read_meme(PATH_MEME_LCPG)
lcpg_names  <- vapply(lcpg_motifs, function(m) m["name"], character(1))

lcpg_logos <- lapply(LCPG_MOTIFS, function(spec) {
  idx <- match(spec$pattern, lcpg_names)
  if (is.na(idx)) stop("Motif ", spec$pattern, " not found in ", PATH_MEME_LCPG)
  plot_logo(trim_motif(lcpg_motifs[[idx]], spec$rows, spec$reverse, spec$title), spec$title)
})
# 2 x 2, each row's panel widths in proportion to the motif lengths
logo_widths <- vapply(LCPG_MOTIFS, function(spec) length(spec$rows), integer(1))

fig_s14 <- ((lcpg_logos[[1]] | lcpg_logos[[2]]) + plot_layout(widths = logo_widths[1:2])) /
  ((lcpg_logos[[3]] | lcpg_logos[[4]]) + plot_layout(widths = logo_widths[3:4])) +
  annotate_panels("Motifs recovered from low-CpG promoters")

save_fig(fig_s14, "S14_lcpg_promoter_motifs", width = 10, height = 6)

#### S15 - gkmpredict: Peak Memory (RSS) ####
df_speed <- read_csv(PATH_SPEED, show_col_types = FALSE)

df_pred <- df_speed |>
  filter(mode == "Predict") |>
  mutate(
    version_label = factor(if_else(version == "LS-GKM", LABEL_OLD, LABEL_NEW),
                           levels = c(LABEL_OLD, LABEL_NEW))
  )

# bar ordering: LS-GKM (T1, T4, T16) then mLS-GKM (T1-T128)
old_configs <- df_pred |> filter(version == "LS-GKM") |>
  distinct(config_label, threads) |> arrange(threads)
new_configs <- df_pred |> filter(version == "mLS-GKM") |>
  distinct(config_label, threads) |> arrange(threads)

bar_order  <- bind_rows(old_configs, new_configs)
n_old_bars <- nrow(old_configs)
label_map  <- setNames(as.character(bar_order$threads), bar_order$config_label)

df_pred_mem <- df_pred |>
  group_by(config_label, version_label) |>
  summarise(
    mean_val = mean(mem_real_peak_mb),
    sd_val   = sd(mem_real_peak_mb),
    .groups  = "drop"
  ) |>
  mutate(config_label = factor(config_label, levels = bar_order$config_label))

fig_s15 <- ggplot(df_pred_mem,
                  aes(x = config_label, y = mean_val, fill = version_label)) +
  geom_col(width = 0.7, alpha = 0.9) +
  geom_errorbar(
    aes(ymin = pmax(mean_val - sd_val, 0), ymax = mean_val + sd_val),
    width = 0.25, linewidth = 0.5
  ) +
  geom_vline(xintercept = n_old_bars + 0.5,
             linetype = "dashed", colour = "grey50", linewidth = 0.5) +
  scale_x_discrete(labels = label_map) +
  scale_fill_manual(values = COL_VERSION, name = "Version") +
  labs(title = "gkmpredict: Peak Memory (RSS)",
       x = "Threads", y = "Peak RSS (MB)") +
  THEME_SUPP

save_fig(fig_s15, "S15_predict_memory", width = 5, height = 4)

message("All supplementary figures saved in ", normalizePath(OUT_DIR))
