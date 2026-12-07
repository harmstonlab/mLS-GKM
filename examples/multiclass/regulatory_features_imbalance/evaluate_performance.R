#!/usr/bin/env Rscript
library(dplyr)
library(readr)
library(stringr)
library(tidyr)
library(ggplot2)
library(glue)
library(pROC)
library(tibble)
library(scales)
library(patchwork)

##### USER SETTINGS (edit these in RStudio) #####
# Compares two runs: Run A (top panels) vs Run B (bottom panels).
# Both runs must have the same layout: a *_vs_*.model.txt file and PRED_FILE.
# Relative paths are relative to this script's directory.
RUN_A_DIR   <- "../regulatory_features"   # Run A: the unweighted run to compare against
RUN_B_DIR   <- "."   # Run B: this run (the script's directory), trained with -wb
RUN_A_TITLE <- "Unweighted"   # panel title for Run A; NULL = directory name
RUN_B_TITLE <- "Class-weighted (-wb)"   # panel title for Run B; NULL = directory name
PRED_FILE   <- "predictions_P/combined_test_scores.txt"   # same relative path in both runs
OUT_DIR     <- "./predictions_P"   # NULL = <RUN_A_DIR>/predictions_P/vs_<Run B directory name>
FIG_WIDTH   <- 12     # inches, whole stacked figure (12 x 12 = two of the old 12 x 6 single-run plots, one above the other)
FIG_HEIGHT  <- 12     # inches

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

# Resolve the settings above (relative paths now resolve against the script directory)
resolve_run_dir <- function(path, which) {
  if (!dir.exists(path)) stop(glue("Run {which} directory not found: {path}"))
  normalizePath(path)
}
RUN_A_DIR <- resolve_run_dir(RUN_A_DIR, "A")
RUN_B_DIR <- resolve_run_dir(RUN_B_DIR, "B")
if (RUN_A_DIR == RUN_B_DIR) warning("RUN_A_DIR and RUN_B_DIR point to the same directory")
if (is.null(RUN_A_TITLE)) RUN_A_TITLE <- basename(RUN_A_DIR)
if (is.null(RUN_B_TITLE)) RUN_B_TITLE <- basename(RUN_B_DIR)
if (RUN_A_TITLE == RUN_B_TITLE) stop("RUN_A_TITLE and RUN_B_TITLE are identical; set different titles")
if (is.null(OUT_DIR)) OUT_DIR <- file.path(RUN_A_DIR, dirname(PRED_FILE), paste0("vs_", basename(RUN_B_DIR)))

##### Helpers #####
canon_label <- function(x) {
  y <- trimws(as.character(x))
  y[y == ""] <- NA_character_
  y
}

detect_truth_column <- function(df) {
  cand <- names(df)
  truth_names <- c("true_label", "label", "class", "target", "y")
  idx <- match(tolower(truth_names), tolower(cand))
  idx <- idx[!is.na(idx)]
  if (length(idx) > 0) return(cand[idx[1]])
  if ("seq_id" %in% names(df)) return("__derive_from_seq_id__")
  NA_character_
}

map_to_class <- function(labels, class_levels) {
  vapply(labels, function(lbl) {
    if (is.na(lbl)) return(NA_character_)
    hit <- which(str_starts(tolower(lbl), tolower(class_levels)))
    if (length(hit) == 0) NA_character_ else class_levels[hit[1]]
  }, character(1), USE.NAMES = FALSE)
}

extract_source_from_seq <- function(seq_id) {
  src <- str_extract(seq_id, "source=[^|]+")
  src <- str_replace(src, "source=", "")
  ifelse(is.na(src), NA_character_, src)
}

detect_score_columns <- function(df, class_levels) {
  nms <- names(df)
  find_all <- function(levels) {
    idx <- match(tolower(levels), tolower(nms))
    if (any(is.na(idx))) return(NULL)
    nms[idx]
  }
  by_name <- find_all(class_levels)
  if (!is.null(by_name)) return(by_name)
  num_cols <- vapply(df, function(col) is.numeric(col) || is.integer(col), logical(1))
  exclude <- tolower(nms) %in% c("true_label", "label", "class", "target", "y", "seq_id")
  num_cols[exclude] <- FALSE
  idx <- which(num_cols)
  if (length(idx) < length(class_levels)) stop("Could not detect enough score columns in combined_test_scores.txt")
  nms[idx[1:length(class_levels)]]
}

compute_pr_df <- function(scores, labels) {
  labels <- as.integer(labels)
  pos_total <- sum(labels == 1L)
  neg_total <- sum(labels == 0L)
  if (pos_total == 0 || neg_total == 0) {
    return(tibble(recall = numeric(0), precision = numeric(0), threshold = numeric(0)))
  }
  ord <- order(scores, decreasing = TRUE)
  lab_ord <- labels[ord]
  scr_ord <- scores[ord]
  cum_tp <- cumsum(lab_ord == 1L)
  cum_fp <- cumsum(lab_ord == 0L)
  recall <- cum_tp / pos_total
  precision <- cum_tp / (cum_tp + cum_fp)
  tibble(recall = recall, precision = precision, threshold = scr_ord)
}

mcc_per_class_from_cm <- function(cm_mat) {
  s <- sum(cm_mat)
  t <- rowSums(cm_mat); p <- colSums(cm_mat)
  d <- diag(cm_mat)
  TP <- d; FP <- p - d; FN <- t - d; TN <- s - TP - FP - FN
  denom <- sqrt((TP+FP) * (TP+FN) * (TN+FP) * (TN+FN))
  mcc <- (TP*TN - FP*FN) / denom
  mcc[denom == 0] <- NA_real_
  stats::setNames(mcc, rownames(cm_mat))
}

multiclass_mcc_from_cm <- function(cm_mat) {
  C <- matrix(as.numeric(cm_mat), nrow = nrow(cm_mat), ncol = ncol(cm_mat), dimnames = dimnames(cm_mat))
  s <- sum(C); c <- sum(diag(C))
  t_k <- rowSums(C); p_k <- colSums(C)
  numerator <- (s * c) - sum(t_k * p_k)
  denom <- sqrt((s^2 - sum(p_k^2)) * (s^2 - sum(t_k^2)))
  if (!is.finite(denom) || denom == 0) return(NA_real_)
  as.numeric(numerator / denom)
}

##### Per-run evaluation #####
# Loads one run's predictions and computes all metrics; returns them as a list.
evaluate_run <- function(run_dir, title) {
  # Derive class levels from the model file name (e.g. A_vs_B_vs_C.t3.model.txt)
  model_file <- list.files(run_dir, pattern = "_vs_.*\\.model\\.txt$", full.names = FALSE)[1]
  if (is.na(model_file)) stop(glue("No model file matching *_vs_*.model.txt found in {run_dir}"))
  run_name <- sub("\\..*", "", model_file)

  CLASS_LEVELS <- str_split(run_name, "_vs_", simplify = TRUE)
  CLASS_LEVELS <- CLASS_LEVELS[CLASS_LEVELS != ""]
  CLASS_LEVELS <- str_replace(CLASS_LEVELS, "_VARIABLE$", "")
  if (length(CLASS_LEVELS) < 2) stop(glue("Could not derive >=2 classes from model name: {run_name}"))

  comb_path <- file.path(run_dir, PRED_FILE)

  message(glue("[{title}] Run: {run_name}"))
  message(glue("[{title}] Classes: {paste(CLASS_LEVELS, collapse = ', ')}"))
  message(glue("[{title}] Predictions: {comb_path}"))

  if (!file.exists(comb_path)) stop(glue("Predictions file not found: {comb_path}"))

  df <- read_tsv(comb_path, col_names = FALSE, show_col_types = FALSE)
  if (ncol(df) < (1 + length(CLASS_LEVELS))) stop(glue("Not enough columns for {length(CLASS_LEVELS)} classes"))
  names(df)[1] <- "seq_id"

  truth_col <- detect_truth_column(df)
  if (is.na(truth_col)) stop("No true label found and cannot derive from seq_id")
  if (truth_col == "__derive_from_seq_id__") {
    df$true_label_raw <- extract_source_from_seq(df$seq_id)
  } else {
    df$true_label_raw <- df[[truth_col]]
  }
  df$true_label <- map_to_class(canon_label(df$true_label_raw), CLASS_LEVELS)
  if (any(is.na(df$true_label))) {
    n_na <- sum(is.na(df$true_label))
    warning(glue("[{title}] {n_na} rows have unknown true_label; dropping them"))
    df <- df |> filter(!is.na(true_label))
  }
  df$true_label <- factor(df$true_label, levels = CLASS_LEVELS)

  score_cols <- detect_score_columns(df, CLASS_LEVELS)
  scores_raw <- df[, score_cols]
  colnames(scores_raw) <- CLASS_LEVELS
  scores_mat <- as.matrix(scores_raw[, CLASS_LEVELS])

  pred_idx <- max.col(scores_mat, ties.method = "first")
  df$pred_label <- factor(CLASS_LEVELS[pred_idx], levels = CLASS_LEVELS)

  cm_tbl <- table(Reference = df$true_label, Prediction = df$pred_label)
  cm_tbl <- cm_tbl[CLASS_LEVELS, CLASS_LEVELS, drop = FALSE]
  overall_acc <- sum(diag(cm_tbl)) / sum(cm_tbl)
  overall_mcc <- multiclass_mcc_from_cm(cm_tbl)

  cm_df <- as.data.frame(cm_tbl) |> as_tibble() |> rename(n = Freq)

  per_class <- cm_df |>
    group_by(Reference) |>
    summarise(TP = sum(n[Prediction == Reference]), FN = sum(n[Prediction != Reference]), .groups = "drop") |>
    left_join(
      cm_df |> group_by(Prediction) |> summarise(FP = sum(n[Reference != Prediction]), .groups = "drop"),
      by = c("Reference" = "Prediction")
    ) |>
    mutate(
      TN        = sum(cm_df$n) - TP - FP - FN,
      Precision = ifelse(TP + FP > 0, TP / (TP + FP), NA_real_),
      Recall    = ifelse(TP + FN > 0, TP / (TP + FN), NA_real_),
      F1        = ifelse(!is.na(Precision) & !is.na(Recall) & (Precision + Recall) > 0,
                         2 * Precision * Recall / (Precision + Recall), NA_real_)
    ) |>
    rename(Class = Reference)

  per_class_mcc <- mcc_per_class_from_cm(cm_tbl)
  per_class$MCC <- per_class_mcc[as.character(per_class$Class)]

  # Balanced accuracy = mean of per-class recall, so each class counts equally regardless of size
  # (overall_acc above is plain accuracy: correct calls / all sequences)
  balanced_acc <- mean(per_class$Recall)

  roc_list <- lapply(CLASS_LEVELS, function(cls) {
    pROC::roc(response = as.integer(df$true_label == cls), predictor = scores_mat[, cls],
              quiet = TRUE, direction = "<")
  })
  names(roc_list) <- CLASS_LEVELS
  auc_per_class <- sapply(roc_list, function(r) as.numeric(r$auc))
  mc_auc <- tryCatch(
    as.numeric(pROC::multiclass.roc(df$true_label, scores_mat, levels = CLASS_LEVELS)$auc),
    error = function(e) NA_real_
  )

  pr_df <- bind_rows(lapply(CLASS_LEVELS, function(cls) {
    d <- compute_pr_df(scores_mat[, cls], as.integer(df$true_label == cls))
    if (nrow(d) == 0) return(NULL)
    d$class <- cls; d
  }))
  ap_per_class <- sapply(CLASS_LEVELS, function(cls) {
    pr <- compute_pr_df(scores_mat[, cls], as.integer(df$true_label == cls))
    if (nrow(pr) == 0) return(NA_real_)
    sum(diff(c(0, pr$recall)) * pr$precision)
  })

  src <- extract_source_from_seq(df$seq_id)
  src_df <- NULL
  if (any(!is.na(src))) {
    src_df <- tibble(source = src, correct = as.integer(df$true_label == df$pred_label)) |>
      filter(!is.na(source)) |>
      group_by(source) |>
      summarise(n = n(), accuracy = mean(correct), .groups = "drop") |>
      arrange(desc(accuracy))
  }

  summary_df <- tibble(run = title, run_dir = run_dir, overall_accuracy = overall_acc,
                       balanced_accuracy = balanced_acc,
                       multiclass_auc = mc_auc, multiclass_mcc = overall_mcc) |>
    bind_cols(as_tibble_row(setNames(as.list(auc_per_class),  glue("auc_{tolower(CLASS_LEVELS)}")))) |>
    bind_cols(as_tibble_row(setNames(as.list(ap_per_class),   glue("ap_{tolower(CLASS_LEVELS)}")))) |>
    bind_cols(as_tibble_row(setNames(as.list(per_class_mcc[CLASS_LEVELS]), glue("mcc_{tolower(CLASS_LEVELS)}"))))

  list(title = title, run_dir = run_dir, run_name = run_name, class_levels = CLASS_LEVELS,
       cm_tbl = cm_tbl, per_class = per_class, roc_list = roc_list, auc_per_class = auc_per_class,
       pr_df = pr_df, ap_per_class = ap_per_class, src_df = src_df, summary_df = summary_df)
}

##### MAIN SCRIPT #####
res_A <- evaluate_run(RUN_A_DIR, RUN_A_TITLE)
res_B <- evaluate_run(RUN_B_DIR, RUN_B_TITLE)
if (!identical(res_A$class_levels, res_B$class_levels)) {
  stop(glue("Runs have different classes: A = {paste(res_A$class_levels, collapse = ', ')}; ",
            "B = {paste(res_B$class_levels, collapse = ', ')}"))
}
runs         <- list(res_A, res_B)
run_name     <- res_A$run_name
CLASS_LEVELS <- res_A$class_levels

dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)
out_file <- function(suffix) file.path(OUT_DIR, glue("{run_name}_{suffix}"))

# Stacks one table from each run, adding a `run` column with the run title
stack_runs <- function(field) {
  bind_rows(lapply(runs, function(r) {
    as_tibble(as.data.frame(r[[field]])) |> mutate(run = r$title, .before = 1)
  }))
}

# --- CSV outputs ---
write_csv(stack_runs("cm_tbl"),    out_file("multiclass_confusion_matrix_comparison.csv"))
write_csv(stack_runs("per_class"), out_file("per_class_metrics_comparison.csv"))

summary_both <- bind_rows(lapply(runs, function(r) r$summary_df))
write_csv(summary_both, out_file("summary_overview_comparison.csv"))

# Metric x run table for a quick look in the console
summary_cmp <- summary_both |>
  select(-run_dir) |>
  pivot_longer(-run, names_to = "metric", values_to = "value") |>
  pivot_wider(names_from = run, values_from = value) |>
  mutate(A_minus_B = .data[[RUN_A_TITLE]] - .data[[RUN_B_TITLE]])
print(as.data.frame(summary_cmp), digits = 4, row.names = FALSE)

# --- Plots (Run A on top, Run B underneath) ---
base_colours  <- c("#00BA38", "#619CFF", "#F8766D", "#B79F00", "#00BFC4", "#F564E3")
class_colours <- setNames(rep(base_colours, length.out = length(CLASS_LEVELS)), CLASS_LEVELS)

# Stacks the Run A panel above the Run B panel under one overall title
stack_plots <- function(plot_a, plot_b, title, collect_guides = TRUE) {
  (plot_a / plot_b) +
    plot_layout(guides = if (collect_guides) "collect" else "keep") +
    plot_annotation(title = title,
                    theme = theme(plot.title = element_text(size = 20, face = "bold"),
                                  plot.background = element_rect(fill = "white", colour = NA)))
}

save_comparison <- function(plot, suffix) {
  ggsave(out_file(suffix), plot, width = FIG_WIDTH, height = FIG_HEIGHT, scale = 1.5)
}

make_cm_plot <- function(res) {
  cm_plot_df <- as.data.frame(res$cm_tbl) |> as_tibble() |> rename(n = Freq) |>
    mutate(Reference = factor(Reference, levels = CLASS_LEVELS),
           Prediction = factor(Prediction, levels = CLASS_LEVELS)) |>
    group_by(Reference) |>
    mutate(row_total = sum(n), pct = ifelse(row_total > 0, n / row_total, NA_real_)) |>
    ungroup()

  ggplot(cm_plot_df, aes(x = Reference, y = Prediction, fill = pct)) +
    geom_tile(colour = "grey85") +
    geom_text(aes(label = glue("{n}\n{scales::percent(pct, accuracy = 0.1)}")), lineheight = 0.9) +
    scale_fill_gradient(low = "white", high = "#009194", limits = c(0, 1),
                        labels = scales::percent_format(accuracy = 1)) +
    labs(title = res$title, x = "Reference class", y = "Prediction", fill = "% of Class") +
    theme_minimal(base_size = 14) +
    theme(panel.grid = element_blank(), panel.border = element_blank(),
          plot.background = element_rect(fill = "white", colour = NA))
}

make_roc_plot <- function(res) {
  pROC::ggroc(res$roc_list, linewidth = 2) +
    labs(title = res$title, x = "False Positive Rate", y = "True Positive Rate") +
    scale_colour_manual(values = class_colours) +
    theme_minimal() +
    theme(plot.background = element_rect(fill = "white", colour = NA)) +
    geom_text(
      data = data.frame(
        label = glue("{CLASS_LEVELS} (AUC={sprintf('%.3f', res$auc_per_class)})"),
        x = 0.65,
        y = seq(0.25, 0.25 + 0.05 * (length(CLASS_LEVELS) - 1), by = 0.05)
      ),
      aes(x = x, y = y, label = label), inherit.aes = FALSE, hjust = 0, size = 10
    )
}

make_pr_plot <- function(res) {
  pr_labels <- glue("{CLASS_LEVELS} (AP={sprintf('%.3f', res$ap_per_class)})")
  pr_plot_df <- res$pr_df
  pr_plot_df$class <- factor(pr_plot_df$class, levels = CLASS_LEVELS, labels = pr_labels)

  ggplot(pr_plot_df, aes(x = recall, y = precision, colour = class)) +
    geom_path(linewidth = 2, alpha = 0.9) +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) +
    labs(title = res$title, x = "Recall", y = "Precision") +
    scale_colour_manual(values = setNames(
      rep(base_colours, length.out = length(CLASS_LEVELS)),
      pr_labels
    )) +
    theme_minimal() +
    theme(plot.background = element_rect(fill = "white", colour = NA))
}

# source_levels is shared by both panels so they list sources in the same order
make_src_plot <- function(res, source_levels) {
  src_plot_df <- res$src_df |> mutate(source = factor(source, levels = source_levels))

  ggplot(src_plot_df, aes(x = source, y = accuracy)) +
    geom_col(fill = "#009194") + coord_flip() +
    scale_x_discrete(drop = FALSE) +
    scale_y_continuous(labels = scales::percent_format(accuracy = 1), limits = c(0, 1)) +
    labs(title = res$title, x = "Source", y = "Accuracy") +
    theme_minimal(base_size = 13) +
    theme(plot.background = element_rect(fill = "white", colour = NA))
}

CM_PLOT <- stack_plots(make_cm_plot(res_A), make_cm_plot(res_B),
                       glue("Confusion Matrix — Multi-class ({run_name})"))
save_comparison(CM_PLOT, "CM_multiclass_comparison.png")

ROC_PLOT <- stack_plots(make_roc_plot(res_A), make_roc_plot(res_B),
                        glue("OvR ROC — Multi-class ({run_name})"))
save_comparison(ROC_PLOT, "ROC_multiclass_comparison.png")

if (nrow(res_A$pr_df) > 0 && nrow(res_B$pr_df) > 0) {
  # Legends stay with their panel because the AP values in the labels differ per run
  PR_PLOT <- stack_plots(make_pr_plot(res_A), make_pr_plot(res_B),
                         glue("OvR Precision–Recall — Multi-class ({run_name})"),
                         collect_guides = FALSE)
  save_comparison(PR_PLOT, "PR_multiclass_comparison.png")
}

if (!is.null(res_A$src_df) && !is.null(res_B$src_df)) {
  write_csv(stack_runs("src_df"), out_file("per_source_accuracy_comparison.csv"))
  # Sources ordered by Run A accuracy (highest at the top), Run B-only sources appended
  source_levels <- union(res_A$src_df$source[order(res_A$src_df$accuracy)], res_B$src_df$source)
  SRC_PLOT <- stack_plots(make_src_plot(res_A, source_levels), make_src_plot(res_B, source_levels),
                          glue("Per-source Accuracy — {run_name}"))
  save_comparison(SRC_PLOT, "PerSource_Accuracy_comparison.png")
}

message(glue("Compared '{RUN_A_TITLE}' (A) vs '{RUN_B_TITLE}' (B) for {run_name}. Outputs written to {OUT_DIR}"))
