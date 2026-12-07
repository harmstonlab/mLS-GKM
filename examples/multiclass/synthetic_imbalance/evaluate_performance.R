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

# Evaluates every run in runs/<scenario>__<mode>/ (see submit_runs.sh) on its
# scenario's own test set. Per-run results go to runs/<run>/eval/, the comparison
# of all runs to summary/.
scenario_path <- "./FASTAs/scenarios.tsv"
runs_dir      <- "./runs"
summary_dir   <- "./summary"
if (!file.exists(scenario_path)) stop(glue("{scenario_path} not found: run create_synth.py first"))
if (!dir.exists(runs_dir)) stop(glue("{runs_dir} not found: train and predict first (submit_runs.sh)"))

MODE_LABELS <- c(none = "no weights", wb = "-wb")
PRED_LABELS <- c(P = "-P: most probable class", D = "-D: one-vs-one vote")

base_colours <- c("#00BA38", "#619CFF", "#F8766D", "#B79F00", "#00BFC4", "#F564E3")

##### Helpers #####
canon_label <- function(x) {
  y <- trimws(as.character(x))
  y[y == ""] <- NA_character_
  y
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
  # one point per distinct score: tied sequences share a threshold, so their order in
  # the file can't change the curve (-P often prints many probabilities as exactly 1)
  last_of_tie <- c(scr_ord[-1] != scr_ord[-length(scr_ord)], TRUE)
  cum_tp <- cum_tp[last_of_tie]
  cum_fp <- cum_fp[last_of_tie]
  recall <- cum_tp / pos_total
  precision <- cum_tp / (cum_tp + cum_fp)
  tibble(recall = recall, precision = precision, threshold = scr_ord[last_of_tie])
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

# Class levels from the run's model file name (e.g. A_vs_B_vs_C.t3.model.txt)
class_levels_for_run <- function(run_dir) {
  model_file <- list.files(run_dir, pattern = "_vs_.*\\.model\\.txt$", full.names = FALSE)[1]
  if (is.na(model_file)) return(NULL)
  levels <- str_split(sub("\\..*", "", model_file), "_vs_", simplify = TRUE)
  levels <- levels[levels != ""]
  str_replace(levels, "_VARIABLE$", "")
}

read_predictions <- function(path, class_levels) {
  df <- read_tsv(path, col_names = FALSE, show_col_types = FALSE)
  names(df)[1] <- "seq_id"
  df$true_label <- factor(canon_label(extract_source_from_seq(df$seq_id)), levels = class_levels)
  if (any(is.na(df$true_label))) stop(glue("{path}: rows with an unknown true label"))
  df
}

# One-vs-one vote over the K(K-1)/2 decision values (i<j order); ties go to the
# first class, as in svm_predict_values
vote_predictions <- function(dec, class_levels) {
  K <- length(class_levels)
  votes <- matrix(0L, nrow = nrow(dec), ncol = K)
  p <- 1
  for (i in 1:(K - 1)) {
    for (j in (i + 1):K) {
      win_i <- dec[, p] > 0
      votes[win_i, i] <- votes[win_i, i] + 1L
      votes[!win_i, j] <- votes[!win_i, j] + 1L
      p <- p + 1
    }
  }
  class_levels[max.col(votes, ties.method = "first")]
}

decision_metrics <- function(truth, pred, class_levels) {
  cm_tbl <- table(Reference = factor(truth, levels = class_levels),
                  Prediction = factor(pred, levels = class_levels))
  cm <- unclass(cm_tbl)
  tp <- diag(cm); n_true <- rowSums(cm); n_pred <- colSums(cm)
  precision <- ifelse(n_pred > 0, tp / n_pred, NA_real_)
  recall <- ifelse(n_true > 0, tp / n_true, NA_real_)
  f1 <- ifelse(tp > 0, 2 * precision * recall / (precision + recall), 0)
  per_class <- tibble(class = class_levels, n_test = as.integer(n_true), n_predicted = as.integer(n_pred),
                      precision = precision, recall = recall, f1 = f1,
                      mcc = unname(mcc_per_class_from_cm(cm)[class_levels]))
  overall <- tibble(accuracy = sum(tp) / sum(cm), balanced_accuracy = mean(recall),
                    macro_f1 = mean(f1), multiclass_mcc = multiclass_mcc_from_cm(cm))
  list(cm_tbl = cm_tbl, per_class = per_class, overall = overall)
}

# Ranking metrics from the -P probabilities: OvR AUROC, AUPRC (area under the
# precision-recall curve, with its random baseline, the class prevalence), pairwise
# AUCs and the multi-class AUC
ranking_metrics <- function(truth, scores, class_levels) {
  roc_list <- lapply(class_levels, function(cls) {
    pROC::roc(response = as.integer(truth == cls), predictor = scores[, cls], quiet = TRUE, direction = "<")
  })
  names(roc_list) <- class_levels
  pr_list <- lapply(class_levels, function(cls) compute_pr_df(scores[, cls], truth == cls))
  names(pr_list) <- class_levels
  # step-wise area under the PR curve ("average precision", as scikit-learn's average_precision_score)
  auprc <- sapply(pr_list, function(pr) if (nrow(pr) == 0) NA_real_ else sum(diff(c(0, pr$recall)) * pr$precision))
  per_class <- tibble(class = class_levels,
                      auroc = sapply(roc_list, function(r) as.numeric(r$auc)),
                      auprc = unname(auprc),
                      auprc_baseline = sapply(class_levels, function(cls) mean(truth == cls)))
  per_class$auprc_lift <- per_class$auprc / per_class$auprc_baseline
  pairwise <- bind_rows(lapply(class_levels, function(cls) {
    bind_rows(lapply(setdiff(class_levels, cls), function(other) {
      keep <- truth %in% c(cls, other)
      r <- pROC::roc(response = as.integer(truth[keep] == cls), predictor = scores[keep, cls],
                     quiet = TRUE, direction = "<")
      tibble(class = cls, vs_class = other, auc = as.numeric(r$auc))
    }))
  }))
  mc_auc <- tryCatch(
    as.numeric(pROC::multiclass.roc(truth, scores, levels = class_levels)$auc),
    error = function(e) NA_real_
  )
  list(per_class = per_class, pairwise = pairwise, multiclass_auc = mc_auc, roc_list = roc_list, pr_list = pr_list)
}

plot_cm <- function(cm_tbl, class_levels, title) {
  cm_df <- as.data.frame(cm_tbl) |> as_tibble() |> rename(n = Freq) |>
    mutate(Reference = factor(Reference, levels = class_levels),
           Prediction = factor(Prediction, levels = class_levels)) |>
    group_by(Reference) |>
    mutate(row_total = sum(n), pct = ifelse(row_total > 0, n / row_total, NA_real_)) |>
    ungroup()
  ggplot(cm_df, aes(x = Reference, y = Prediction, fill = pct)) +
    geom_tile(colour = "grey85") +
    geom_text(aes(label = glue("{n}\n{scales::percent(pct, accuracy = 0.1)}")), lineheight = 0.9) +
    scale_fill_gradient(low = "white", high = "#009194", limits = c(0, 1),
                        labels = scales::percent_format(accuracy = 1)) +
    labs(title = title, x = "Reference class", y = "Prediction", fill = "% of Class") +
    theme_minimal(base_size = 14) +
    theme(panel.grid = element_blank(), panel.border = element_blank(),
          plot.background = element_rect(fill = "white", colour = NA))
}

plot_roc <- function(rk, class_levels, title) {
  class_colours <- setNames(rep(base_colours, length.out = length(class_levels)), class_levels)
  pROC::ggroc(rk$roc_list, linewidth = 2) +
    labs(title = title, x = "False Positive Rate", y = "True Positive Rate") +
    scale_colour_manual(values = class_colours) +
    theme_minimal() +
    theme(plot.background = element_rect(fill = "white", colour = NA)) +
    geom_text(
      data = data.frame(
        label = glue("{class_levels} (AUC={sprintf('%.3f', rk$per_class$auroc)})"),
        x = 0.65,
        y = seq(0.25, 0.25 + 0.05 * (length(class_levels) - 1), by = 0.05)
      ),
      aes(x = x, y = y, label = label), inherit.aes = FALSE, hjust = 0, size = 10
    )
}

plot_pr <- function(rk, class_levels, title) {
  labels <- glue("{class_levels} (AUPRC={sprintf('%.3f', rk$per_class$auprc)})")
  pr_df <- bind_rows(lapply(seq_along(class_levels), function(k) {
    d <- rk$pr_list[[k]]
    if (nrow(d) == 0) return(NULL)
    d$class <- labels[k]; d
  }))
  pr_df$class <- factor(pr_df$class, levels = labels)
  ggplot(pr_df, aes(x = recall, y = precision, colour = class)) +
    geom_path(linewidth = 2, alpha = 0.9) +
    coord_equal(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) +
    labs(title = title, x = "Recall", y = "Precision") +
    scale_colour_manual(values = setNames(rep(base_colours, length.out = length(class_levels)), labels)) +
    theme_minimal() +
    theme(plot.background = element_rect(fill = "white", colour = NA))
}

evaluate_run <- function(run_dir) {
  run <- basename(run_dir)
  scenario <- sub("__[^_]*$", "", run)
  mode <- sub("^.*__", "", run)
  class_levels <- class_levels_for_run(run_dir)
  pred_files <- c(P = file.path(run_dir, "predictions_P", "combined_test_scores.txt"),
                  D = file.path(run_dir, "predictions_D", "combined_test_scores.txt"))
  if (is.null(class_levels) || !any(file.exists(pred_files))) {
    warning(glue("{run}: no model or predictions yet, skipped"))
    return(NULL)
  }
  message(glue("Evaluating {run}"))
  out_dir <- file.path(run_dir, "eval")
  dir.create(out_dir, showWarnings = FALSE)

  per_class <- list(); overall <- list(); pairwise <- NULL
  for (pred_type in names(pred_files)) {
    if (!file.exists(pred_files[[pred_type]])) {
      warning(glue("{run}: {pred_files[[pred_type]]} missing"))
      next
    }
    df <- read_predictions(pred_files[[pred_type]], class_levels)
    rk <- NULL
    if (pred_type == "P") {
      scores <- as.matrix(df[, detect_score_columns(df, class_levels)])
      colnames(scores) <- class_levels
      pred <- class_levels[max.col(scores, ties.method = "first")]
      rk <- ranking_metrics(df$true_label, scores, class_levels)
      pairwise <- rk$pairwise
      ggsave(file.path(out_dir, "ROC_P.png"), plot_roc(rk, class_levels, glue("OvR ROC — {run}")),
             width = 12, height = 6, scale = 1.5)
      ggsave(file.path(out_dir, "PR_P.png"), plot_pr(rk, class_levels, glue("OvR Precision–Recall — {run}")),
             width = 12, height = 6, scale = 1.5)
    } else {
      n_dec <- length(class_levels) * (length(class_levels) - 1) / 2
      pred <- vote_predictions(as.matrix(df[, 1 + seq_len(n_dec)]), class_levels)
    }
    dm <- decision_metrics(df$true_label, pred, class_levels)
    write_csv(as.data.frame(dm$cm_tbl), file.path(out_dir, glue("{pred_type}_confusion_matrix.csv")))
    ggsave(file.path(out_dir, glue("CM_{pred_type}.png")),
           plot_cm(dm$cm_tbl, class_levels, glue("Confusion Matrix ({PRED_LABELS[[pred_type]]}) — {run}")),
           width = 12, height = 6, scale = 1.5)
    pc <- dm$per_class
    if (!is.null(rk)) pc <- left_join(pc, rk$per_class, by = "class")
    per_class[[pred_type]] <- mutate(pc, prediction = pred_type, .before = 1)
    overall[[pred_type]] <- mutate(dm$overall, prediction = pred_type,
                                   multiclass_auc = if (is.null(rk)) NA_real_ else rk$multiclass_auc, .before = 1)
  }
  per_class <- bind_rows(per_class)
  overall <- bind_rows(overall)
  write_csv(per_class, file.path(out_dir, "per_class_metrics.csv"))
  write_csv(overall, file.path(out_dir, "run_metrics.csv"))
  if (!is.null(pairwise)) write_csv(pairwise, file.path(out_dir, "pairwise_auc.csv"))

  add_ids <- function(x) if (is.null(x) || nrow(x) == 0) NULL else mutate(x, scenario = scenario, mode = mode, .before = 1)
  list(per_class = add_ids(per_class), overall = add_ids(overall), pairwise = add_ids(pairwise))
}

##### MAIN SCRIPT #####
scenarios <- read_tsv(scenario_path, show_col_types = FALSE)
train_counts <- scenarios |>
  select(scenario, family, starts_with("n_train_")) |>
  pivot_longer(starts_with("n_train_"), names_to = "class", names_prefix = "n_train_", values_to = "n_train") |>
  group_by(scenario) |>
  mutate(train_share = n_train / sum(n_train)) |>
  ungroup()

results <- lapply(list.dirs(runs_dir, recursive = FALSE), evaluate_run)
results <- results[!vapply(results, is.null, logical(1))]
if (length(results) == 0) stop("No run has predictions yet")

collect <- function(what) bind_rows(lapply(results, `[[`, what))
per_class <- collect("per_class") |>
  left_join(train_counts, by = c("scenario", "class")) |>
  relocate(family, .after = scenario) |>
  relocate(n_train, train_share, .after = class)
run_metrics <- collect("overall") |>
  left_join(distinct(train_counts, scenario, family), by = "scenario") |>
  relocate(family, .after = scenario)
pairwise_auc <- collect("pairwise")

dir.create(summary_dir, showWarnings = FALSE)
write_csv(per_class, file.path(summary_dir, "per_class_metrics.csv"))
write_csv(run_metrics, file.path(summary_dir, "run_metrics.csv"))
write_csv(pairwise_auc, file.path(summary_dir, "pairwise_auc.csv"))

# --- Summary figure ---
mode_colours <- setNames(c("#7F7F7F", "#D55E00"), MODE_LABELS)
label_runs <- function(df) {
  df |> mutate(mode = factor(MODE_LABELS[mode], levels = MODE_LABELS),
               prediction = factor(PRED_LABELS[prediction], levels = PRED_LABELS))
}
# Families left out of the summary figures (still evaluated and written to the CSVs): the scaled
# regulatory split has the same class ratio as "regulatory (exact)", only far fewer sequences
FIGURE_SKIP_FAMILIES <- c("regulatory")
# Families shown in a panel of their own (name = family, value = panel title), one column per
# class. Their classes are still the synthetic A/B/C motifs, only at the real data's class sizes;
# create_synth.py keeps that split in label order, so each class copies the size of one real class
NAMED_FAMILIES <- c("regulatory (exact)" = "Synthetic A/B/C motifs\nat the regulatory dataset's class sizes")
CLASS_ROLES    <- c(A = "enhancer", B = "promoter", C = "CTCF")
fig_class <- per_class |> filter(!family %in% FIGURE_SKIP_FAMILIES)

# The per-class figures put the training share on a binned axis, in panels. All other families
# share the first panel, with one bin per distinct share rounded to 2 significant figures, in
# order of share but evenly spaced; inside a bin, each scenario's class has its own slot (sorted
# by class, then scenario), so no point is moved off its share and none hide each other, and
# where a slot sits inside its bin means nothing. Each named family gets a panel with one bin
# per class, in order of share. "no weights" and "-wb" for the same class share its slot. Bins
# are numbered across all panels, so one set of x breaks and labels serves every panel.
shared_families <- setdiff(unique(scenarios$family), c(names(NAMED_FAMILIES), FIGURE_SKIP_FAMILIES))
SHARED_SECTION <- paste0("Synthetic A/B/C motifs\nat ", paste(shared_families, collapse = ", "), " ratios")
share_slots <- fig_class |>
  distinct(scenario, family, class, train_share) |>
  mutate(named = family %in% names(NAMED_FAMILIES),
         section = factor(ifelse(named, NAMED_FAMILIES[family], SHARED_SECTION),
                          levels = unname(c(SHARED_SECTION,
                                            NAMED_FAMILIES[intersect(names(NAMED_FAMILIES), scenarios$family)]))),
         # e.g. "B as promoter": still synthetic class B, at the size of the real promoter class
         class_label = ifelse(named & class %in% names(CLASS_ROLES), paste(class, "as", CLASS_ROLES[class]), class),
         share_bin = signif(train_share, 2)) |>
  arrange(section, share_bin, class, scenario) |>
  # a bin is one share in the shared panel and one class in a named family's panel
  mutate(bin = cumsum(!duplicated(paste(section, ifelse(named, class, share_bin))))) |>
  group_by(bin) |>
  mutate(slot = row_number(), n_slots = n()) |>
  ungroup() |>
  mutate(x = bin + (slot - (n_slots + 1) / 2) * 0.9 / max(n_slots),
         # 2 significant figures too: 0.099%, 0.90%, 9.0%, 24%, ...
         share_label = vapply(share_bin, function(s) scales::percent(s, accuracy = 10^(floor(log10(100 * s)) - 1)),
                              character(1)),
         bin_label = ifelse(named, paste0(class_label, "\n", share_label), share_label))
share_bins <- share_slots |> distinct(section, bin, bin_label) |> arrange(bin)
# every other bin is shaded, each panel starting unshaded
share_bands <- share_bins |> group_by(section) |> filter((bin - min(bin)) %% 2 == 1) |> ungroup()
# each panel runs from its first bin's left edge to its last bin's right edge (drawn with geom_blank)
section_edges <- share_bins |>
  group_by(section) |>
  summarise(lo = min(bin) - 0.5, hi = max(bin) + 0.5, .groups = "drop") |>
  pivot_longer(c(lo, hi), values_to = "x")
BIN_NOTE <- paste0(
  "Left: one bin per training-set share (in order, not to scale), each scenario's class in its own column, in no meaningful order\n",
  "Right: the same synthetic A/B/C motifs at the regulatory dataset's class sizes, one column per class\n",
  "Hollow = no weights, filled = -wb, joined by a line"
)

# One value per scenario's class at its slot: hollow = no weights, filled = -wb, joined by a
# grey line, with a panel per section. `d` has scenario, class, mode ("none"/"wb") and value,
# plus the column named in `row_facet` when the panels also get a row per value of it
plot_binned <- function(d, row_facet = NULL) {
  d <- left_join(d, select(share_slots, scenario, class, section, x), by = c("scenario", "class"))
  key <- c("scenario", "class", row_facet)
  links <- inner_join(d |> filter(mode == "none") |> select(all_of(key), section, x, value_none = value),
                      d |> filter(mode == "wb") |> select(all_of(key), value_wb = value),
                      by = key)
  d <- mutate(d, mode = factor(MODE_LABELS[mode], levels = MODE_LABELS))
  wb_colour <- mode_colours[[MODE_LABELS[["wb"]]]]
  # every layer's data carries `section`, so each panel's x range covers only its own bins
  ggplot(d, aes(x = x, y = value)) +
    geom_blank(data = section_edges, aes(x = x), inherit.aes = FALSE) +
    geom_rect(data = share_bands, aes(xmin = bin - 0.5, xmax = bin + 0.5, ymin = -Inf, ymax = Inf),
              inherit.aes = FALSE, fill = "grey60", alpha = 0.12) +
    geom_segment(data = links, aes(x = x, xend = x, y = value_none, yend = value_wb),
                 inherit.aes = FALSE, colour = "grey60", linewidth = 0.4) +
    geom_point(data = filter(d, mode == MODE_LABELS[["none"]]), aes(shape = class, colour = mode),
               fill = "white", size = 3, stroke = 0.8) +
    geom_point(data = filter(d, mode == MODE_LABELS[["wb"]]), aes(shape = class, colour = mode),
               fill = wb_colour, size = 1.8, stroke = 0.8) +
    facet_grid(reformulate("section", response = row_facet), scales = "free_x", space = "free_x") +
    scale_x_continuous(breaks = share_bins$bin, labels = share_bins$bin_label, expand = c(0, 0)) +
    scale_y_continuous(limits = c(0, 1)) +
    scale_shape_manual(values = c(21, 24, 22, 23, 25)) +
    # drop = FALSE keeps both keys, so the two-value override.aes always matches
    scale_colour_manual(values = mode_colours, drop = FALSE) +
    guides(colour = guide_legend(override.aes = list(shape = 21, fill = c("white", wb_colour), size = c(3, 1.8))),
           shape = guide_legend(override.aes = list(colour = "grey30", fill = "grey30", size = 2.5))) +
    labs(subtitle = BIN_NOTE, x = "Training-set share of the class", colour = NULL, shape = "Class") +
    theme_minimal(base_size = 13) +
    theme(panel.grid.major.x = element_blank(), panel.grid.minor.x = element_blank(),
          panel.spacing.x = unit(1.5, "lines"), panel.border = element_rect(colour = "grey85", fill = NA))
}

# Table-style heatmap of one value per scenario's class: one row per class, in slot order (the
# shared panel's bins, smallest share at the top, then each named family's block), with lines
# between share bins and around each named family's block; one column per mode, each cell
# shaded by the value and labelled with it
plot_heatmap <- function(d, value_name) {
  rows <- d |>
    distinct(scenario, class) |>
    inner_join(select(share_slots, scenario, class, section, named, bin, share_label, class_label),
               by = c("scenario", "class")) |>
    arrange(bin, class, scenario) |>
    mutate(y = rev(seq_len(n())),
           row_group = ifelse(named, as.character(section), paste("bin", bin)),
           # the axis text is monospace (see theme below), so the padding lines the fields up as columns
           label = paste(str_pad(share_label, max(nchar(share_label))),
                         str_pad(scenario, max(nchar(scenario)), side = "right"), class_label, sep = "  "))
  group_edges <- rows |>
    group_by(row_group) |>
    summarise(edge = min(y) - 0.5, .groups = "drop") |>
    filter(edge > 0.5)
  d <- d |>
    inner_join(select(rows, scenario, class, y), by = c("scenario", "class")) |>
    mutate(mode = factor(MODE_LABELS[mode], levels = MODE_LABELS))
  ggplot(d, aes(x = mode, y = y, fill = value)) +
    geom_tile(colour = "white", linewidth = 0.3) +
    geom_text(aes(label = sprintf("%.3f", value)), size = 3.3) +
    geom_hline(data = group_edges, aes(yintercept = edge), colour = "grey35", linewidth = 0.4) +
    scale_x_discrete(position = "top") +
    scale_y_continuous(breaks = rows$y, labels = rows$label, expand = c(0, 0)) +
    scale_fill_gradient(low = "white", high = "#009194", limits = c(0, 1)) +
    labs(subtitle = "Rows: training-set share · scenario · class, grouped as in the binned plots",
         x = NULL, y = NULL, fill = value_name) +
    theme_minimal(base_size = 12) +
    theme(panel.grid = element_blank(), axis.text.y = element_text(family = "mono"),
          plot.title.position = "plot")
}

# Recall: the binned figure and a heatmap table, saved separately for each prediction type
RECALL_PLOTS <- list()
RECALL_TABLES <- list()
for (pt in intersect(names(PRED_LABELS), unique(fig_class$prediction))) {
  d <- fig_class |> filter(prediction == pt) |> select(scenario, class, mode, value = recall)
  RECALL_PLOTS[[pt]] <- plot_binned(d) +
    labs(title = glue("Per-class recall against the class's share of the training set ({PRED_LABELS[[pt]]})"),
         y = "Recall")
  RECALL_TABLES[[pt]] <- plot_heatmap(d, "Recall") +
    labs(title = glue("Per-class recall ({PRED_LABELS[[pt]]})"))
  ggsave(file.path(summary_dir, glue("recall_vs_training_share_{pt}.png")), RECALL_PLOTS[[pt]],
         width = 15, height = 6, dpi = 150, bg = "white")
  ggsave(file.path(summary_dir, glue("recall_heatmap_{pt}.png")), RECALL_TABLES[[pt]],
         width = 7.5, height = 1.6 + 0.24 * nrow(distinct(d, scenario, class)), dpi = 150, bg = "white")
}

# AUROC and AUPRC from -P in the same layout, one metric above the other so the slots have room
rank_df <- fig_class |>
  filter(prediction == "P") |>
  select(scenario, class, mode, AUROC = auroc, AUPRC = auprc) |>
  pivot_longer(c(AUROC, AUPRC), names_to = "metric", values_to = "value") |>
  mutate(metric = factor(metric, levels = c("AUROC", "AUPRC")))
RANK_PLOT <- plot_binned(rank_df, row_facet = "metric") +
  labs(title = "OvR AUROC and AUPRC from -P", y = NULL)

overall_plot_df <- label_runs(run_metrics) |>
  filter(!family %in% FIGURE_SKIP_FAMILIES) |>
  mutate(scenario = factor(scenario, levels = scenarios$scenario)) |>
  pivot_longer(c(balanced_accuracy, multiclass_mcc), names_to = "metric", values_to = "value") |>
  mutate(metric = factor(c(balanced_accuracy = "Balanced accuracy", multiclass_mcc = "MCC")[metric],
                         levels = c("Balanced accuracy", "MCC")))
OVERALL_PLOT <- ggplot(overall_plot_df, aes(x = scenario, y = value, colour = mode, shape = prediction)) +
  geom_point(size = 2.5, position = position_dodge(width = 0.6)) +
  scale_colour_manual(values = mode_colours) +
  facet_wrap(~ metric, ncol = 1) +
  labs(title = "Overall performance per scenario", x = NULL, y = NULL, colour = NULL, shape = NULL) +
  theme_minimal(base_size = 13) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1))

ggsave(file.path(summary_dir, "auroc_auprc_vs_training_share.png"), RANK_PLOT,
       width = 15, height = 9, dpi = 150, bg = "white")
ggsave(file.path(summary_dir, "overall_per_scenario.png"), OVERALL_PLOT,
       width = 14, height = 8, dpi = 150, bg = "white")

# The recall heatmaps are too tall for the combined figure, so it has the binned plots only
SUMMARY_PLOT <- wrap_plots(unname(c(RECALL_PLOTS, list(RANK_PLOT, OVERALL_PLOT))), ncol = 1,
                           heights = c(rep(1, length(RECALL_PLOTS)), 1.5, 1.4)) &
  theme(plot.background = element_rect(fill = "white", colour = NA))
ggsave(file.path(summary_dir, "summary.png"), SUMMARY_PLOT, width = 15, height = 23, dpi = 150, bg = "white")

message("Balanced accuracy per run:")
print(run_metrics |>
        select(scenario, mode, prediction, balanced_accuracy) |>
        pivot_wider(names_from = c(prediction, mode), values_from = balanced_accuracy),
      n = Inf)
message(glue("Evaluated {length(results)} runs. Per-run results in {runs_dir}/<run>/eval/, summary in {summary_dir}/"))
