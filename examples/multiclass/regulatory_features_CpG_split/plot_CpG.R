#! /usr/bin/env Rscript
library(Biostrings)
library(GenomicRanges)
library(rtracklayer)
library(BSgenome.Hsapiens.UCSC.hg38)
library(dplyr)
library(ggplot2)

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

# Each plot is shown in the RStudio Plots pane and saved as a PNG in PLOT_DIR (see
# show_and_save). If this is run non-interactively (Rscript), the on-screen copy goes to
# a null device so no Rplots.pdf is written; the PNGs are still saved.
if (!interactive()) pdf(NULL)

#### SETTINGS ####
feature_types <- c("promoter", "enhancer", "CTCF_binding_site")
OE_XLIM        <- c(0, 1.5)  # O/E axis zoom only (x-axis of the O/E plots, y-axis of the %GC scatter);
                             # every value is used, counts beyond are in the caption
BINWIDTH       <- 0.02       # histogram bin width
DENSITY_ADJUST <- 1          # density bandwidth multiplier: >1 smoother, <1 more detail
PLOT_DIR       <- "CpG_Plots" # every plot is also saved here as a PNG (next to this script)

#### LOAD DATA ####
gff_file <- "./Homo_sapiens.GRCh38.regulatory_features.v115.gff3"

# Load GFF3 file
gff <- rtracklayer::import(gff_file)

# Standardize chromosome names to have "chr" prefix
seqlevels(gff) <- paste0("chr", gsub("^chr", "", seqlevels(gff)))
strand(gff) <- "*"
# Get the reference genome
genome <- BSgenome.Hsapiens.UCSC.hg38

# Keep the three classes used by the model (drops open_chromatin_region)
gff <- gff[gff$type %in% feature_types]

# Same sequences that make_FASTAs.R writes to the FASTA files
seqs <- getSeq(genome, gff)

#### CpG OBSERVED / EXPECTED ####
# Gardiner-Garden & Frommer (1987): O/E = (n_CpG * L) / (n_C * n_G)
# L counts A/C/G/T only (N excluded). O/E is undefined (NA) for sequences with no C or no G.
# %GC = 100 * (n_C + n_G) / L
base_counts <- letterFrequency(seqs, letters = c("A", "C", "G", "T"))
n_C   <- as.numeric(base_counts[, "C"])
n_G   <- as.numeric(base_counts[, "G"])
L     <- rowSums(base_counts)
n_CpG <- dinucleotideFrequency(seqs)[, "CG"]

cpg_df <- data.frame(
    type    = factor(as.character(gff$type), levels = feature_types),
    length  = width(gff),
    n_CpG   = n_CpG,
    pct_GC  = 100 * (n_C + n_G) / L,
    obs_exp = ifelse(n_C > 0 & n_G > 0, (n_CpG * L) / (n_C * n_G), NA_real_)
)

#### SUMMARY ####
cpg_summary <- cpg_df |>
    group_by(type) |>
    summarise(
        n_features    = n(),
        n_undefined   = sum(is.na(obs_exp)),
        pct_no_CpG    = 100 * mean(n_CpG == 0),
        median_length = median(length),
        q25_OE        = quantile(obs_exp, 0.25, na.rm = TRUE),
        median_OE     = median(obs_exp, na.rm = TRUE),
        q75_OE        = quantile(obs_exp, 0.75, na.rm = TRUE),
        n_above_xlim  = sum(obs_exp > OE_XLIM[2], na.rm = TRUE),
        .groups = "drop"
    )
print(as.data.frame(cpg_summary), digits = 3)

#### PLOTS ####
OE_COLOUR     <- "#009194"
DATA_SUBTITLE <- "Ensembl GRCh38 regulatory features v115, all chromosomes (train + test)"
fmt_n         <- scales::label_comma()
type_names    <- as.character(cpg_summary$type)

type_stats <- setNames(
    sprintf("n = %s; median length %.0f bp; %.1f%% contain no CpG",
            fmt_n(cpg_summary$n_features),
            cpg_summary$median_length, cpg_summary$pct_no_CpG),
    type_names
)
facet_labels <- setNames(paste0(type_names, " (", type_stats, ")"), type_names)

# Caption listing, per type, the values that cannot be seen in the plot
oe_caption <- function(types) {
    s       <- cpg_summary[cpg_summary$type %in% types, ]
    s_names <- as.character(s$type)
    paste0(
        "Not shown, O/E > ", OE_XLIM[2], " (outside the plotted range): ",
        paste(s_names, fmt_n(s$n_above_xlim), collapse = ", "),
        "\nNot plotted, O/E undefined (no C or no G): ",
        paste(s_names, fmt_n(s$n_undefined), collapse = ", ")
    )
}

# One O/E distribution plot, drawn as a histogram (counts) or a density curve.
# facet_by (a column name) gives one panel per value of that column (shared x-axis,
# free y-axis), with strip text looked up in the named vector facet_labels.
oe_plot <- function(df, kind = c("histogram", "density"), title, subtitle, caption,
                    facet_by = NULL, facet_labels = NULL) {
    kind <- match.arg(kind)
    p <- ggplot(df, aes(x = obs_exp))
    if (kind == "histogram") {
        p <- p + geom_histogram(binwidth = BINWIDTH, boundary = 0,
                                fill = OE_COLOUR, colour = "white", linewidth = 0.2)
    } else {
        # O/E cannot be negative: bounds reflects the curve at 0 instead of letting it spill below.
        # The curve is evaluated over the full data range (up to ~7), not just the 0-1.5 view,
        # so n is raised from the default 512 to keep it smooth inside the view.
        p <- p + geom_density(bounds = c(0, Inf), adjust = DENSITY_ADJUST, n = 2048,
                              colour = OE_COLOUR, fill = OE_COLOUR, alpha = 0.25, linewidth = 0.8)
    }
    if (!is.null(facet_by)) {
        p <- p + facet_wrap(facet_by, ncol = 1, scales = "free_y",
                            labeller = as_labeller(facet_labels))
    }
    p +
        coord_cartesian(xlim = OE_XLIM) +
        scale_y_continuous(labels = if (kind == "histogram") fmt_n else waiver(),
                           expand = expansion(mult = c(0, 0.05))) +
        labs(
            title    = title,
            subtitle = subtitle,
            x        = "CpG observed / expected  [ (n_CpG x L) / (n_C x n_G) ]",
            y        = if (kind == "histogram") "Number of features" else "Density",
            caption  = caption
        ) +
        theme_minimal(base_size = 14) +
        theme(
            panel.grid.minor = element_blank(),
            strip.text       = element_text(hjust = 0, face = "bold"),
            plot.caption     = element_text(hjust = 0),
            plot.background  = element_rect(fill = "white", colour = NA)
        )
}

# Shows a plot in the RStudio Plots pane and saves it as PLOT_DIR/<name>.png (sizes in inches).
# The folder is created here, so any section can be re-run on its own.
show_and_save <- function(p, name, height = 7, width = 12) {
    print(p)
    dir.create(PLOT_DIR, showWarnings = FALSE)
    path <- file.path(PLOT_DIR, paste0(name, ".png"))
    ggsave(path, plot = p, width = width, height = height, dpi = 300)
    message("Saved ", path)
}

plot_df     <- cpg_df[!is.na(cpg_df$obs_exp), ]
promoter_df <- plot_df[plot_df$type == "promoter", ]

all_title         <- "CpG observed/expected ratio by regulatory feature type"
promoter_title    <- "CpG observed/expected ratio: promoters"
promoter_subtitle <- paste0(DATA_SUBTITLE, "\n", type_stats[["promoter"]])

# All three feature types, one panel each
p_all_hist    <- oe_plot(plot_df, "histogram", all_title, DATA_SUBTITLE,
                         oe_caption(feature_types), facet_by = "type", facet_labels = facet_labels)
p_all_density <- oe_plot(plot_df, "density", all_title, DATA_SUBTITLE,
                         oe_caption(feature_types), facet_by = "type", facet_labels = facet_labels)

# Promoters only
p_promoter_hist    <- oe_plot(promoter_df, "histogram", promoter_title, promoter_subtitle,
                              oe_caption("promoter"))
p_promoter_density <- oe_plot(promoter_df, "density", promoter_title, promoter_subtitle,
                              oe_caption("promoter"))

# Each show_and_save() adds a plot to the RStudio Plots pane (step between them with its
# arrows) and saves it to PLOT_DIR
show_and_save(p_all_hist,         "OE_histogram_all_types", height = 10)
show_and_save(p_all_density,      "OE_density_all_types",   height = 10)
show_and_save(p_promoter_hist,    "OE_histogram_promoters")
show_and_save(p_promoter_density, "OE_density_promoters")

#### CHECKS: WHERE DO THE CpG-FREE PROMOTERS COME FROM? ####
# Promoters with no CpG all land at exactly O/E = 0, which makes a tall first bar.
# These checks look at which promoters they are (length, chromosome, gene biotype)
# and confirm that strand cannot change O/E.
CPG_COUNT_MAX <- 40   # the CpG-count plot shows promoters with 0 to CPG_COUNT_MAX CpGs
OE_DIP        <- 0.5  # rough dip between the two promoter O/E peaks (only used in summaries)

is_prom <- cpg_df$type == "promoter"
prom    <- gff[is_prom]
pc      <- cpg_df[is_prom, ]
pc$zero    <- pc$n_CpG == 0
pc$chr     <- factor(sub("^chr", "", as.character(seqnames(prom))), levels = c(1:22, "X", "Y"))
pc$len_bin <- cut(pc$length, breaks = c(0, 50, 100, 200, 300, 400, 500, 501, Inf),
                  labels = c("1-50", "51-100", "101-200", "201-300", "301-400", "401-500", "501", ">501"))
# gene_biotype can list several genes; keep the first one
pc$biotype <- sub(",.*", "", vapply(as.list(prom$gene_biotype), paste, character(1), collapse = ","))

# Number of promoters, number with no CpG and % with no CpG, per group
zero_rate <- function(df, ...) {
    df |> group_by(...) |>
        summarise(n = n(), n_zero = sum(zero), pct_zero = round(100 * mean(zero), 1), .groups = "drop")
}

# Three stacked panels for one grouping: all promoters, CpG-free promoters, % CpG-free.
# The grey line in the bottom panel is the overall % CpG-free.
zero_rate_plot <- function(rates, group_col, x_label, title) {
    metrics <- c("All promoters", "CpG-free promoters", "% of promoters that are CpG-free")
    long <- data.frame(
        group  = rep(rates[[group_col]], times = 3),
        metric = factor(rep(metrics, each = nrow(rates)), levels = metrics),
        value  = c(rates$n, rates$n_zero, rates$pct_zero)
    )
    overall <- data.frame(metric = factor(metrics[3], levels = metrics),
                          value  = 100 * mean(pc$zero))
    ggplot(long, aes(x = group, y = value)) +
        geom_col(fill = OE_COLOUR, width = 0.6) +
        geom_hline(data = overall, aes(yintercept = value), colour = "grey40", linewidth = 0.4) +
        facet_wrap(~ metric, ncol = 1, scales = "free_y") +
        scale_y_continuous(labels = fmt_n, expand = expansion(mult = c(0, 0.05))) +
        labs(
            title    = title,
            subtitle = sprintf("Overall, %.1f%% of promoters contain no CpG (grey line in the bottom panel)",
                               overall$value),
            x        = x_label,
            y        = NULL
        ) +
        theme_minimal(base_size = 14) +
        theme(
            panel.grid.minor   = element_blank(),
            panel.grid.major.x = element_blank(),
            strip.text         = element_text(hjust = 0, face = "bold"),
            plot.background    = element_rect(fill = "white", colour = NA)
        )
}

# Check 1: CpG count per promoter. If the zeros were an artefact, the 0 bar would
# stand out from 1, 2, 3 ... CpGs instead of continuing the same trend.
cat("\n== Check 1: number of CpGs per promoter (15 = 15 or more) ==\n")
print(table(n_CpG = pmin(pc$n_CpG, 15)))

cpg_counts <- count(pc, n_CpG)
p_check_cpg_count <- ggplot(cpg_counts[cpg_counts$n_CpG <= CPG_COUNT_MAX, ],
                            aes(x = n_CpG, y = n, fill = n_CpG == 0)) +
    geom_col(width = 0.8) +
    scale_fill_manual(values = c("TRUE" = OE_COLOUR, "FALSE" = "grey55"), guide = "none") +
    scale_x_continuous(breaks = seq(0, CPG_COUNT_MAX, by = 5)) +
    scale_y_continuous(labels = fmt_n, expand = expansion(mult = c(0, 0.05))) +
    labs(
        title    = "Number of CpGs per promoter",
        subtitle = "Promoters with no CpG highlighted",
        x        = "CpGs in the promoter sequence",
        y        = "Number of promoters",
        caption  = sprintf("Not shown: %s promoters with more than %s CpGs",
                           fmt_n(sum(pc$n_CpG > CPG_COUNT_MAX)), CPG_COUNT_MAX)
    ) +
    theme_minimal(base_size = 14) +
    theme(
        panel.grid.minor   = element_blank(),
        panel.grid.major.x = element_blank(),
        plot.caption       = element_text(hjust = 0),
        plot.background    = element_rect(fill = "white", colour = NA)
    )
show_and_save(p_check_cpg_count, "check1_CpG_count_promoters")

# Check 2: promoter length. Short sequences often contain no CpG just by chance.
length_rates <- zero_rate(pc, len_bin)
cat("\n== Check 2: CpG-free promoters by promoter length ==\n")
print(as.data.frame(length_rates))
p_check_length <- zero_rate_plot(length_rates, "len_bin", "Promoter length (bp)",
                                 "CpG-free promoters by promoter length")
show_and_save(p_check_length, "check2_CpG_free_by_length", height = 10)

# Check 3: chromosome (this GFF has no MT features)
chr_rates <- zero_rate(pc, chr)
cat("\n== Check 3: CpG-free promoters by chromosome (highest % first) ==\n")
print(as.data.frame(arrange(chr_rates, -pct_zero)))
p_check_chr <- zero_rate_plot(chr_rates, "chr", "Chromosome", "CpG-free promoters by chromosome")
show_and_save(p_check_chr, "check3_CpG_free_by_chromosome", height = 10)

# Check 4: gene biotype, and whether the two O/E peaks line up with biotype
biotype_rates <- pc |>
    group_by(biotype) |>
    summarise(
        n             = n(),
        n_zero        = sum(zero),
        pct_zero      = round(100 * mean(zero), 1),
        median_OE     = round(median(obs_exp, na.rm = TRUE), 2),
        pct_above_dip = round(100 * mean(obs_exp > OE_DIP, na.rm = TRUE), 1),
        .groups = "drop"
    )
cat("\n== Check 4: CpG-free promoters and O/E by gene biotype (pct_above_dip = % with O/E > ",
    OE_DIP, ") ==\n", sep = "")
print(as.data.frame(biotype_rates))

biotype_labels <- setNames(
    sprintf("%s (n = %s; %.1f%% CpG-free; median O/E %.2f; %.1f%% with O/E > %s)",
            biotype_rates$biotype, fmt_n(biotype_rates$n), biotype_rates$pct_zero,
            biotype_rates$median_OE, biotype_rates$pct_above_dip, OE_DIP),
    biotype_rates$biotype
)
biotype_df       <- pc[!is.na(pc$obs_exp), ]
biotype_title    <- "CpG observed/expected ratio: promoters by gene biotype"
biotype_subtitle <- paste0(DATA_SUBTITLE, "\nBiotype of the first gene listed for each promoter")

p_check_biotype_hist    <- oe_plot(biotype_df, "histogram", biotype_title, biotype_subtitle,
                                   oe_caption("promoter"), facet_by = "biotype",
                                   facet_labels = biotype_labels)
p_check_biotype_density <- oe_plot(biotype_df, "density", biotype_title, biotype_subtitle,
                                   oe_caption("promoter"), facet_by = "biotype",
                                   facet_labels = biotype_labels)
# One panel per biotype, so the saved height grows with the number of biotypes
biotype_height <- 3 + 3 * n_distinct(biotype_df$biotype)
show_and_save(p_check_biotype_hist,    "check4_OE_histogram_by_biotype", height = biotype_height)
show_and_save(p_check_biotype_density, "check4_OE_density_by_biotype",   height = biotype_height)

# Check 5: strand. O/E on the reverse complement must be identical, so strand = "*" cannot matter
oe_of <- function(s) {
    b <- letterFrequency(s, c("A", "C", "G", "T"))
    dinucleotideFrequency(s)[, "CG"] * rowSums(b) / (b[, "C"] * b[, "G"])
}
cat("\n== Check 5: is O/E identical on the reverse strand? (expect TRUE) ==\n")
print(all.equal(oe_of(seqs[is_prom]), oe_of(reverseComplement(seqs[is_prom]))))

# Check 6: the longest CpG-free promoters, to look up in the Ensembl or UCSC browser
cat("\n== Check 6: the 10 longest CpG-free promoters ==\n")
print(head(prom[pc$zero][order(-pc$length[pc$zero])], 10))

#### PROMOTER HIGH/LOW CpG SPLIT: %GC vs CpG O/E ####
# Each promoter's GC content against its CpG O/E, for choosing the high/low CpG split.
# Once the cut-offs are chosen from this plot, fill them in below and re-run this
# section to draw them as dotted lines (this also overwrites the saved PNG). NA = no
# line. Each can take more than one value, e.g. c(0.48, 0.75) for two O/E lines.
SPLIT_GC      <- 55    # %GC cut-off (0-100): vertical dotted line
SPLIT_OE      <- 0.5    # CpG O/E cut-off: horizontal dotted line
SCATTER_ALPHA <- 0.15  # point transparency: lower if the clouds look solid, higher if faint

split_gc <- SPLIT_GC[!is.na(SPLIT_GC)]
split_oe <- SPLIT_OE[!is.na(SPLIT_OE)]
fmt_cut  <- function(x) if (length(x) == 0) "not set" else paste(x, collapse = ", ")

scatter_caption <- paste0(
    oe_caption("promoter"),
    "\nGrey lines: density contours",
    "\nDotted lines (high/low CpG split): %GC = ", fmt_cut(split_gc), "; O/E = ", fmt_cut(split_oe)
)

p_promoter_scatter <- ggplot(promoter_df, aes(x = pct_GC, y = obs_exp)) +
    geom_point(shape = 16, size = 0.6, alpha = SCATTER_ALPHA, colour = OE_COLOUR) +
    geom_density_2d(colour = "grey25", linewidth = 0.3)
# The split lines are only added once a cut-off has been filled in
if (length(split_gc) > 0) {
    p_promoter_scatter <- p_promoter_scatter +
        geom_vline(xintercept = split_gc, linetype = "dotted", colour = "black", linewidth = 0.8)
}
if (length(split_oe) > 0) {
    p_promoter_scatter <- p_promoter_scatter +
        geom_hline(yintercept = split_oe, linetype = "dotted", colour = "black", linewidth = 0.8)
}
p_promoter_scatter <- p_promoter_scatter +
    coord_cartesian(ylim = OE_XLIM) +
    scale_x_continuous(breaks = seq(0, 100, by = 10)) +
    scale_y_continuous(breaks = seq(0, 3, by = 0.25)) +
    labs(
        title    = "CpG observed/expected ratio vs GC content: promoters",
        subtitle = promoter_subtitle,
        x        = "GC content (%)",
        y        = "CpG observed / expected",
        caption  = scatter_caption
    ) +
    theme_minimal(base_size = 14) +
    theme(
        panel.grid.minor = element_blank(),
        plot.caption     = element_text(hjust = 0),
        plot.background  = element_rect(fill = "white", colour = NA)
    )
show_and_save(p_promoter_scatter, "GC_vs_OE_scatter_promoters", height = 9)
