#! /usr/bin/env Rscript
library(Biostrings)
library(GenomicRanges)
library(rtracklayer)
library(BSgenome.Hsapiens.UCSC.hg38)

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

#### LOAD DATA ####
gff_file <- "./Homo_sapiens.GRCh38.regulatory_features.v115.gff3"
output_dir <- "./FASTAs"
dir.create(output_dir)

# Load GFF3 file
gff <- rtracklayer::import(gff_file)

# Standardize chromosome names to have "chr" prefix
seqlevels(gff) <- paste0("chr", gsub("^chr", "", seqlevels(gff)))
strand(gff) <- "*"
# Get the reference genome
genome <- BSgenome.Hsapiens.UCSC.hg38

#### PROMOTER CpG SPLIT ####
# Promoters are split by CpG content, using cut-offs chosen from the %GC vs CpG O/E
# scatter in plot_CpG.R. HCpG_Promoter: O/E >= SPLIT_OE and %GC >= SPLIT_GC.
# LCpG_Promoter: every other promoter, including any with undefined O/E
# (no C or no G, so no CpG).
SPLIT_OE      <- 0.5
SPLIT_GC      <- 55

# Class of each GFF feature: its type, except promoters, which get their CpG class.
# Same formulas as plot_CpG.R, counting A/C/G/T only (N excluded):
# O/E = (n_CpG * L) / (n_C * n_G), %GC = 100 * (n_C + n_G) / L
fasta_class <- as.character(gff$type)
prom_idx    <- which(fasta_class == "promoter")
prom_seqs   <- getSeq(genome, gff[prom_idx])
base_counts <- letterFrequency(prom_seqs, letters = c("A", "C", "G", "T"))
n_C     <- as.numeric(base_counts[, "C"])
n_G     <- as.numeric(base_counts[, "G"])
L       <- rowSums(base_counts)
n_CpG   <- dinucleotideFrequency(prom_seqs)[, "CG"]
prom_oe <- ifelse(n_C > 0 & n_G > 0, (n_CpG * L) / (n_C * n_G), NA_real_)
prom_gc <- 100 * (n_C + n_G) / L
is_hcpg <- !is.na(prom_oe) & prom_oe >= SPLIT_OE & prom_gc >= SPLIT_GC
fasta_class[prom_idx] <- ifelse(is_hcpg, "HCpG_Promoter", "LCpG_Promoter")

#### PARSE FEATURES BY TYPE ####
# Output classes: FASTA file names and source= tags. Promoters are replaced by their
# two CpG classes; enhancer and CTCF_binding_site are unchanged.
feature_types <- c("HCpG_Promoter", "LCpG_Promoter", "enhancer", "CTCF_binding_site")

# Create lists to store sequences for each feature type
feature_list <- list()

  for (ftype in feature_types) {
    # Subset GFF to this class (promoters by their CpG class)
    subset_gff <- gff[fasta_class == ftype]
    
    if (length(subset_gff) > 0) {
        # Extract sequences from genome
        seqs <- getSeq(genome, subset_gff)
        
        # Create informative names with chromosome and coordinates
        names(seqs) <- paste0(
            as.character(seqnames(subset_gff)), ":",
            start(subset_gff), "-",
            end(subset_gff), "|",
            subset_gff$ID, "|",
            "source=", ftype
        )
        
        # Split into test (chr1, chr2) and train (others)
        chrs <- as.character(seqnames(subset_gff))
        test_idx <- chrs %in% c("chr1", "chr2")
        train_idx <- !test_idx
        
        feature_list[[ftype]] <- list(
            full = seqs,
            train = seqs[train_idx],
            test = seqs[test_idx],
            train_idx = train_idx,
            test_idx = test_idx
        )
    }
}

#### WRITE FULL FASTA FILES ####
for (ftype in feature_types) {
    if (!is.null(feature_list[[ftype]])) {
        full_path <- file.path(output_dir, paste0(ftype, "_FULL.fa"))
        writeXStringSet(feature_list[[ftype]]$full, filepath = full_path, format = "fasta")
        cat("Written:", full_path, "\n")
    }
}

#### WRITE TRAIN FASTA FILES ####
for (ftype in feature_types) {
    if (!is.null(feature_list[[ftype]]) && length(feature_list[[ftype]]$train) > 0) {
        train_path <- file.path(output_dir, paste0(ftype, "_train.fa"))
        writeXStringSet(feature_list[[ftype]]$train, filepath = train_path, format = "fasta")
        cat("Written:", train_path, "\n")
    }
}

#### WRITE TEST FASTA FILES ####
for (ftype in feature_types) {
    if (!is.null(feature_list[[ftype]]) && length(feature_list[[ftype]]$test) > 0) {
        test_path <- file.path(output_dir, paste0(ftype, "_test.fa"))
        writeXStringSet(feature_list[[ftype]]$test, filepath = test_path, format = "fasta")
        cat("Written:", test_path, "\n")
    }
}

#### WRITE COMBINED TEST FASTA ####
all_test_seqs <- do.call(c, lapply(feature_types, function(ftype) {
    if (!is.null(feature_list[[ftype]])) feature_list[[ftype]]$test else NULL
}))
if (length(all_test_seqs) > 0) {
    combined_test_path <- file.path(output_dir, "combined_test.fa")
    writeXStringSet(all_test_seqs, filepath = combined_test_path, format = "fasta")
    cat("Written:", combined_test_path, "\n")
}

#### SUMMARY ####
cat("\nPromoter CpG split: HCpG_Promoter = O/E >= ", SPLIT_OE, " and %GC >= ", SPLIT_GC,
    "; all other promoters = LCpG_Promoter\n", sep = "")
for (ftype in feature_types) {
    if (!is.null(feature_list[[ftype]])) {
        cat("\n", ftype, ":\n", sep = "")
        cat("  Total:", length(feature_list[[ftype]]$full), "\n")
        cat("  Train:", length(feature_list[[ftype]]$train), "\n")
        cat("  Test:", length(feature_list[[ftype]]$test), "\n")
    }
}

