# Reproducing the mLS-GKM Application Note analyses

This directory contains the scripts and configuration needed to reproduce the benchmarking and multi-class analyses reported in the mLS-GKM Application Note. Each subsection below corresponds to one figure panel or supplementary result; everything assumes you are running from the `examples/` directory of the repository unless stated otherwise.

## Prerequisites

- A built and installed `mLS-GKM` (`gkmtrain`, `gkmpredict`,
  `gkmexplain` in `../bin/`).
- The original [LS-GKM + gkmexplain](https://github.com/kundajelab/lsgkm) build, for the head-to-head equivalence and speed comparisons. 
- SLURM (for the job scripts).
    - Alternatively these scripts can be adapted to run on other schedulers or locally; the SLURM job scripts are provided as-is and may require adjustments to fit your cluster configuration (e.g. partition names, memory limits, job array syntax). 
    - If using SLURM the `job` files will need to be edited to set up the correct partition name for your cluster. Alternatively, the `sbatch` commands can be run directly on the command line with the appropriate arguments for your cluster, e.g. `sbatch --partition=your_partition_name <JOB_FILE>`.
 

A reference Conda environment is provided as `environment.yml` in the scripts directory. To create and activate:

```sh
conda env create -f ../scripts/environment.yml
conda activate mLS-GKM
```

## Reference genomes

The analyses use:

- `hg19` human reference ([UCSC](https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.fa.gz)).
    - Used for generating the FASTA records from the ENCODE bigBed files, as well as the repeat/GC matched negatives
- `GRCh38 regulatory features` from Ensembl Regulatory Build release v115 ([Ensembl FTP](https://ftp.ensembl.org/pub/release-115/regulation/homo_sapiens/GRCh38/annotation/)), specifically `Homo_sapiens.GRCh38.regulatory_features.v115.gff3.gz`
- `hg38` human reference, from the [BSgenome.Hsapiens.UCSC.hg38](https://bioconductor.org/packages/BSgenome.Hsapiens.UCSC.hg38/) Bioconductor package.
    - Used by `make_FASTAs.R` and `plot_CpG.R` to extract the sequence of each regulatory feature

## Directory layout
```
examples/
├── figure1_panel.R                         Recreate Fig. 1
├── README.md                               (this file)
├── supplemental_figures.R                  Recreate all Supplemental Figures
├── supplemental_figures/                   Output of supplemental_figures.R
├── SPEEDUP/
│   └── ENCODE_DATA/                        Raw and processed ENCODE datasets
│        ├── evalute_metrics.R              Compute ROC/PR/MCC metrics + plots
│        ├── filter_bigbed.py               Count records and build bigbed_list.tsv
│        ├── plot_resource_comparison.R     Plot memory and run time comparisons
│        ├── Predict_LS-GKM.job             Predict on test FASTA (LS-GKM)
│        ├── Predict_mLS-GKM.job            Predict on test FASTA (mLS-GKM)
│        ├── process_bigbed.py              BigBed -> FASTA + matched negatives
│        ├── Process_ENCODE_bigbed.job      SLURM array job for process_bigbed.py
│        ├── run_benchmarks.sh              Submit the speed/memory benchmark jobs
│        ├── Speed_EVAL_Predict_LS-GKM.job  Speed/memory for gkmpredict (LS-GKM)
│        ├── Speed_EVAL_Predict_mLS-GKM.job Speed/memory for gkmpredict (mLS-GKM)
│        ├── Speed_EVAL_Explain_LS-GKM.job  Speed/memory for gkmexplain (LS-GKM)
│        ├── Speed_EVAL_Explain_mLS-GKM.job Speed/memory for gkmexplain (mLS-GKM)
│        ├── Train_LS-GKM.job               Train with original LS-GKM
│        └── Train_mLS-GKM.job              Train with mLS-GKM
└── multiclass/
     ├── regulatory_features/
     │   ├── evaluate_performance.R         Evaluate performance metrics/plots
     │   ├── interpret_explain.job          Create PWM/ICM from gkmexplain output
     │   ├── make_FASTAs.R                  Build FASTA files
     │   ├── make_explain.job               Run gkmexplain jobs
     │   ├── plot_meme.R                    Plot MEME motifs from svmw_emalign_k11 output
     │   ├── predict.job                    Run gkmpredict
     │   ├── svmw_emalign_k11.job           Recover motifs with svmw_emalign (k=11)
     │   └── train.job                      Train multi-class model
     ├── regulatory_features_CpG_split/
     │   ├── evaluate_performance.R         Evaluate performance metrics/plots
     │   ├── interpret_explain.job          Create PWM/ICM from gkmexplain output
     │   ├── make_FASTAs.R                  Build FASTA files, splitting promoters by CpG
     │   ├── make_explain.job               Run gkmexplain jobs
     │   ├── plot_CpG.R                     Plot promoter GC content vs CpG O/E ratio
     │   ├── plot_meme.R                    Plot MEME motifs from svmw_emalign_k11 output
     │   ├── predict.job                    Run gkmpredict
     │   ├── svmw_emalign_k11.job           Recover motifs with svmw_emalign (k=11)
     │   └── train.job                      Train multi-class model
     ├── regulatory_features_imbalance/
     │   ├── ...                            Same files as regulatory_features/, except:
     │   ├── evaluate_performance.R         Compare unweighted and weighted (-wb) runs
     │   └── train.job                      Train multi-class model with -wb
     ├── synthetic/
     │   ├── create_synth.py                Generate synthetic sequences
     │   ├── evaluate_performance.R         Evaluate performance metrics/plots
     │   ├── interpret_explain.job          Create PWM/ICM from gkmexplain output
     │   ├── make_explain.job               Run gkmexplain jobs
     │   ├── plot_meme.R                    Plot MEME motifs
     │   ├── predict.job                    Run gkmpredict
     │   ├── svmw_emalign_k11.job           Recover motifs with svmw_emalign (k=11)
     │   └── train.job                      Train multi-class model
     └── synthetic_imbalance/
         ├── create_synth.py                Generate sequences at several class ratios
         ├── evaluate_performance.R         Evaluate every run and summarise
         ├── predict.job                    Run gkmpredict for one run
         ├── submit_runs.sh                 Submit train/predict jobs for every scenario
         └── train.job                      Train one scenario, with or without -wb

```



## 1. ENCODE ChIP-seq benchmark (Fig. 1A, B, C, D; Fig. S15)

This reproduces the 333-dataset equivalence comparison and the threading/memory benchmarks on `H1hescCtcf`.

### 1a. Download and prepare the reference genome
Download the `hg19` reference genome from UCSC:

```sh
cd SPEEDUP/ENCODE_DATA
wget https://hgdownload.soe.ucsc.edu/goldenPath/hg19/bigZips/hg19.fa.gz
gunzip hg19.fa.gz
```

### 1b. Download and process the ENCODE peak files

The original LS-GKM paper used ENCODE ChIP-seq peak files with at least 5,000 peaks. We use the same source:

```
https://ftp.ebi.ac.uk/pub/databases/ensembl/encode/integration_data_jan2011/byDataType/peaks/jan2011/spp/optimal/hub/
```

To download and filter:

```sh
rsync -Lav rsync://ftp.ebi.ac.uk/pub/databases/ensembl/encode/integration_data_jan2011/byDataType/peaks/jan2011/spp/optimal/hub/ ./bigbed/
python filter_bigbed.py
```
This yields `bigbed_counts.tsv`, listing the number of peaks in every file, and `bigbed_list.tsv`, listing the 333 retained datasets (≥ 5,000 peaks).

To convert each bigBed to a positives FASTA + matched negatives FASTA (GC-content and repeat-fraction matched, regions > 1 kb removed for direct comparability with Lee 2016):

```sh
sbatch Process_ENCODE_bigbed.job
```

The output is one positives and one matched-negatives FASTA per dataset under `FASTAs/<DATASET_NAME>`. Chromosomes 1 and 2 are held out as the test set; all other chromosomes are used for training.


### 1c. Train with original LS-GKM and with mLS-GKM

```sh
sbatch Train_LS-GKM.job
sbatch Train_mLS-GKM.job
```

Both job scripts use the gkmrbf kernel (`-t 3`) with the LS-GKM-recommended hyperparameters:

```
-t 3 -c 10 -g 2 -m 4000 -T 4
```

producing one model per dataset under `Models/LS-GKM_Models` and `Models/mLS-GKM_Models` respectively.

### 1d. Predict on the test set and evaluate metrics

```sh
sbatch Predict_LS-GKM.job
sbatch Predict_mLS-GKM.job
```

This produces an `all_predictions.txt` file per dataset under `Predictions/LS-GKM_Models/<DATASET_NAME>` and `Predictions/mLS-GKM_Models/<DATASET_NAME>` respectively, holding the scores of the chromosome 1–2 positives and negatives combined.

Then compute ROC AUC, PR AUC, and MCC for each dataset and plot the comparisons:

Either run the R script:

```sh
Rscript evalute_metrics.R
```
Or run the R script interactively within RStudio. The required packages are:

```R
dplyr
readr
tibble
pROC
ggplot2
```

The metrics for each dataset are written to `Predictions/metrics_summary/`, where `summary_roc_auc.csv` is used for Fig. 1A.

### 1e. Speed and memory benchmarks (Fig. 1B, C, D; Fig. S15)

It is best to run these benchmarks in a controlled environment with minimal background load. We used a compute node with 2x AMD EPYC 7543 and a job reservation to ensure exclusive access. 

Use the `run_benchmarks.sh` wrapper to submit all four scripts the desired number of times. Multiple repeats give a more robust estimate of the median and interquartile range. The outputs are subdivided into `Speed_EVAL/Predict_LS-GKM/THREADS_<N>/RPT_<M>/` etc...

```sh
# from examples/SPEEDUP/ENCODE_DATA/
./run_benchmarks.sh -n 5                 # 5 repeats, exclusive nodes (publication runs)
./run_benchmarks.sh -n 1 --no-exclusive  # quick test runs; share nodes to run many at once
```

The wrapper loops `RPT` from 1 to `-n` and submits every script for each repeat. For the multithreaded scripts it submits one job per thread count, with `--cpus-per-task` set equal to that thread count. The thread sweeps (which used to be SLURM `--array` lists) are defined near the top of `run_benchmarks.sh`.

`--exclusive` is the default and reserves whole nodes, which is best for obtaining reliable benchmarking results. Pass `--no-exclusive` while testing will mean that each job only reserves as many CPUs as it uses, so many low-thread jobs can share a node and run concurrently (timings in this mode are not publication-representative). Defaults for `-n` and exclusivity can also be edited at the top of the wrapper.

For the most consistent timings, pin every job to the same machine and/or a dedicated reservation via the `EXTRA_ARGS` variable near the top of `run_benchmarks.sh` (empty by default). It is passed to every `sbatch` call, e.g.:

```sh
EXTRA_ARGS="--nodelist=node01 --reservation=my_benchmark_res"
```

- The Predict and Explain jobs for mLS-GKM use 1,2,4,8,16,32,64,128 threads used for per sequence parallelism
- The Predict job for LS-GKM uses 1,4,16 threads, used for kernel computations
- The Explain job for LS-GKM uses 1 thread only, as the original implementation does not support multi-threading.

In all cases wall-clock time and peak resident memory are recorded via `psrecord`, creating a `resource_usage.png` plot for each run, as well as a `resource_usage.csv` that will be used for the final summary plots.

To plot:

```sh
Rscript plot_resource_comparison.R
```

Or run the R script interactively within RStudio. The required packages are:

```R
dplyr
ggplot2
readr
stringr
purrr
tidyr
forcats
```
This will create `Speed_EVAL/plots/` with the resource comparison plots for both prediction and explanation, along with `run_level_summary.csv`, which is used for Fig. 1B, C, D and for the gkmpredict peak memory plot in Fig. S15.

## 2. Multi-class regulatory-feature classification (Fig. 1E)

This reproduces the 3-class Ensembl Regulatory Build experiment (Enhancer / Promoter / CTCF Binding Site).

### 2a. Extract Ensembl regulatory features

Download and process the Ensembl Regulatory Build GFF3 file to produce FASTA files for each class:

```sh
cd multiclass/regulatory_features
wget https://ftp.ensembl.org/pub/release-115/regulation/homo_sapiens/GRCh38/annotation/Homo_sapiens.GRCh38.regulatory_features.v115.gff3.gz
gunzip Homo_sapiens.GRCh38.regulatory_features.v115.gff3.gz
Rscript make_FASTAs.R
```
Alternatively the R Script can be run interactively in RStudio. The required packages are:

```R
Biostrings
GenomicRanges
rtracklayer
BSgenome.Hsapiens.UCSC.hg38
```

For each class (enhancer, promoter, CTCF_binding_site) this produces, in `FASTAs/`:
- <CLASS>_FULL.fa - The full FASTA file from that class
- <CLASS>_test.fa - The test FASTA file from that class (held out chr1 and chr2)
- <CLASS>_train.fa - The training FASTA file from that class (`FULL` - `TEST`)

Additionally there is a `combined_test.fa` which is a concatenation of all `_test.fa` files

### 2b. Train the 3-class probability-calibrated model

NOTE - this job will take a significant amount of time to complete, as such a pre-trained model is provided at `multiclass/regulatory_features/enhancer_vs_promoter_vs_CTCF.t3.model.txt`, and so the training step can be skipped if desired.

```sh
sbatch train.job
```

The job runs:

```sh
../../../bin/gkmtrain \
    -P \
    -T 16 \
    -m 248000 \
    -t 3 -c 10 -g 2 \
    -C ./enhancer_vs_promoter_vs_CTCF.t3 \
    ./FASTAs/enhancer_train.fa \
    ./FASTAs/promoter_train.fa \
    ./FASTAs/CTCF_binding_site_train.fa \
    ./enhancer_vs_promoter_vs_CTCF.t3
```

The job submits 10 copies of itself, with an array limit of 1 to ensure that only one runs at a time. This is so that if a job gets killed/times out it will automatically resume from the last completed checkpoint. After training has successfully completed all pending jobs are cancelled.

### 2c. Generate non-redundant 11mers

```sh
python ../../../scripts/nrkmers.py 11 FASTAs/kmers_11.fa
```

### 2d. Score the test set + kmers and produce Fig. 1E

```sh
sbatch predict.job
```

This scores `FASTAs/combined_test.fa` in both `-D` and `-P` modes (`predictions_D/` and `predictions_P/`), along with the 11-mers from 2c (`motifs_D/` and `motifs_P/`, used in 3d).

The `evaluate_performance.R` script can then be used to compute the ROC AUC, PR AUC, and MCC metrics for each class.

```sh
Rscript evaluate_performance.R
```

Alternatively the R Script can be run interactively in RStudio. The required packages are:

```R
dplyr
readr
stringr
tidyr
ggplot2
glue
pROC
tibble
scales
patchwork
```


## 3. Motif recovery (Fig. 1F; Figs. S1–S3)

This reproduces the FOS::JUN motif recovery on the Ensembl 3-class dataset, along with the CTCF binding site, Downstream Core Element (DCE) and CCAAT box motifs in Figs. S1–S3.


### 3a. Prepare shuffled background sequences

The TF-MoDISco workflow requires dinucleotide-preserved shuffled background sequences. This can be done with the `make_dnshuff_fasta.py` script:

```sh
cd multiclass/regulatory_features
conda activate mLS-GKM
python ../../../scripts/make_dnshuff_fasta.py \
    --in-fasta FASTAs/combined_test.fa \
    --out-dir FASTAs/ \
    --classes enhancer,promoter,CTCF_binding_site
```
### 3b. Run gkmexplain

```sh
sbatch make_explain.job
```
This will run `gkmexplain` on the shuffled datasets, as well as the original combined test set, with the `-m 1` option to get the hypothetical importance scores needed for TF-MoDISco. 

### 3c. Run TF-MoDISco

The TF-MoDISco workflow follows the original gkmexplain notebooks ([kundajelab/gkmexplain](https://github.com/kundajelab/gkmexplain)) with adaptations to handle the multi-class output format of mLS-GKM gkmexplain.


To run TF-MoDISco with the default parameters:

```sh
sbatch interpret_explain.job
```

The FOS::JUN motif will be in `multiclass/regulatory_features/gkmexplain/BASE_PARAMS/enhancer_vs_promoter_D/patterns/enhancer_0.png`

Similarly, the DCE (Fig. S2) and CCAAT box (Fig. S3) motifs are patterns 2 and 3 of the promoter vs enhancer comparison from the `-P` scores, in `multiclass/regulatory_features/gkmexplain/BASE_PARAMS/promoter_vs_enhancer_P/patterns/promoter_2.png` and `promoter_3.png` respectively.

### 3d. Recover motifs with svmw_emalign

```sh
sbatch svmw_emalign_k11.job
```

This takes the top 1%, 5% and 10% of kmers by importance score for each class, and aligns the kmers with an expectation-maximization algorithm to produce a MEME file. The resulting meme files can then be plotted with the `plot_meme.R` script:

```sh
Rscript plot_meme.R
```

Alternatively the R Script can be run interactively in RStudio. The required packages are:

```R
TFBSTools
universalmotif
glue
ggbio
ggpattern
ggplot2
GenomicRanges
regioneR
```

The CTCF binding site motif in Fig. S1 is `multiclass/regulatory_features/motifs_P/CTCF_binding_site_pos_1.meme`, recovered from the top 1% of 11-mers by their `-P` score for the CTCF_binding_site class.


## 4. Synthetic motif-recovery benchmark (Fig. S4)

A controlled benchmark with three implanted motifs.

### 4a. Generate the synthetic dataset

```sh
cd multiclass/synthetic
conda activate mLS-GKM
python create_synth.py
```

This generates three sets of sequences, each with 15,000 sequences containing 1–3 non-overlapping copies of:

- Motif A: `GTAAACA`   (simplified FOXK2; JASPAR MA1103.2)
- Motif B: `GGGGAGGGG` (simplified SP1;   JASPAR MA0079.5)
- Motif C: `CTTATCT`   (simplified GATA2; JASPAR MA0036.2)

Each FASTA is then split 70/30 into training and test sets.

Resulting in (in `FASTAs/`):

- A_train.fa
- B_train.fa
- C_train.fa
- combined_test.fa (the A, B and C test sequences)

### 4b. Generate non-redundant 11mers

```sh
python ../../../scripts/nrkmers.py 11 FASTAs/kmers_11.fa
```

### 4c. Train

```sh
sbatch train.job
```
This runs `gkmtrain -t 3 -c 10 -g 2 -P` on the three training files.

### 4d. Run predictions

```sh
sbatch predict.job
```

### 4e. Recover motifs with svmw_emalign

```sh
sbatch svmw_emalign_k11.job
```

This takes the top 1%, 5% and 10% of kmers by importance score for each class, and aligns the kmers with an expectation-maximization algorithm to produce a MEME file. The resulting meme files can then be plotted with the `plot_meme.R` script:

```sh
Rscript plot_meme.R
```

Alternatively the R Script can be run interactively in RStudio. The required packages are:

```R
TFBSTools
universalmotif
glue
ggbio
ggpattern
ggplot2
GenomicRanges
regioneR
```
### 4f. gkmexplain and TF-MoDISco

Motifs can also be recovered with the gkmexplain + TF-MoDISco workflow as described in section 3 for the Ensembl regulatory feature dataset. This is the workflow used for Fig. S4.

First the shuffled background FASTA files need to be generated:

```sh
python ../../../scripts/make_dnshuff_fasta.py \
    --in-fasta FASTAs/combined_test.fa \
    --out-dir FASTAs/ \
    --classes A,B,C
```

Next the gkmexplain steps need to be run:

```sh
sbatch make_explain.job
```

Then the TF-MoDISco workflow can be run with the default parameters:

```sh
sbatch interpret_explain.job
```

The three motifs in Fig. S4 are pattern 0 of the `AvsB_P`, `BvsC_D` and `CvsB_D` comparisons respectively, e.g. `multiclass/synthetic/gkmexplain/BASE_PARAMS/AvsB_P/patterns/A_0.png` for Motif A.

## 5. Class imbalance (Figs. S5–S10)

This reproduces the class weighting analyses in Supplementary Methods S4. `gkmtrain` can scale the SVM-C penalty of each class with a list of weights (`-w w1,w2,...`), or set the weights from the class sizes with `-wb` (see the [main README](../README.md#training) for details).

### 5a. Ensembl Regulatory Build with class weighting (Figs. S5–S7)

This repeats the 3-class experiment from section 2 with class weighting. `multiclass/regulatory_features_imbalance` has the same files as `multiclass/regulatory_features`, and uses the same FASTA files, so these can be copied from section 2 (or rebuilt with steps 2a and 2c in this folder):

```sh
cd multiclass/regulatory_features_imbalance
cp -r ../regulatory_features/FASTAs .
```

NOTE - as in 2b, training will take a significant amount of time to complete, so a pre-trained model is provided at `multiclass/regulatory_features_imbalance/enhancer_vs_promoter_vs_CTCF.t3.model.txt`, and the training step can be skipped if desired.

```sh
sbatch train.job
```

The only difference from 2b is the `-wb` flag:

```sh
../../../bin/gkmtrain \
    -P \
    -T 16 \
    -m 248000 \
    -t 3 -c 10 -g 2 -wb \
    -C ./enhancer_vs_promoter_vs_CTCF.t3 \
    ./FASTAs/enhancer_train.fa \
    ./FASTAs/promoter_train.fa \
    ./FASTAs/CTCF_binding_site_train.fa \
    ./enhancer_vs_promoter_vs_CTCF.t3
```

Then score the test set and 11-mers as in 2d:

```sh
sbatch predict.job
```

In this folder `evaluate_performance.R` compares two runs: Run A, the unweighted model from section 2 (`../regulatory_features`), and Run B, the weighted model in this folder. The runs and their panel titles are set by `RUN_A_DIR`, `RUN_B_DIR`, `RUN_A_TITLE` and `RUN_B_TITLE` at the top of the script. The comparison tables and plots (`*_comparison.csv` and `*_comparison.png`) are written to `predictions_P/`.

```sh
Rscript evaluate_performance.R
```

Alternatively the R Script can be run interactively in RStudio. The required packages are the same as in 2d.

The gkmexplain, TF-MoDISco and svmw_emalign steps from section 3 can also be run in this folder in the same way.

### 5b. Synthetic class-imbalance benchmark (Figs. S8–S10)

This uses the three motifs from section 4 to test class weighting across a range of class imbalances.

```sh
cd multiclass/synthetic_imbalance
conda activate mLS-GKM
python create_synth.py
```

This writes the FASTA files for each scenario to `FASTAs/<SCENARIO>/` (`A_train.fa`, `B_train.fa`, `C_train.fa` and `combined_test.fa`), along with `FASTAs/scenarios.tsv`, which lists the number of training and test sequences of each class in each scenario. The scenarios are:

- `ratio_1_1_1` - balanced classes
- `ratio_<A>_<B>_<C>` - class ratios of 1:10:100 and 1:10:1000, in all six orderings (e.g. `ratio_10_1_1000`)
- `regulatory_EPC` - the enhancer:promoter:CTCF ratio of the Ensembl Regulatory Build (A = enhancer, B = promoter, C = CTCF)
- `regulatory_EPC_exact` - the exact class sizes of the Ensembl Regulatory Build (201,787 / 29,770 / 75,103 training and 44,616 / 6,213 / 15,788 test sequences)

Apart from `regulatory_EPC_exact`, the smallest class in each scenario has 500 training sequences, which can be changed with `--min-train`. Each test set keeps the class proportions of its training set, except in the two `regulatory_EPC` scenarios, which use the proportions of the chromosome 1–2 test set.

Next, train and score every scenario, with and without class weighting:

```sh
./submit_runs.sh train
./submit_runs.sh predict    # once training has finished
```

`submit_runs.sh` submits `train.job` (or `predict.job`) once for each scenario and weighting mode, `none` (no class weights) or `wb` (`gkmtrain -wb`), giving 30 runs, each written to `runs/<SCENARIO>__<MODE>/`. All models are trained with `-t 3 -c 10 -g 2 -P`, and `predict.job` scores each run's own test set with both `-D` and `-P`. As in 2b, each training job is an array of 10 tasks that run one at a time, so that a job that is killed resumes from its last checkpoint.

Scenarios can be given as arguments to submit only those (e.g. `./submit_runs.sh train ratio_10_1_1000`), and extra `sbatch` arguments can be passed with the `EXTRA_ARGS` variable, e.g. `EXTRA_ARGS="--partition=your_partition_name" ./submit_runs.sh train`. Training runs with more than 100,000 sequences are given 92 GB of memory and an 88,000 MB kernel cache.

Finally, evaluate every run:

```sh
Rscript evaluate_performance.R
```

This evaluates each run on its own test set, writing the results to `runs/<SCENARIO>__<MODE>/eval/`, and compares all of the runs in `summary/`. The `summary/per_class_metrics.csv` file is used for Figs. S8–S10.

Alternatively the R Script can be run interactively in RStudio. The required packages are:

```R
dplyr
readr
stringr
tidyr
ggplot2
glue
pROC
tibble
scales
patchwork
```

## 6. CpG-high vs CpG-low promoters (Figs. S11–S14)

This reproduces the 4-class experiment in Supplementary Methods S5, in which the Ensembl promoter class is split into CpG-high (`HCpG_Promoter`) and CpG-low (`LCpG_Promoter`) promoters.

### 6a. Choose the CpG cut-offs (Fig. S11)

Copy the GFF3 file from section 2 (or download it as in 2a), then plot the CpG content of each class:

```sh
cd multiclass/regulatory_features_CpG_split
cp ../regulatory_features/Homo_sapiens.GRCh38.regulatory_features.v115.gff3 .
Rscript plot_CpG.R
```

`plot_CpG.R` calculates the GC content and the CpG observed to expected (O/E) ratio of every promoter, enhancer and CTCF binding site, using the formula of Gardiner-Garden and Frommer (1987), `O/E = (n_CpG × L) / (n_C × n_G)`, and saves its plots as PNG files in `CpG_Plots/`. The last of these, `GC_vs_OE_scatter_promoters.png`, plots promoter GC content against CpG O/E, with the cut-offs set by `SPLIT_GC` (55%) and `SPLIT_OE` (0.5) drawn as dotted lines.

Alternatively the R Script can be run interactively in RStudio. The required packages are:

```R
Biostrings
GenomicRanges
rtracklayer
BSgenome.Hsapiens.UCSC.hg38
dplyr
ggplot2
```

### 6b. Build the 4-class FASTA files

```sh
Rscript make_FASTAs.R
python ../../../scripts/nrkmers.py 11 FASTAs/kmers_11.fa
```

Promoters with a CpG O/E ≥ 0.5 and a GC content ≥ 55% are labelled `HCpG_Promoter`, and all other promoters `LCpG_Promoter`. The cut-offs are set by `SPLIT_OE` and `SPLIT_GC` in the `PROMOTER CpG SPLIT` section of `make_FASTAs.R`, and should match those in `plot_CpG.R`. As in 2a, this produces `<CLASS>_FULL.fa`, `<CLASS>_test.fa` and `<CLASS>_train.fa` in `FASTAs/` for each class (enhancer, HCpG_Promoter, LCpG_Promoter, CTCF_binding_site), along with `combined_test.fa`. The required R packages are the same as in 2a.

### 6c. Train, predict and evaluate (Figs. S12, S13)

NOTE - as in 2b, training will take a significant amount of time to complete, so a pre-trained model is provided at `multiclass/regulatory_features_CpG_split/enhancer_vs_HCpGProm_vs_LCpGProm_vs_CTCF.t3.model.txt`, and the training step can be skipped if desired.

```sh
sbatch train.job
```

The job runs:

```sh
../../../bin/gkmtrain \
    -P \
    -T 16 \
    -m 248000 \
    -t 3 -c 10 -g 2 \
    -C ./enhancer_vs_HCpGProm_vs_LCpGProm_vs_CTCF.t3 \
    ./FASTAs/enhancer_train.fa \
    ./FASTAs/HCpG_Promoter_train.fa \
    ./FASTAs/LCpG_Promoter_train.fa \
    ./FASTAs/CTCF_binding_site_train.fa \
    ./enhancer_vs_HCpGProm_vs_LCpGProm_vs_CTCF.t3
```

Then score the test set and 11-mers, and evaluate the model, as in 2d:

```sh
sbatch predict.job
Rscript evaluate_performance.R
```

### 6d. Motif recovery (Fig. S14)

Motifs are recovered with gkmexplain and TF-MoDISco as in section 3, using the four classes:

```sh
conda activate mLS-GKM
python ../../../scripts/make_dnshuff_fasta.py \
    --in-fasta FASTAs/combined_test.fa \
    --out-dir FASTAs/ \
    --classes enhancer,HCpG_Promoter,LCpG_Promoter,CTCF_binding_site
sbatch make_explain.job
sbatch interpret_explain.job
```

With four classes, the `-P` output of gkmexplain has one block of scores per class (4), whereas the `-D` output has one per pair of classes (6). `interpret_explain.job` therefore passes `--explain-type` to `explain_script.py`, so that with `-P` scores a pair of classes is analysed as the difference between their two blocks. TF-MoDISco is run 24 times: each class against each of the other three, from both the `-D` and `-P` scores.

The motifs in Fig. S14 (CCAAT box, DCE, NRF1 and CREM) are patterns 1, 2, 4 and 5 of the CpG-low promoter vs enhancer comparison from the `-P` scores, in `multiclass/regulatory_features_CpG_split/gkmexplain/BASE_PARAMS/LCpGProm_vs_enhancer_P/patterns/` (`LCpG_Promoter_1.png` etc.).

The svmw_emalign motifs can also be recovered and plotted as in 3d:

```sh
sbatch svmw_emalign_k11.job
Rscript plot_meme.R
```

## 7. Generating Figures Used in the Application Note

The R scripts `figure1_panel.R` and `supplemental_figures.R` can be used to generate the panels for the main figure and the supplemental figures respectively. These scripts assume that all the necessary data (predictions, resource usage, performance metrics) have already been generated by running the previous steps.

```sh
Rscript figure1_panel.R
Rscript supplemental_figures.R
```

`figure1_panel.R` writes `figure1_panel.pdf` and `figure1_panel.png`, and `supplemental_figures.R` writes a PDF and a PNG of each supplemental figure to `supplemental_figures/` (e.g. `S01_ctcf_motif.pdf`). The figures are made from the outputs of:

- Fig. 1A - section 1d (`SPEEDUP/ENCODE_DATA/Predictions/metrics_summary/summary_roc_auc.csv`)
- Fig. 1B, C, D and Fig. S15 - section 1e (`SPEEDUP/ENCODE_DATA/Speed_EVAL/plots/run_level_summary.csv`)
- Fig. 1E - section 2
- Fig. 1F and Figs. S1–S3 - section 3
- Fig. S4 - section 4
- Figs. S5–S10 - section 5
- Figs. S11–S14 - section 6

Alternatively the R Scripts can be run interactively in RStudio. The required packages are:

```R
# figure1_panel.R
ggplot2
dplyr
tidyr
readr
pROC
patchwork
stringr
scales
TFBSTools
universalmotif

# supplemental_figures.R
ggplot2
dplyr
readr
stringr
patchwork
universalmotif
scales
pROC
Biostrings
```


## Contact

If you have problems reproducing any of the analyses, please open an issue on the GitHub repository, or email  (howardkj1 AT cardiff DOT ac DOT uk)
