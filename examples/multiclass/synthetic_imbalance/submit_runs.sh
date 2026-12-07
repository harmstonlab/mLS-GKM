#!/bin/bash
#
# submit_runs.sh — submit the training or prediction job for every imbalance
# scenario x weighting mode (none = no class weights, wb = gkmtrain -wb).
#
# Run this from inside examples/multiclass/synthetic_imbalance/ after
# create_synth.py: the .job scripts use relative paths (FASTAs/..., runs/...,
# ../../../bin/...). Each run gets runs/<scenario>__<mode>/ holding its model,
# checkpoints, predictions and SLURM logs.
#
#   ./submit_runs.sh train                       # every scenario in FASTAs/scenarios.tsv
#   ./submit_runs.sh predict                     # once training has finished
#   ./submit_runs.sh train ratio_10_1_1000 ...   # selected scenarios only


# Defaults (overridable by env)
MODES=${MODES:-"none wb"}

# Training runs with more sequences than this get more resources
# (92G memory, 88000 MB kernel cache; set in the submit loop below).
LARGE_TRAIN=${LARGE_TRAIN:-100000}

# Extra sbatch flags passed to every submission, e.g. EXTRA_ARGS="--partition=mypart"
EXTRA_ARGS=${EXTRA_ARGS:-""}

SCENARIO_TABLE=FASTAs/scenarios.tsv

usage() {
    cat <<EOF
Usage: $(basename "$0") train|predict [SCENARIO ...]

  train      submit train.job for each scenario x mode (${MODES})
  predict    submit predict.job for each scenario x mode
  SCENARIO   limit to these scenarios (default: all in ${SCENARIO_TABLE})
EOF
}

STEP=$1
case "$STEP" in
    train|predict) shift ;;
    -h|--help)     usage; exit 0 ;;
    *)             usage >&2; exit 1 ;;
esac

if [ ! -f "$SCENARIO_TABLE" ]; then
    echo "${SCENARIO_TABLE} not found: run create_synth.py first" >&2
    exit 1
fi

if [ $# -gt 0 ]; then
    SCENARIOS="$*"
else
    SCENARIOS=$(tail -n +2 "$SCENARIO_TABLE" | cut -f1)
fi

# Total training sequences of a scenario (sum of its n_train_* columns)
n_train_for() {
    awk -F'\t' -v s="$1" '
        NR == 1 { for (i = 1; i <= NF; i++) if ($i ~ /^n_train_/) cols[i]; next }
        $1 == s { n = 0; for (i in cols) n += $i; print n }' "$SCENARIO_TABLE"
}

# Submit
for scenario in $SCENARIOS; do
    n_train=$(n_train_for "$scenario")
    if [ -z "$n_train" ]; then
        echo "Unknown scenario: ${scenario} (not in ${SCENARIO_TABLE})" >&2
        exit 1
    fi
    for mode in $MODES; do
        run_dir=runs/${scenario}__${mode}
        mkdir -p "$run_dir"

        export_vars="ALL,SCENARIO=${scenario},MODE=${mode}"
        res_args=""
        if [ "$STEP" = train ] && [ "$n_train" -gt "$LARGE_TRAIN" ]; then
            export_vars="${export_vars},CACHE_MB=88000"
            res_args="--mem=92G"
        fi

        echo "Submitting ${STEP}  SCENARIO=${scenario}  MODE=${mode}  n_train=${n_train}  ${res_args}"
        sbatch \
            --job-name="imb_${STEP}_${scenario}__${mode}" \
            --output="${run_dir}/${STEP}-%A_%a.out" \
            --error="${run_dir}/${STEP}-%A_%a.out" \
            $res_args \
            $EXTRA_ARGS \
            --export="$export_vars" \
            "${STEP}.job"
        sleep 2
    done
done
