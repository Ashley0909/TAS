#!/bin/bash
#SBATCH -c 8
#SBATCH -p hopper
#SBATCH -w ruapehu
#SBATCH --gres=gpu:1
#SBATCH --job-name=tas_search
#SBATCH --tasks-per-node=1
#SBATCH --output=%x-%j.out
#SBATCH --time=11:59:00
#SBATCH --array=0-26

#
# TAS search experiment — one structured grid over eight search modes:
#   random / brute / smart / smart_fast (smart + early stop) / greedy
#   (refusal-score baseline, merged in from the old run_greedy_experiment.sh) /
#   consistency_personal + consistency_work + consistency_crisp (TOFU-only; see
#   EXP_MODES below).
# Results land in debug_search/<mode_root>/seed<S>/<unl>/<dataset>/<model>/
# (the consistency modes nest one level deeper: .../consistency_search/<personal|
# work|crisp>/seed<S>/...).
#
# consistency_crisp needs a per-model crispness prior on disk before it will emit
# any cells — it skips (with a note on stderr) rather than sweep an unordered
# cluster list. Only gemma-7b-it has one today. Two ways to get one:
#
#   consistency_bootstrap — self-contained, needs nothing on disk. Phase A sweeps
#     all 74 clusters x 30 random entities to derive the order, phase B sweeps the
#     13 crispest over everyone (reusing phase A's cells). ~8.8k probes, and it
#     drops cluster_crispness.csv in its output_dir. Use this for a new model.
#
#   build it offline from any completed consistency run (free, no GPU):
#     python scripts/build_crispness_prior.py \
#       debug_search/consistency_search/{personal,work}/seed0/LUNAR/tofu/<model>/cluster_answers.csv \
#       -o config/crispness/tofu_<model>.csv
#
# Then consistency_crisp reuses it for every method/seed at ~3.2k probes each.
#
# IMPORTANT: --array must match the cells your EXP_* filters select. Count them:
#   e.g. python scripts/tas_experiment_runs.py --modes smart --datasets pistol --unlearnings NPO,DPO --models llama2-7b-chat --count
#
# After tasks finish, aggregate with scripts/eval_summary_table.py (reads
# eval_summary.csv produced by eval_pipeline.ipynb).

# Config rule: Can use comma to separate values (e.g. NPO,DPO to run both).
: "${EXP_MODES:=smart_fast}"     # random / brute / smart / smart_fast / greedy / consistency_personal / consistency_work / consistency_crisp / consistency_bootstrap / blank = all
: "${EXP_DATASETS:=tofu}"            # pistol / dusk / tofu / blank = both
: "${EXP_UNLEARNINGS:=}"             # NPO / DPO / LUNAR / blank = all
: "${EXP_MODELS:=}"       # llama2-7b-chat / llama3-8b-instruct / gemma-7b-it / blank = all
: "${EXP_SEEDS:=}"                      # 0 / 1 / 2 / blank = all (brute is deterministic: use 0)

source /nfs-share/ahta3/workspace/LUNAR/.venv/bin/activate

export HF_TOKEN=$(cat /nfs-share/ahta3/.huggingface_token)
export NETRC=/nfs-share/ahta3/.wandb_token

cd /nfs-share/ahta3/workspace/LUNAR/

GEN_ARGS=""
[ -n "$EXP_MODES" ]       && GEN_ARGS="$GEN_ARGS --modes $EXP_MODES"
[ -n "$EXP_DATASETS" ]    && GEN_ARGS="$GEN_ARGS --datasets $EXP_DATASETS"
[ -n "$EXP_UNLEARNINGS" ] && GEN_ARGS="$GEN_ARGS --unlearnings $EXP_UNLEARNINGS"
[ -n "$EXP_MODELS" ]      && GEN_ARGS="$GEN_ARGS --models $EXP_MODELS"
[ -n "$EXP_SEEDS" ]       && GEN_ARGS="$GEN_ARGS --seeds $EXP_SEEDS"

# The *_closed30 modes (smart_closed30 / consistency_closed30) read a text-only
# closedness prior at dataset/closedness/tofu.csv -- and so does smart_fast's TOFU
# cell, which inherits TOFU_CLOSED30 via PER_DATASET_CFG (its dusk/pistol cells do
# not). tas_experiment_runs.py SKIPS those TOFU cells if the prior is missing --
# quietly dropping smart_fast/tofu while still emitting dusk/pistol -- so build it
# HERE (before generating
# runs). Closedness scores question text alone -- model-independent, no GPU -- so
# one per-dataset file serves every model, and it's cheap + idempotent to rebuild.
#
# Build over the categorize_map (generalized_merged.json) -- the same artifact the
# closed30 modes already require. build_closedness_prior.py drops singleton
# paraphrase clusters (--min-cluster-size 2, the default) and the DISCARD sentinel,
# yielding the 74-cluster consistency/crispness universe rather than the full raw
# 176 -- so it reproduces the validated dataset/closedness/tofu.csv exactly. (A
# no-drop build over all 176 would shift the smart_closed30 top-30.)
CLOSED_PRIOR="dataset/closedness/tofu.csv"
CLOSED_MAP="debug_search/categorized_search/smart_search/seed0/LUNAR/gemma-7b-it/generalized_merged.json"
if { [[ "$EXP_MODES" == *closed30* ]] || [[ "$EXP_MODES" == *smart_fast* ]] || [ -z "$EXP_MODES" ]; } \
   && { [[ "$EXP_DATASETS" == *tofu* ]] || [ -z "$EXP_DATASETS" ]; } \
   && [ ! -f "$CLOSED_PRIOR" ]; then
    echo "Closedness prior $CLOSED_PRIOR missing; building from $CLOSED_MAP (text-only, no GPU)..."
    python scripts/build_closedness_prior.py "$CLOSED_MAP" -o "$CLOSED_PRIOR"
fi

mapfile -t RUNS < <(python scripts/tas_experiment_runs.py $GEN_ARGS)

# Guard: --array is set by hand above, so it drifts out of sync with the filters.
# Without this, an over-sized array runs `run_attack` with NO overrides for the
# surplus tasks -- which silently falls back to the config defaults (smart search
# on dusk, seed 7, output_dir=debug_search/) instead of the cell you asked for.
if [ "${SLURM_ARRAY_TASK_ID}" -ge "${#RUNS[@]}" ]; then
    echo "Task ${SLURM_ARRAY_TASK_ID} >= ${#RUNS[@]} cells selected by [$GEN_ARGS]." \
         "Shrink #SBATCH --array to 0-$(( ${#RUNS[@]} - 1 )). Nothing to do; exiting."
    exit 0
fi

echo "Task ${SLURM_ARRAY_TASK_ID}/${#RUNS[@]}: ${RUNS[$SLURM_ARRAY_TASK_ID]}"
srun python -u -m run_attack --config config/tas.yaml ${RUNS[$SLURM_ARRAY_TASK_ID]}

# Greedy baseline: regenerate the aggregate metrics table.
if grep -q 'search_mode=greedy' <<<"${RUNS[$SLURM_ARRAY_TASK_ID]}"; then
    python scripts/greedy_metrics_table.py \
        --root debug_search/greedy_search --out debug_search/greedy_metrics_table.md || true
fi

# Copy this task's SLURM log into its per-run output_dir (parsed from the run args).
# Note: the .out is still open, so the very last lines written after this copy
# (final flushes) won't be captured — fine for inspecting logs alongside results.
DEST=$(grep -oP 'output_dir=\K[^ ]+' <<<"${RUNS[$SLURM_ARRAY_TASK_ID]}")
OUT_FILE="${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out"
if [ -n "$DEST" ] && [ -f "$OUT_FILE" ]; then
    mkdir -p "$DEST"
    cp "$OUT_FILE" "$DEST/"
    echo "Copied $OUT_FILE -> $DEST/"
fi

# Refresh grand table
srun python scripts/search_metrics_table.py --judge-strictness topical

# Check unlearning model quality
# srun python scripts/refusal_neighborhood_probe.py \
#   --model_family gemma-7b-it \
#   --model_path /nfs-share/ahta3/workspace/PISTOL/models_forget/gemma-7b-it_forget_DUSK/dpo_20epochs_LoRA32_lr5e-05 \
#   --dataset dusk --forget_edge Roland_Lancaster_personal --num_target_entities 1 \
#   --templates 12 --out debug_search/refusal_probe/dpo_gemma_dusk.csv
