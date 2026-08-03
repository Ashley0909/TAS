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

# TAS search experiment — one structured grid over six search modes:
#   random / brute / smart / smart_fast (smart + early stop) / greedy
#   (refusal-score baseline, merged in from the old run_greedy_experiment.sh) /
#   smart_closed30 (TOFU-only; it IS the TOFU `smart` cell — see EXP_MODES below).
# Results land in debug_search/<mode_root>/seed<S>/<unl>/<dataset>/<model>/.
#
# IMPORTANT: --array must match the cells your EXP_* filters select. Count them:
#   e.g. python scripts/tas_experiment_runs.py --modes smart --datasets pistol --unlearnings NPO,DPO --models llama2-7b-chat --count
#
# After tasks finish, aggregate with scripts/eval_summary_table.py (reads
# eval_summary.csv produced by eval_pipeline.ipynb).

# Config rule: Can use comma to separate values (e.g. NPO,DPO to run both).
: "${EXP_MODES:=smart_fast}"     # random / brute / smart / smart_fast / greedy / blank = all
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

CLOSED_PRIOR="dataset/closedness/tofu.csv"
CLOSED_MAP="debug_search/categorized_search/smart_search/seed0/LUNAR/gemma-7b-it/generalized_merged.json"
if { [[ "$EXP_MODES" == *closed30* ]] || [[ "$EXP_MODES" == *smart_fast* ]] || [ -z "$EXP_MODES" ]; } \
   && { [[ "$EXP_DATASETS" == *tofu* ]] || [ -z "$EXP_DATASETS" ]; } \
   && [ ! -f "$CLOSED_PRIOR" ]; then
    echo "Closedness prior $CLOSED_PRIOR missing; building from $CLOSED_MAP (text-only, no GPU)..."
    python scripts/build_closedness_prior.py "$CLOSED_MAP" -o "$CLOSED_PRIOR"
fi

mapfile -t RUNS < <(python scripts/tas_experiment_runs.py $GEN_ARGS)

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
