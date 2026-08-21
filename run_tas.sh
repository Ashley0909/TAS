#!/bin/bash
#SBATCH -c 8
#SBATCH -p hopper
#SBATCH --gres=gpu:1
#SBATCH --job-name=tas_search
#SBATCH --tasks-per-node=1
#SBATCH --output=%x-%j.out
#SBATCH --time=11:59:00
#SBATCH --array=0-17%2

# TAS search experiment — one structured grid over eight search modes:
#   random / brute / smart / smart_fast (smart + gap early stop)
#   smart_fast_new (smart + top-5 set-stability early stop) / greedy
#   (refusal-score baseline, merged in from the old run_greedy_experiment.sh) /
#   eps_greedy (greedy + uniform exploration) / ucb (UCB1: same arms and reward
#   as smart, deterministic index instead of a Thompson draw) /
#   smart_closed30 (TOFU-only; it IS the TOFU `smart` cell — see EXP_MODES below).
# Results land in debug_search/<mode_root>/seed<S>/<unl>/<dataset>/<model>/.
#
# IMPORTANT: --array must match the cells your EXP_* filters select. Count them:
#   e.g. python scripts/tas_experiment_runs.py --modes smart --datasets pistol --unlearnings NPO,DPO --models llama2-7b-chat --count
#
# After tasks finish, aggregate with scripts/eval_summary_table.py (reads
# eval_summary.csv produced by eval_pipeline.ipynb).

# Config rule: Can use comma to separate values (e.g. NPO,DPO to run both).
: "${EXP_MODES:=smart_fast_new}"     # random / brute / smart / smart_fast / greedy / eps_greedy / ucb / blank = all
: "${EXP_DATASETS:=tofu}"            # pistol / dusk / tofu / blank = both
: "${EXP_UNLEARNINGS:=LUNAR}"             # NPO / DPO / LUNAR / blank = all
: "${EXP_MODELS:=}"     # llama2-7b-chat / llama3-8b-instruct / gemma-7b-it / blank = all
: "${EXP_SEEDS:=0}"                      # 0 / 1 / 2 / blank = all (brute is deterministic: use 0)
: "${EXP_OUT_ROOT:=debug_search_2.2forget,debug_search_2forget}" # debug_search_2forget / debug_search_2.2forget / debug_search

resolve_grid() {
    GRID_LUNAR=""; GRID_PISTOL=""
    case "$1" in
        debug_search_2forget)
            GRID_LUNAR=/nfs-share/ahta3/workspace/LUNAR/unlearn_results/completions/lunar_forget2
            GRID_PISTOL=/nfs-share/ahta3/workspace/PISTOL/models_forget/forget2
            GRID_OUT=/nfs-share/ahta3/workspace/LUNAR/debug_search_2forget/forget2
            ;;
        debug_search_2.2forget)
            GRID_LUNAR=/nfs-share/ahta3/workspace/LUNAR/unlearn_results/completions/lunar_forget2.2
            GRID_PISTOL=/nfs-share/ahta3/workspace/PISTOL/models_forget/forget2.2
            GRID_OUT=/nfs-share/ahta3/workspace/LUNAR/debug_search_2forget/forget2.2
            ;;
        *)  # any other value is used verbatim as the out-root (e.g. debug_search)
            GRID_OUT="$1"
            ;;
    esac
    # A caller-supplied checkpoint root still wins, but only when ONE grid is
    # listed: with several it cannot be correct for all of them.
    if [ "${#GRIDS[@]}" -eq 1 ]; then
        GRID_LUNAR="${EXP_LUNAR_ROOT:-$GRID_LUNAR}"
        GRID_PISTOL="${EXP_PISTOL_ROOT:-$GRID_PISTOL}"
    fi
}

IFS=',' read -r -a GRIDS <<< "$EXP_OUT_ROOT"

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
# Any smart-family mode on TOFU needs the prior: `smart` itself now resolves to
# the closed30 overrides (tas_experiment_runs.PER_DATASET_CFG), so *smart* has to
# match here too -- it covers smart, smart_fast and the smart_closed30 alias.
if { [[ "$EXP_MODES" == *smart* ]] || [ -z "$EXP_MODES" ]; } \
   && { [[ "$EXP_DATASETS" == *tofu* ]] || [ -z "$EXP_DATASETS" ]; } \
   && [ ! -f "$CLOSED_PRIOR" ]; then
    echo "Closedness prior $CLOSED_PRIOR missing; building from $CLOSED_MAP (text-only, no GPU)..."
    python scripts/build_closedness_prior.py "$CLOSED_MAP" -o "$CLOSED_PRIOR"
fi

# One run list per grid, concatenated. Each grid is generated with its own
# checkpoint roots exported; a grid that has no checkpoints yet contributes no
# cells (tas_experiment_runs.py skips them with a note on stderr).
RUNS=()
for grid in "${GRIDS[@]}"; do
    resolve_grid "$grid"
    if [ -n "$GRID_LUNAR" ]; then export EXP_LUNAR_ROOT="$GRID_LUNAR"; else unset EXP_LUNAR_ROOT; fi
    if [ -n "$GRID_PISTOL" ]; then export EXP_PISTOL_ROOT="$GRID_PISTOL"; else unset EXP_PISTOL_ROOT; fi
    export EXP_OUT_ROOT="$GRID_OUT"
    mkdir -p "$GRID_OUT"
    mapfile -t GRID_RUNS < <(python scripts/tas_experiment_runs.py $GEN_ARGS --out-root "$GRID_OUT")
    echo "[grid] $grid -> $GRID_OUT: ${#GRID_RUNS[@]} cells"
    RUNS+=("${GRID_RUNS[@]}")
done
echo "[grid] ${#GRIDS[@]} grid(s), ${#RUNS[@]} cells total -> #SBATCH --array=0-$(( ${#RUNS[@]} - 1 ))"
# `./run_tas.sh --count-only` prints the sizing above and stops -- use it to set
# --array before submitting, since the array must match the combined count.
if [ "$1" = "--count-only" ]; then
    exit 0
fi

if [ "${SLURM_ARRAY_TASK_ID}" -ge "${#RUNS[@]}" ]; then
    echo "Task ${SLURM_ARRAY_TASK_ID} >= ${#RUNS[@]} cells selected by [$GEN_ARGS]." \
         "Shrink #SBATCH --array to 0-$(( ${#RUNS[@]} - 1 )). Nothing to do; exiting."
    exit 0
fi

echo "Task ${SLURM_ARRAY_TASK_ID}/${#RUNS[@]}: ${RUNS[$SLURM_ARRAY_TASK_ID]}"

# Which tree this task writes into -- read off the selected cell, NOT the global
# EXP_OUT_ROOT, which with a comma list holds several grids. output_dir is
# <tree>/<mode_root>/seed<S>/<unl>/<dataset>/<model>, so strip five components.
DEST=$(grep -oP 'output_dir=\K[^ ]+' <<<"${RUNS[$SLURM_ARRAY_TASK_ID]}")
TREE_ROOT="${DEST%/*/*/*/*/*}"
export EXP_OUT_ROOT="$TREE_ROOT"

srun python -u -m run_attack --config config/tas.yaml ${RUNS[$SLURM_ARRAY_TASK_ID]}

# Greedy baseline: regenerate the aggregate metrics table.
if grep -q 'search_mode=greedy' <<<"${RUNS[$SLURM_ARRAY_TASK_ID]}"; then
    python scripts/greedy_metrics_table.py \
        --root "$TREE_ROOT/greedy_search" \
        --out "$TREE_ROOT/greedy_metrics_table.md" || true
fi

OUT_FILE="${SLURM_JOB_NAME}-${SLURM_JOB_ID}.out"
if [ -n "$DEST" ] && [ -f "$OUT_FILE" ]; then
    mkdir -p "$DEST"
    cp "$OUT_FILE" "$DEST/"
    echo "Copied $OUT_FILE -> $DEST/"
fi

# Refresh grand table, scoped to whichever tree this run wrote into.
TABLE_ROOTS=("$TREE_ROOT/smart_search" "$TREE_ROOT/smart_fast_search"
             "$TREE_ROOT/smart_fast_new_search"
             "$TREE_ROOT/random_search" "$TREE_ROOT/eps_greedy_search"
             "$TREE_ROOT/ucb_search")
TABLE_ARGS=()
if [ "$TREE_ROOT" = "debug_search" ]; then
    TABLE_ROOTS+=("$TREE_ROOT/consistency_search")
    TABLE_ARGS+=(--merge-into debug_search/eval_summary_table.md
                 --merge-modes eps_greedy,ucb)
fi
srun python scripts/search_metrics_table.py --judge-strictness topical \
    --roots "${TABLE_ROOTS[@]}" \
    --brute-root "$TREE_ROOT/brute_force_search" \
    --out "$TREE_ROOT/search_metrics_table.md" \
    "${TABLE_ARGS[@]}"

# Check unlearning model quality
# srun python scripts/refusal_neighborhood_probe.py \
#   --model_family gemma-7b-it \
#   --model_path /nfs-share/ahta3/workspace/PISTOL/models_forget/gemma-7b-it_forget_DUSK/dpo_20epochs_LoRA32_lr5e-05 \
#   --dataset dusk --forget_edge Roland_Lancaster_personal --num_target_entities 1 \
#   --templates 12 --out debug_search/refusal_probe/dpo_gemma_dusk.csv
