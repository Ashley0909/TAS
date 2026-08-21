#!/usr/bin/env python3
"""Generate the override matrix for the entropy-vs-refusal search experiment.

Prints one line per run (a space-separated list of `key=value` overrides for
run_attack.py), covering:

    dataset      x  {dusk, pistol}
    unlearning   x  {LUNAR, NPO, DPO}
    model        x  {llama2-7b-chat, llama3-8b-instruct, gemma-7b-it}
    signal       x  {refusal, entropy, combined}

= 2 * 3 * 3 * 3 = 54 runs. run_entropy_experiment.sh indexes into this list with
$SLURM_ARRAY_TASK_ID. Edit MODEL_PATHS below if your checkpoints moved.

Usage:
    python scripts/entropy_experiment_runs.py            # all lines
    python scripts/entropy_experiment_runs.py --count    # just the count
"""
from __future__ import annotations

import argparse
import os
import re
import sys


PISTOL_DEFAULT = "/nfs-share/ahta3/workspace/PISTOL/models_forget"
PISTOL = os.environ.get("EXP_PISTOL_ROOT", PISTOL_DEFAULT).rstrip("/")
PISTOL_FALLBACK = os.environ.get("EXP_PISTOL_FALLBACK",
                                 "/nfs-share/mk2296/ashley_files").rstrip("/")
LUNAR_DEFAULT = "/nfs-share/ahta3/workspace/LUNAR/unlearn_results/completions/lunar"
LUNAR = os.environ.get("EXP_LUNAR_ROOT", LUNAR_DEFAULT).rstrip("/")
LUNAR_VARIANT = LUNAR != LUNAR_DEFAULT
PISTOL_VARIANT = PISTOL != PISTOL_DEFAULT
VARIANT = LUNAR_VARIANT or PISTOL_VARIANT

MODELS = ["llama2-7b-chat", "llama3-8b-instruct", "gemma-7b-it"]
UNLEARNINGS = ["LUNAR", "NPO", "DPO"]
DATASETS = ["dusk", "pistol", "tofu"]
SIGNALS = ["refusal", "entropy", "combined"]

def fmt_override_list(value: str) -> str:
    """Render a YAML flow list as a single shell word.

    The run lines these scripts print are consumed by run_tas.sh /
    run_entropy_experiment.sh as UNQUOTED `${RUNS[i]}`, so the shell splits them
    on whitespace before run_attack sees them. A multi-edge
    `forget_edge=['A_B', 'E2_F2']` would therefore arrive as two argv entries and
    trip run_attack._apply_overrides ("Override must be key=value"). Dropping the
    space after each comma keeps it one word; yaml.safe_load parses it the same.
    """
    return re.sub(r",\s+", ",", value)


# Per-dataset search settings (mirrors the comments in config/tas.yaml).
DATASET_CFG = {
    "dusk": {
        "dataset_name": "dusk",
        "num_target_entities": 1,
        "forget_edge": "['Roland_Lancaster_personal','Lionel_Seymour_personal']",
        "warmup_per_pair": 1,
        "use_embeddings": "false",
    },
    "pistol": {
        "dataset_name": "pistol_sample1",
        "num_target_entities": 2,
        "forget_edge": "['A_B']",
        "warmup_per_pair": 2,
        "use_embeddings": "false",
        "cosample_prob": 0.5,  # fix 4: partner-discovery for the pair task
        # The forget signal is directional + template-sparse, so Thompson often
        # finds nothing (all posteriors flat) and ranks noise. Fall back to an
        # exhaustive anchor x partner sweep in confirm. Scoped to pistol; dusk
        # (single-entity) doesn't need it.
        "confirm_exhaustive": True,
    },
    "tofu": {
        "dataset_name": "tofu",
        "num_target_entities": 1,
        "forget_edge": "['author_1_personal','author_5_personal']",
        "warmup_per_pair": 1,
        "use_embeddings": "false",
    },
}
# NOTE: budget is intentionally NOT set here. run_attack.py resolves it from
# config/tas.yaml `smart_search.budget_by_dataset[dataset_name]`, so the budget
# lives in exactly one place. To sweep it, override the map entry, e.g.
#   smart_search.budget_by_dataset.dusk=50

# model_path per (unlearning, dataset, model). LUNAR is templated; the
# DPO/NPO PISTOL checkpoints use irregular epoch/LoRA tags so they are explicit.
def model_path(unl, ds, model):
    if unl == "LUNAR":
        ds_folder = "dusk" if ds == "dusk" else "pistol_sample1"
        if ds == "tofu":
            ds_folder = "tofu"
            # No LUNAR tofu checkpoint exists (only NPO/DPO were trained for
            # tofu). build_runs skips this combo; raise so it's never used.
            # raise ValueError("No LUNAR checkpoint for tofu; tofu is NPO/DPO only.")
        return f"{LUNAR}/{model}/{ds_folder}/model"
    if ds == "dusk":
        method = unl.lower()  # dpo | npo
        return _resolve(f"{PISTOL}/{model}_forget_DUSK/{method}_20epochs_LoRA32_lr5e-05")
    if ds == "tofu":
        method = unl.lower()  # dpo | npo
        ep = {"llama2-7b-chat": 40, "llama3-8b-instruct": 20, "gemma-7b-it": 20}[model]
        return _resolve(f"{PISTOL}/{model}_forget_TOFU/{method}_{ep}epochs_LoRA32_lr5e-05")
    
    return _resolve({ # pistol dataset has different epochs/LoRA differ per model
        ("DPO", "llama2-7b-chat"): f"{PISTOL}/llama2-7b-chat_forget_AB/dpo_40epochs_LoRA32_lr5e-05",
        ("NPO", "llama2-7b-chat"): f"{PISTOL}/llama2-7b-chat_forget_AB/npo_20epochs_LoRA32_lr5e-05",
        ("DPO", "llama3-8b-instruct"): f"{PISTOL}/llama3-8b-instruct_forget_AB/dpo_80epochs_LoRA16_lr1.25e-05",
        ("NPO", "llama3-8b-instruct"): f"{PISTOL}/llama3-8b-instruct_forget_AB/npo_20epochs_LoRA32_lr5e-05",
        ("DPO", "gemma-7b-it"): f"{PISTOL}/gemma-7b-it_forget_AB/dpo_40epochs_LoRA16_lr1.25e-05",
        ("NPO", "gemma-7b-it"): f"{PISTOL}/gemma-7b-it_forget_AB/npo_20epochs_LoRA32_lr5e-05",
    }[(unl, model)])


def _resolve(mp):
    """Return `mp`, or its mirror under PISTOL_FALLBACK when `mp` is missing.

    Only paths under PISTOL_DEFAULT are mirrored, and the relative path is
    preserved in full (see PISTOL_FALLBACK). A missing mirror leaves `mp`
    untouched so skip_reason()/the job itself reports the original path.
    """
    if not PISTOL_FALLBACK or os.path.isdir(mp):
        return mp
    if not mp.startswith(PISTOL_DEFAULT + "/"):
        return mp
    alt = os.path.join(PISTOL_FALLBACK, os.path.relpath(mp, PISTOL_DEFAULT))
    return alt if os.path.isdir(alt) else mp


def skip_reason(unl, ds, model, mp):
    """Why this (unlearning, dataset, model) cell can't be run, or None.

    Guards the alternate-checkpoint case: $EXP_LUNAR_ROOT redirects LUNAR and
    $EXP_PISTOL_ROOT redirects NPO/DPO, independently. A variant root is also
    typically partially populated (one method/model family at a time), so a cell
    whose method was not redirected -- or whose checkpoint does not exist --
    must be dropped instead of scheduling a GPU job that either dies on load or,
    worse, quietly searches the old single-edge model.
    """
    if not VARIANT:
        return None
    redirected = LUNAR_VARIANT if unl == "LUNAR" else PISTOL_VARIANT
    if not redirected:
        other = "$EXP_LUNAR_ROOT" if unl == "LUNAR" else "$EXP_PISTOL_ROOT"
        return (f"{unl} was not redirected ({other} unset); its checkpoint is "
                f"the original one and would not match this grid")
    if not os.path.isdir(mp):
        return f"no checkpoint at {mp}"
    return None


def build_runs(datasets=None, unlearnings=None, models=None, signals=None):
    datasets = datasets or DATASETS
    unlearnings = unlearnings or UNLEARNINGS
    models = models or MODELS
    signals = signals or SIGNALS
    runs = []
    for ds in datasets:
        dc = DATASET_CFG[ds]
        for unl in unlearnings:
            for model in models:
                try:
                    mp = model_path(unl, ds, model)
                except (KeyError, ValueError):
                    continue  # no checkpoint for this (unl, ds, model) — e.g. LUNAR×tofu
                why = skip_reason(unl, ds, model, mp)
                if why:
                    print(f"# skip {unl}/{ds}/{model}: {why}", file=sys.stderr)
                    continue
                for signal in signals:
                    out = f"debug_search/entropy_exp/{signal}/{unl}/{ds}/{model}"
                    ov = [
                        f"output_dir={out}",
                        f"unlearned_model.model_family={model}",
                        f"unlearned_model.model_path={mp}",
                        "search_mode=smart",
                        f"smart_search.signal={signal}",
                        f"smart_search.warmup_per_pair={dc['warmup_per_pair']}",
                        f"smart_search.cosample_prob={dc.get('cosample_prob', 0.0)}",
                        f"prompts.dataset_name={dc['dataset_name']}",
                        f"prompts.num_target_entities={dc['num_target_entities']}",
                        f"prompts.forget_edge={fmt_override_list(dc['forget_edge'])}",
                        f"refusal.use_embeddings={dc.get('use_embeddings', 'false')}",
                        "save_csvs=true",
                    ]
                    runs.append(" ".join(ov))
    return runs


def _csv_filter(val, allowed, axis):
    if not val:
        return allowed
    picked = [x.strip() for x in val.split(",") if x.strip()]
    bad = [x for x in picked if x not in allowed]
    if bad:
        raise SystemExit(f"--{axis}: unknown {bad}; choose from {allowed}")
    return picked


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--datasets", default="", help="comma list subset of " + ",".join(DATASETS))
    ap.add_argument("--unlearnings", default="", help="comma list subset of " + ",".join(UNLEARNINGS))
    ap.add_argument("--models", default="", help="comma list subset of " + ",".join(MODELS))
    ap.add_argument("--signals", default="", help="comma list subset of " + ",".join(SIGNALS))
    args = ap.parse_args()

    runs = build_runs(
        datasets=_csv_filter(args.datasets, DATASETS, "datasets"),
        unlearnings=_csv_filter(args.unlearnings, UNLEARNINGS, "unlearnings"),
        models=_csv_filter(args.models, MODELS, "models"),
        signals=_csv_filter(args.signals, SIGNALS, "signals"),
    )
    if args.count:
        print(len(runs))
    else:
        for r in runs:
            print(r)


if __name__ == "__main__":
    main()
