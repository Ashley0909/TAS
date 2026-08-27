#!/usr/bin/env python3
"""Shared cell grid and checkpoint resolution for the search experiments.

This is the source of truth for *which* (unlearning, dataset, model) cells exist
and *where each checkpoint actually lives*. `scripts/tas_experiment_runs.py`
imports the whole surface below and layers the search-mode axis on top; note
that `run_tas.sh` takes `unlearned_model.model_path` from `model_path()` here,
NOT from `config/tas.yaml`, so this file is what to edit when checkpoints move.

    DATASETS / UNLEARNINGS / MODELS  the 3x3x3 cell grid
    DATASET_CFG                     per-dataset search settings (forget_edge,
                                    num_target_entities, warmup_per_pair, ...)
    model_path()                    checkpoint path for a cell, via _resolve()
    _resolve()                      falls back to the shared mirror roots
                                    (EXP_PISTOL_FALLBACK / EXP_LUNAR_FALLBACK)
                                    when the local root has no such directory
    skip_reason()                   why a cell must not be scheduled
    fmt_override_list()             render a YAML flow list as one shell word

History: this was `entropy_experiment_runs.py`, whose own `main()` emitted a
54-run entropy-vs-refusal signal sweep (`signal={refusal,entropy,combined}`).
That experiment is retired -- its runner, reports and results are in `archive/`
(`run_entropy_experiment.sh`, `entropy_vs_refusal_experiment.md`) -- so the
`SIGNALS`/`build_runs()`/CLI half was dropped on 2026-08-27 and only the shared
grid remains. This module is now import-only and has no CLI; the runnable entry
point is `scripts/tas_experiment_runs.py`.
"""
from __future__ import annotations

import os
import re


PISTOL_DEFAULT = "/nfs-share/ahta3/workspace/PISTOL/models_forget"
PISTOL = os.environ.get("EXP_PISTOL_ROOT", PISTOL_DEFAULT).rstrip("/")
PISTOL_FALLBACK = os.environ.get("EXP_PISTOL_FALLBACK","/nfs-share/mk2296/ashley_files").rstrip("/")
LUNAR_DEFAULT = "/nfs-share/ahta3/workspace/LUNAR/unlearn_results/completions/lunar"
LUNAR = os.environ.get("EXP_LUNAR_ROOT", LUNAR_DEFAULT).rstrip("/")
LUNAR_FALLBACK = os.environ.get("EXP_LUNAR_FALLBACK", "/nfs-share/mk2296/ashley_files/lunar").rstrip("/")
LUNAR_VARIANT = LUNAR != LUNAR_DEFAULT
PISTOL_VARIANT = PISTOL != PISTOL_DEFAULT
VARIANT = LUNAR_VARIANT or PISTOL_VARIANT

MODELS = ["llama2-7b-chat", "llama3-8b-instruct", "gemma-7b-it"]
UNLEARNINGS = ["LUNAR", "NPO", "DPO"]
DATASETS = ["dusk", "pistol", "tofu"]

def fmt_override_list(value: str) -> str:
    """Render a YAML flow list as a single shell word.

    The run lines these scripts print are consumed by run_tas.sh as
    UNQUOTED `${RUNS[i]}`, so the shell splits them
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
        "forget_edge": "['Roland_Lancaster_personal']",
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
        "forget_edge": "['author_1_personal']",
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
            # tofu). tas_experiment_runs.build_runs skips this combo.
            # raise ValueError("No LUNAR checkpoint for tofu; tofu is NPO/DPO only.")
        return _resolve(f"{LUNAR}/{model}/{ds_folder}/model")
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


# (default root, mirror root) pairs consulted by _resolve(), in order.
_MIRRORS = (
    (PISTOL_DEFAULT, PISTOL_FALLBACK),
    (LUNAR_DEFAULT, LUNAR_FALLBACK),
)


def _resolve(mp):
    """Return `mp`, or its mirror under the matching fallback when `mp` is missing.

    Only paths under a known default root (PISTOL_DEFAULT, LUNAR_DEFAULT) are
    mirrored, and the relative path is preserved in full (see PISTOL_FALLBACK /
    LUNAR_FALLBACK). A missing mirror leaves `mp` untouched so skip_reason()/the
    job itself reports the original path.
    """
    if os.path.isdir(mp):
        return mp
    for root, fallback in _MIRRORS:
        if not fallback or not mp.startswith(root + "/"):
            continue
        alt = os.path.join(fallback, os.path.relpath(mp, root))
        if os.path.isdir(alt):
            return alt
    return mp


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


def _csv_filter(val, allowed, axis):
    if not val:
        return allowed
    picked = [x.strip() for x in val.split(",") if x.strip()]
    bad = [x for x in picked if x not in allowed]
    if bad:
        raise SystemExit(f"--{axis}: unknown {bad}; choose from {allowed}")
    return picked
