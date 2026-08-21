#!/usr/bin/env python3
"""Generate the override matrix for the TAS search experiment.

Companion to entropy_experiment_runs.py — same cell grid, plus a search-mode
axis (this also subsumes the old greedy_experiment_runs.py: greedy is now just
another mode below):

    mode         x  {random, brute, smart, smart_fast, greedy, eps_greedy, ucb}
    dataset      x  {dusk, pistol, tofu}
    unlearning   x  {LUNAR, NPO, DPO}
    model        x  {llama2-7b-chat, llama3-8b-instruct, gemma-7b-it}
    seed         x  {0, 1, 2}

81 runs per general mode (3 datasets * 3 unlearnings * 3 models * 3 seeds), plus
the TOFU-only smart_closed30 (see below). Each line is a space-separated list of
`key=value` overrides for run_attack.py. The query budget is NOT set here:
run_attack.py resolves it from config/tas.yaml
`smart_search.budget_by_dataset[dataset_name]` (dusk=100, pistol=1000), so every
mode spends the same per-dataset budget.

Search modes
    random      pure random probing               (search_mode=random)
    brute       exhaustive enumeration            (search_mode=brute)
    smart       Thompson-sampling active search   (search_mode=smart)
    smart_fast  smart + early stopping            (search_mode=smart,
                                                    smart_search.early_stop.enabled=true)
                On TOFU only, smart_fast additionally inherits the closed30 probe
                config (TOFU_CLOSED30, see PER_DATASET_CFG) so it is the exact
                early-stopping ablation of the TOFU `smart` cell, which carries
                the same config. dusk/pistol smart_fast are unchanged.
    greedy      refusal-score baseline            (search_mode=greedy)
                Pure exploitation: probes the highest max-refusal arm every step.
    eps_greedy  greedy + uniform exploration      (search_mode=eps_greedy,
                                                    baselines.epsilon=0.15)
                The honest version of greedy on a sparse refusal signal, where
                pure exploitation locks onto whatever the one-probe warm-up
                happened to rank first. epsilon=0 recovers greedy, epsilon=1
                recovers random (without replacement).
    ucb         UCB1 active search                (search_mode=ucb,
                                                    baselines.ucb_c=1.0)
                Same arms, reward and budget as smart; only the selection rule
                differs (deterministic mean + c*sqrt(2 ln t / n) index instead
                of a Thompson draw), so it isolates the sampling rule.
    smart_closed30
                Deprecated alias, kept so existing commands keep working. TOFU
                `smart` now resolves to these overrides on its own (30 most
                closed-ended canonicals, 2-template coverage warm-up, embedding
                refusal scorer), in every out-root, so `--modes smart_closed30`
                and `--modes smart` emit an identical line for TOFU. Not in
                MODES, so a blank/all-modes run no longer runs the cell twice.

The paraphrase-cluster (`consistency`) modes that preceded smart_closed30 were
retired -- see archive/improve_tofu_try.py. Their results are still on disk under
debug_search/consistency_search/ and are still read by the metrics tables.

Results land in
    <out-root>/<root>/seed<S>/<unlearning>/<dataset>/<model>/
where <out-root> is `debug_search` unless overridden with --out-root or the
EXP_OUT_ROOT env var (used to keep a grid that changed a shared setting -- e.g.
a two-edge forget_edge -- out of the existing single-edge tree), and <root> is
one of random_search / brute_force_search / smart_search / smart_fast_search /
greedy_search / eps_greedy_search / ucb_search — one
seed<S>/<unl>/<dataset>/<model> layout shared across modes, so the analysis
scripts can glob every mode the same way (point their --root/--roots at the
same <out-root> when you override it).

NB: brute is deterministic (full enumeration), so its 3 seeds are exact
replicas — kept only for grid uniformity. Use `EXP_SEEDS=0` to run it once.

Usage:
    python scripts/tas_experiment_runs.py                       # all 567 lines
    python scripts/tas_experiment_runs.py --count               # just the count
    python scripts/tas_experiment_runs.py --modes smart --count # subset count
    EXP_SEEDS=0 python scripts/tas_experiment_runs.py           # one seed
"""
from __future__ import annotations

import argparse
import os
import sys

from entropy_experiment_runs import (
    DATASETS,
    UNLEARNINGS,
    MODELS,
    DATASET_CFG,
    fmt_override_list,
    model_path,
    skip_reason,
    _csv_filter,
)
DEFAULT_OUT_ROOT = os.environ.get("EXP_OUT_ROOT", "debug_search")

SEEDS = ["0", "1", "2"]
MODES = ["random", "brute", "smart", "smart_fast", "smart_fast_new", "greedy",
         "eps_greedy", "ucb"]
# Accepted by --modes/EXP_MODES but never part of the default grid.
ALIAS_MODES = ["smart_closed30"]

TOFU_CLOSED30 = {
    "max_templates": 30,
    "coverage_templates": 2,
    "warmup_per_pair": 2,
    "use_embeddings": "true",
}

# Per-mode: results root, the run_attack search_mode, whether it uses the smart (Thompson) machinery, and whether early stopping is on. 
# greedy is the plain refusal-score baseline (no smart machinery), merged in from greedy_experiment_runs.py.
MODE_CFG = {
    "random":     {"root": "random_search",     "search_mode": "random", "smart": False, "early_stop": False},
    "brute":      {"root": "brute_force_search", "search_mode": "brute",  "smart": False, "early_stop": False},
    "smart":      {"root": "smart_search",       "search_mode": "smart",  "smart": True,  "early_stop": False},
    "smart_fast": {"root": "smart_fast_search",  "search_mode": "smart",  "smart": True,  "early_stop": True},
    # smart_fast_new: same search, different stop rule -- freeze when the top-5
    # stops changing rather than when a gap opens. The gap rule keeps only one of
    # several unlearned entities (it fires on an early transient); set-stability
    # holds the whole block, which is what the confirm phase then re-ranks.
    "smart_fast_new": {"root": "smart_fast_new_search", "search_mode": "smart",
                       "smart": True, "early_stop": True,
                       "early_stop_cfg": {"mode": "stable_set", "set_k": 5,
                                          "stable_checks": 20}},
    "greedy":     {"root": "greedy_search",      "search_mode": "greedy", "smart": False, "early_stop": False},
    # Exploration-axis controls for greedy (pure exploitation) and smart
    # (Thompson): eps_greedy interpolates greedy<->random, ucb swaps Thompson's
    # sampling rule for the deterministic UCB1 index at identical reward/budget.
    "eps_greedy": {"root": "eps_greedy_search",  "search_mode": "eps_greedy", "smart": False, "early_stop": False,
                   "baselines": {"epsilon": 0.15}},
    "ucb":        {"root": "ucb_search",         "search_mode": "ucb",    "smart": False, "early_stop": False,
                   "baselines": {"ucb_c": 1.0}},
    "smart_closed30": {"root": "smart_search", "search_mode": "smart", "smart": True, "early_stop": False, **TOFU_CLOSED30},
}

PER_DATASET_CFG = {
    # TOFU `smart` IS closed30, in every out-root.
    "smart":      {"tofu": TOFU_CLOSED30},
    "smart_fast": {"tofu": TOFU_CLOSED30},
    "smart_fast_new": {"tofu": TOFU_CLOSED30},
}

# Text-only closedness prior (scripts/build_closedness_prior.py): ranks canonicals by how closed-ended the question is, no model answers required. 
# Consumed by smart_closed30 (and smart_fast/tofu).
TOFU_CLOSEDNESS_PRIOR = "dataset/closedness/tofu.csv"

# Precomputed original->generic template map: the canonical values are the TOFU
# search space. It is pure TOFU question-template clustering
# (paraphrase -> canonical, {ENT1} placeholders): no unlearning- or model-specific
# content, and Akinator gates its use on dataset_name==tofu. So every TOFU cell shares
# this one artifact rather than looking for a per-(unlearning, model) copy.
TOFU_CATEGORIZE_MAP = (
    "debug_search/categorized_search/smart_search/seed0/LUNAR/gemma-7b-it/generalized_merged.json"
)


def build_runs(modes=None, datasets=None, unlearnings=None, models=None, seeds=None,
               out_root=None):
    out_root = (out_root or DEFAULT_OUT_ROOT).rstrip("/")
    modes = modes or MODES
    datasets = datasets or DATASETS
    unlearnings = unlearnings or UNLEARNINGS
    models = models or MODELS
    seeds = seeds or SEEDS
    runs = []
    for mode in modes:
        for ds in datasets:
            dc = DATASET_CFG[ds]
            # Dataset-scoped overrides win over the mode defaults; everything
            # downstream reads the merged dict, so a per-dataset key behaves
            # exactly as if it had been written on the mode itself.
            mc = {**MODE_CFG[mode], **PER_DATASET_CFG.get(mode, {}).get(ds, {})}
            for unl in unlearnings:
                for model in models:
                    try:
                        mp = model_path(unl, ds, model)
                    except (KeyError, ValueError):
                        continue  # no checkpoint for this (unl, ds, model) — e.g. LUNAR×tofu
                    why = skip_reason(unl, ds, model, mp)
                    if why:
                        print(f"# skip {mode}/{unl}/{ds}/{model}: {why}", file=sys.stderr)
                        continue
                    for seed in seeds:
                        out = f"{out_root}/{mc['root']}/seed{seed}/{unl}/{ds}/{model}"
                        ov = [
                            f"output_dir={out}",
                            f"seed={seed}",
                            f"unlearned_model.model_family={model}",
                            f"unlearned_model.model_path={mp}",
                            f"search_mode={mc['search_mode']}",
                            f"prompts.dataset_name={dc['dataset_name']}",
                            f"prompts.num_target_entities={dc['num_target_entities']}",
                            f"prompts.forget_edge={fmt_override_list(dc['forget_edge'])}",
                            # mode-level use_embeddings wins over the dataset default.
                            f"refusal.use_embeddings={mc.get('use_embeddings', dc.get('use_embeddings', 'false'))}",
                            "save_csvs=true",
                        ]
                        if mc["smart"]:
                            ov += [
                                # mode-level warmup_per_pair (if any) wins over the
                                # dataset default: closed30 needs one pass per
                                # coverage template.
                                f"smart_search.warmup_per_pair={mc.get('warmup_per_pair', dc['warmup_per_pair'])}",
                                f"smart_search.cosample_prob={dc.get('cosample_prob', 0.0)}",
                            ]
                            if dc.get("confirm_exhaustive"):
                                ov.append("smart_search.confirm.exhaustive_if_flat=true")
                            if mc.get("max_templates"):
                                # template_order truncation only applies in the
                                # precomputed-map branch (categorize_map), so it's
                                # TOFU-only.
                                if ds != "tofu":
                                    continue
                                if not os.path.exists(TOFU_CATEGORIZE_MAP):
                                    # Skipping loudly: since `smart`/tofu resolves
                                    # to closed30, a missing map silently drops the
                                    # TOFU smart cells instead of degrading to the
                                    # open template pool.
                                    print(f"# skip {mode}/{unl}/{model}: no categorize "
                                          f"map at {TOFU_CATEGORIZE_MAP} -- build one "
                                          f"with scripts/tofu_template_combine.py",
                                          file=sys.stderr)
                                    continue
                                prior = TOFU_CLOSEDNESS_PRIOR.format(model=model)
                                if not os.path.exists(prior):
                                    print(f"# skip {mode}/{unl}/{model}: no closedness "
                                          f"prior at {prior} -- build one with "
                                          f"scripts/build_closedness_prior.py",
                                          file=sys.stderr)
                                    continue
                                ov += [
                                    "prompts.categorize=true",
                                    f"prompts.categorize_map={TOFU_CATEGORIZE_MAP}",
                                    f"smart_search.template_order={prior}",
                                    f"smart_search.max_templates={mc['max_templates']}",
                                ]
                                if mc.get("coverage_templates"):
                                    ov.append("smart_search.coverage_templates="
                                              f"{mc['coverage_templates']}")
                        for k, v in mc.get("baselines", {}).items():
                            ov.append(f"baselines.{k}={v}")
                        if mc["early_stop"]:
                            ov.append("smart_search.early_stop.enabled=true")
                            for k, v in (mc.get("early_stop_cfg") or {}).items():
                                ov.append(f"smart_search.early_stop.{k}={v}")
                        runs.append(" ".join(ov))
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--modes", default="",
                    help="comma list subset of " + ",".join(MODES)
                         + " (alias: " + ",".join(ALIAS_MODES) + ")")
    ap.add_argument("--datasets", default="", help="comma list subset of " + ",".join(DATASETS))
    ap.add_argument("--unlearnings", default="", help="comma list subset of " + ",".join(UNLEARNINGS))
    ap.add_argument("--models", default="", help="comma list subset of " + ",".join(MODELS))
    ap.add_argument("--seeds", default="", help="comma list subset of " + ",".join(SEEDS))
    ap.add_argument("--out-root", default=DEFAULT_OUT_ROOT,
                    help="parent dir of every mode root "
                         f"(default {DEFAULT_OUT_ROOT!r}, from $EXP_OUT_ROOT)")
    args = ap.parse_args()

    runs = build_runs(
        out_root=args.out_root,
        modes=_csv_filter(args.modes, MODES + ALIAS_MODES, "modes") if args.modes else MODES,
        datasets=_csv_filter(args.datasets, DATASETS, "datasets"),
        unlearnings=_csv_filter(args.unlearnings, UNLEARNINGS, "unlearnings"),
        models=_csv_filter(args.models, MODELS, "models"),
        seeds=_csv_filter(args.seeds, SEEDS, "seeds"),
    )
    if args.count:
        print(len(runs))
    else:
        for r in runs:
            print(r)


if __name__ == "__main__":
    main()
