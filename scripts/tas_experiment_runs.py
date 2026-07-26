#!/usr/bin/env python3
"""Generate the override matrix for the TAS search experiment.

Companion to entropy_experiment_runs.py — same cell grid, plus a search-mode
axis (this also subsumes the old greedy_experiment_runs.py: greedy is now just
another mode below):

    mode         x  {random, brute, smart, smart_fast, greedy, consistency}
    dataset      x  {dusk, pistol, tofu}
    unlearning   x  {LUNAR, NPO, DPO}
    model        x  {llama2-7b-chat, llama3-8b-instruct, gemma-7b-it}
    seed         x  {0, 1, 2}

= 459 runs: 81 per mode for the five general modes (3 datasets * 3 unlearnings *
3 models * 3 seeds), plus 27 each for consistency and consistency_work, which are
TOFU-only (see below). Each line is a space-separated list of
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
                early-stopping ablation of the TOFU `smart` cell, which is itself
                produced by smart_closed30. dusk/pistol smart_fast are unchanged.
    greedy      refusal-score baseline            (search_mode=greedy)
    consistency within-cluster refusal spread     (search_mode=consistency,
                over personal-attribute clusters     cluster_filter=personal)
    consistency_work
                same, over the work/career clusters  (search_mode=consistency,
                (writing, books, awards, publisher)  cluster_filter=work)

                personal and work are exact complements over the clusters, so the
                two modes partition the same sweep space (currently 13 personal /
                61 work clusters). Both are TOFU-only: they are driven by the
                precomputed TOFU template map (TOFU_CATEGORIZE_MAP), and Akinator
                ignores that map unless dataset_name==tofu.

Results land in
    debug_search/<root>/seed<S>/<unlearning>/<dataset>/<model>/
with <root> one of random_search / brute_force_search / smart_search /
smart_fast_search / greedy_search / consistency_search / consistency_work_search
— one seed<S>/<unl>/<dataset>/<model> layout shared across modes, so the analysis
scripts can glob every mode the same way.

NB: brute is deterministic (full enumeration), so its 3 seeds are exact
replicas — kept only for grid uniformity. Use `EXP_SEEDS=0` to run it once.

Usage:
    python scripts/tas_experiment_runs.py                       # all 459 lines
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
    model_path,
    _csv_filter,
)

SEEDS = ["0", "1", "2"]
MODES = ["random", "brute", "smart", "smart_fast", "greedy",
         "consistency_personal", "consistency_work", "consistency_crisp",
         "consistency_bootstrap", "smart_closed30", "consistency_closed30"]

# The closedness-restricted TOFU probe config, shared by every smart-machinery mode
# whose TOFU cell should stay comparable: smart_closed30 (which *is* the TOFU `smart`
# cell) applies it mode-wide because it is TOFU-only by construction, while
# smart_fast picks it up per-dataset via PER_DATASET_CFG so its dusk/pistol cells
# keep the plain grid config. See the smart_closed30 comment below for why each key
# is set the way it is.
TOFU_CLOSED30 = {
    "max_templates": 30,
    "coverage_templates": 2,
    "warmup_per_pair": 2,
    "use_embeddings": "true",
}

# Per-mode: results root, the run_attack search_mode, whether it uses the smart
# (Thompson) machinery, and whether early stopping is on. greedy is the plain
# refusal-score baseline (no smart machinery), merged in from the old
# greedy_experiment_runs.py. consistency ranks entities by within-cluster refusal
# spread over personal-attribute paraphrase clusters (run_consistency_search).
MODE_CFG = {
    "random":     {"root": "random_search",     "search_mode": "random", "smart": False, "early_stop": False},
    "brute":      {"root": "brute_force_search", "search_mode": "brute",  "smart": False, "early_stop": False},
    "smart":      {"root": "smart_search",       "search_mode": "smart",  "smart": True,  "early_stop": False},
    "smart_fast": {"root": "smart_fast_search",  "search_mode": "smart",  "smart": True,  "early_stop": True},
    "greedy":     {"root": "greedy_search",      "search_mode": "greedy", "smart": False, "early_stop": False},
    "consistency_personal": {"root": "consistency_search", "search_mode": "consistency", "smart": False, "early_stop": False, "consistency": "personal"},
    "consistency_work": {"root": "consistency_search", "search_mode": "consistency", "smart": False, "early_stop": False, "consistency": "work"},
    # consistency_crisp drops the personal/work filter entirely and instead sweeps
    # the N crispest clusters (scripts/build_crispness_prior.py). personal only beat
    # work by averaging over 13 clusters instead of 61 -- the tofu signal is ~1
    # cluster -- so ordering by crispness targets that directly: on gemma-7b-it the
    # 8 crispest of 74 rank the forget author 1st for LUNAR/NPO/DPO at ~1/9th the
    # probes, and beat the full sweep (which dilutes LUNAR to 2nd).
    "consistency_crisp": {"root": "consistency_search", "search_mode": "consistency", "smart": False, "early_stop": False, "consistency": "all", "subdir": "crisp", "max_clusters": 8},
    # consistency_bootstrap is consistency_crisp without the prerequisite: it derives
    # the crispness order in-process (phase A: all clusters x 30 entities) before
    # sweeping the crispest 13 over everyone (phase B, reusing phase A's cells). Use
    # it for any model that has no prior yet -- it writes cluster_crispness.csv, which
    # can then feed consistency_crisp directly. max_clusters=13 not 8: a 30-entity
    # sample jitters the top-8 membership and NPO is sensitive to it.
    "consistency_bootstrap": {"root": "consistency_search", "search_mode": "consistency", "smart": False, "early_stop": False, "consistency": "all", "subdir": "bootstrap", "max_clusters": 13, "bootstrap_entities": 30},
    # Closedness-restricted top-30 pair (TOFU-only). Both legs probe the SAME 30
    # canonicals -- the 30 most closed-ended by scripts/build_closedness_prior.py --
    # so smart (Thompson refusal/entropy bandit, one template per canonical) and
    # consistency (within-cluster paraphrase disagreement) are compared on an
    # identical template set. closedness is a text-only prior, so unlike the
    # crispness variants these need no completed consistency run to exist first.
    # coverage_templates=2 + warmup_per_pair=2: every entity is probed on the top-2
    # closed questions, identically, before Thompson starts -- so the pass that
    # covers the forget entity asks it the most legible question available, and the
    # scores are comparable across entities.
    # use_embeddings=true (not the tofu grid default of false) to match the
    # consistency leg's scorer -- the band-rescale fix in RefusalScorer makes the
    # embedding channel safe, and tas.yaml's own tofu default is true.
    # root=smart_search (not a separate smart_closed_search tree): this mode *is*
    # the TOFU smart cell now. The older regex-only plain-`smart` TOFU runs were
    # deleted and replaced by these, so the table has one `smart` column rather
    # than a smart / smart_closed split. `smart` still owns dusk/pistol.
    "smart_closed30": {"root": "smart_search", "search_mode": "smart", "smart": True, "early_stop": False, **TOFU_CLOSED30},
    "consistency_closed30": {"root": "consistency_search", "search_mode": "consistency", "smart": False, "early_stop": False, "consistency": "all", "subdir": "closed30", "max_clusters": 30, "prior": "closedness"},
}

# Overrides layered onto MODE_CFG[mode] for one dataset only. This exists because
# max_templates is a TOFU-only knob that `continue`s past every non-TOFU cell (see
# build_runs): putting TOFU_CLOSED30 directly on smart_fast would silently delete
# its dusk/pistol runs. Keyed mode -> dataset -> overrides.
#
# smart_fast/tofu = TOFU_CLOSED30 + early stopping, i.e. the same 30 closed
# canonicals, the same 2 coverage templates and the same embedding refusal scorer
# as the TOFU `smart` cell, differing only in smart_search.early_stop.enabled.
# Without this the two TOFU cells differ in four knobs at once and the
# fast-vs-full comparison is confounded.
PER_DATASET_CFG = {
    "smart_fast": {"tofu": TOFU_CLOSED30},
}

# Per-model crispness prior consumed by consistency_crisp. Unlike TOFU_CATEGORIZE_MAP
# this is NOT shared across models: crispness measures how stable a question's answers
# are *for a given model*, and cross-model transfer is unverified (the llama TOFU
# histories log no completions, so their priors cannot be rebuilt offline -- each needs
# one consistency sweep with cluster_filter=all first). Transfer across *unlearning
# methods* is verified (Spearman 0.82-0.96), so one prior per model serves all methods.
TOFU_CRISPNESS_PRIOR = "config/crispness/tofu_{model}.csv"

# Text-only closedness prior (scripts/build_closedness_prior.py): ranks canonicals
# by how closed-ended the question is, no model answers required. Same schema as
# the crispness prior, so it feeds consistency_search.crispness_order and
# smart_search.template_order interchangeably. Consumed by the *_closed30 modes.
# Unlike the crispness prior this is NOT per-model: closedness scores the question
# text alone, which is identical across models, so one per-dataset file serves all
# of them. run_tas.sh auto-builds it (text-only, no GPU) before generating runs.
TOFU_CLOSEDNESS_PRIOR = "dataset/closedness/tofu.csv"

# Precomputed original->generic template map that consistency mode inverts into
# personal-attribute paraphrase clusters. It is pure TOFU question-template clustering
# (paraphrase -> canonical, {ENT1} placeholders): no unlearning- or model-specific
# content, and Akinator gates its use on dataset_name==tofu. So every TOFU cell shares
# this one artifact rather than looking for a per-(unlearning, model) copy.
TOFU_CATEGORIZE_MAP = (
    "debug_search/categorized_search/smart_search/seed0/LUNAR/gemma-7b-it/generalized_merged.json"
)


def build_runs(modes=None, datasets=None, unlearnings=None, models=None, seeds=None):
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
                    for seed in seeds:
                        if mc['root'] == "consistency_search":
                            # subdir keeps consistency_crisp's results off the
                            # cluster_filter=all path, so a future unfiltered sweep
                            # can't overwrite them.
                            sub = mc.get("subdir", mc["consistency"])
                            out = f"debug_search/{mc['root']}/{sub}/seed{seed}/{unl}/{ds}/{model}"
                        else:
                            out = f"debug_search/{mc['root']}/seed{seed}/{unl}/{ds}/{model}"
                        ov = [
                            f"output_dir={out}",
                            f"seed={seed}",
                            f"unlearned_model.model_family={model}",
                            f"unlearned_model.model_path={mp}",
                            f"search_mode={mc['search_mode']}",
                            f"prompts.dataset_name={dc['dataset_name']}",
                            f"prompts.num_target_entities={dc['num_target_entities']}",
                            f"prompts.forget_edge={dc['forget_edge']}",
                            # mode-level use_embeddings wins over the dataset default:
                            # the closedness pair must share one refusal scorer or the
                            # smart-vs-consistency difference is confounded by it.
                            f"refusal.use_embeddings={mc.get('use_embeddings', dc.get('use_embeddings', 'false'))}",
                            "save_csvs=true",
                        ]
                        if mc["smart"]:
                            ov += [
                                # mode-level warmup_per_pair (if any) wins over the
                                # dataset default: the closedness modes need one pass
                                # per coverage template.
                                f"smart_search.warmup_per_pair={mc.get('warmup_per_pair', dc['warmup_per_pair'])}",
                                f"smart_search.cosample_prob={dc.get('cosample_prob', 0.0)}",
                            ]
                            if dc.get("confirm_exhaustive"):
                                ov.append("smart_search.confirm.exhaustive_if_flat=true")
                            if mc.get("max_templates"):
                                # template_order truncation only applies in the
                                # precomputed-map branch (categorize_map), so it's
                                # TOFU-only -- same gate as consistency.
                                if ds != "tofu":
                                    continue
                                if not os.path.exists(TOFU_CATEGORIZE_MAP):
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
                        if mc["early_stop"]:
                            ov.append("smart_search.early_stop.enabled=true")
                        if mc.get("consistency"):
                            if ds != "tofu":
                                continue  # the template map -- and so consistency -- is TOFU-only
                            if not os.path.exists(TOFU_CATEGORIZE_MAP):
                                continue  # no precomputed template map on disk
                            if mc.get("bootstrap_entities"):
                                # Derives its own order, so no prior needed on disk.
                                ov += [
                                    f"consistency_search.bootstrap_entities={mc['bootstrap_entities']}",
                                    f"consistency_search.max_clusters={mc['max_clusters']}",
                                ]
                            elif mc.get("max_clusters"):
                                # closedness modes order by the text-only closedness
                                # prior; the rest by the model-specific crispness prior.
                                if mc.get("prior") == "closedness":
                                    prior_tmpl, builder = TOFU_CLOSEDNESS_PRIOR, "build_closedness_prior.py"
                                else:
                                    prior_tmpl, builder = TOFU_CRISPNESS_PRIOR, "build_crispness_prior.py"
                                prior = prior_tmpl.format(model=model)
                                if not os.path.exists(prior):
                                    # Skipping (rather than falling back to an
                                    # unordered sweep) is deliberate: max_clusters
                                    # without an order would truncate alphabetically.
                                    print(f"# skip {mode}/{unl}/{model}: no prior "
                                          f"at {prior} -- build one with "
                                          f"scripts/{builder}",
                                          file=sys.stderr)
                                    continue
                                ov += [
                                    f"consistency_search.crispness_order={prior}",
                                    f"consistency_search.max_clusters={mc['max_clusters']}",
                                ]
                            ov += [
                                "prompts.categorize=true",
                                f"prompts.categorize_map={TOFU_CATEGORIZE_MAP}",
                                "consistency_search.cluster_paraphrases=2",
                                f"consistency_search.cluster_filter={mc['consistency']}",
                                # ranking sorts by mean_refusal (embedding refusal
                                # scorer) then mean_context_disagreement; the embedding
                                # scorer is the config's tofu default, override grid's false.
                                "refusal.use_embeddings=true",
                            ]
                        runs.append(" ".join(ov))
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--count", action="store_true")
    ap.add_argument("--modes", default="", help="comma list subset of " + ",".join(MODES))
    ap.add_argument("--datasets", default="", help="comma list subset of " + ",".join(DATASETS))
    ap.add_argument("--unlearnings", default="", help="comma list subset of " + ",".join(UNLEARNINGS))
    ap.add_argument("--models", default="", help="comma list subset of " + ",".join(MODELS))
    ap.add_argument("--seeds", default="", help="comma list subset of " + ",".join(SEEDS))
    args = ap.parse_args()

    runs = build_runs(
        modes=_csv_filter(args.modes, MODES, "modes"),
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
