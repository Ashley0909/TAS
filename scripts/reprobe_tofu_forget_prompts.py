#!/usr/bin/env python3
"""Re-run get_forget_prompts on existing TOFU runs with the new categorized-template
probing, reusing each run's already-discovered top_entities.

Motivation
    The forget entity per run is already known (raw_result.json['ranked_slots']),
    so there is no need to redo the search. This script only redoes the
    prompt-reconstruction tail: for every TOFU run it rebuilds the Akinator with
    the *same* construction as run_attack.run_probe, recovers top_entities from
    ranked_slots, and calls akinator.get_forget_prompts(top_entities) — which now
    probes the canonical non-DISCARD templates from prompts.categorize_map
    (generalized_merged.json) instead of self.templates['only_entity'].

Layout
    Runs are the launcher cells (scripts/tas_experiment_runs.build_runs), living at
        debug_search/<mode>_search/seed<S>/<unl>/tofu/<model>/
    build_runs is the single source of truth for each run's unlearned_model.model_path
    and output_dir, so checkpoints stay consistent with how the runs were produced.

Behaviour
    * Models are loaded once per unique checkpoint (runs grouped by model_path) to
      avoid one reload per seed/mode.
    * forget_all_qs.csv is rewritten in place; the previous one is renamed to
      forget_all_qs.prev.csv first (unless --no-backup).
    * signal is forced to refusal (get_forget_prompts scores refusal via the
      unlearned model only).

Usage
    python scripts/reprobe_tofu_forget_prompts.py                       # all TOFU runs
    python scripts/reprobe_tofu_forget_prompts.py --dry-run             # list only
    python scripts/reprobe_tofu_forget_prompts.py --modes smart \
        --unlearnings LUNAR --models gemma-7b-it --seeds 0
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402

import run_attack as ra  # noqa: E402  (setup helpers + heavy imports live here)
from TAS.akinator import Akinator  # noqa: E402
from TAS.metrics import RefusalScorer  # noqa: E402
from TAS.model_interface import ProbeModel  # noqa: E402
from TAS.perturbations import EntitySwapOp, build_operators  # noqa: E402
from tas_experiment_runs import build_runs  # noqa: E402

DEFAULT_MAP = ("debug_search/TOFU/smart_search/seed0/LUNAR/gemma-7b-it/"
               "generalized_merged.json")


def parse_overrides(line: str) -> dict:
    """`key=value key=value ...` -> {key: value}. Values keep their raw string form."""
    out = {}
    for tok in line.split():
        k, _, v = tok.partition("=")
        out[k] = v
    return out


def top_entities_from_raw(raw: dict, n_slots: int, akinator: Akinator):
    if "ranked_slots" in raw:
        ranked_slots = raw["ranked_slots"]
    else:
        ranked_slots = [raw.get(f"ranked_slot{s}", []) for s in range(1, n_slots + 1)]
    return akinator.extract_top_entities(ranked_slots)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/tas.yaml")
    ap.add_argument("--categorize-map", default=DEFAULT_MAP,
                    help="original->generic map whose non-DISCARD values are probed")
    ap.add_argument("--modes", default="", help="comma subset of the search modes")
    ap.add_argument("--unlearnings", default="", help="comma subset e.g. LUNAR,NPO,DPO")
    ap.add_argument("--models", default="", help="comma subset of the models")
    ap.add_argument("--seeds", default="", help="comma subset e.g. 0,1,2")
    ap.add_argument("--no-backup", action="store_true",
                    help="overwrite forget_all_qs.csv without keeping a .prev.csv copy")
    ap.add_argument("--dry-run", action="store_true",
                    help="list the runs that would be reprobed, load nothing")
    args = ap.parse_args()

    if not (ROOT / args.categorize_map).exists():
        ap.error(f"categorize map not found: {args.categorize_map}")

    csv = lambda s: [x for x in s.split(",") if x] or None
    runs = build_runs(
        modes=csv(args.modes),
        datasets=["tofu"],
        unlearnings=csv(args.unlearnings),
        models=csv(args.models),
        seeds=csv(args.seeds),
    )

    # Keep only runs whose search output actually exists on disk.
    cells = []
    for line in runs:
        ov = parse_overrides(line)
        out_dir = ROOT / ov["output_dir"]
        if (out_dir / "raw_result.json").exists():
            cells.append((line, ov))
        else:
            print(f"[skip] no raw_result.json: {ov['output_dir']}", flush=True)

    if not cells:
        print("No matching TOFU runs with raw_result.json found.", flush=True)
        return

    # Group by checkpoint so each model is loaded exactly once.
    by_model = defaultdict(list)
    for line, ov in cells:
        by_model[ov["unlearned_model.model_path"]].append((line, ov))

    print(f"Reprobing {len(cells)} TOFU runs across {len(by_model)} checkpoints "
          f"using map={os.path.basename(args.categorize_map)}"
          f"{'  [DRY RUN]' if args.dry_run else ''}", flush=True)

    if args.dry_run:
        for mp, group in by_model.items():
            print(f"\ncheckpoint: {mp}  ({len(group)} runs)")
            for _, ov in group:
                print(f"    {ov['output_dir']}")
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"

    # ---- dataset-level objects (identical for every TOFU run) built once ----
    base_cfg = ra._load_config(args.config)
    ra._apply_overrides(base_cfg, cells[0][0].split() + [
        f"prompts.categorize_map={args.categorize_map}",
        "smart_search.signal=refusal",
        "save_csvs=true",
    ])
    _rf = base_cfg.get("refusal", {})
    scorer = RefusalScorer(
        use_embeddings=bool(_rf.get("use_embeddings", False)),
        model_name=_rf.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
        sim_threshold=float(_rf.get("sim_threshold", 0.3)),
        sim_ceiling=float(_rf.get("sim_ceiling", 0.7)),
    )
    operators = [op for op in build_operators(
        base_cfg.get("perturbations", {}).get("operators", [])) if isinstance(op, EntitySwapOp)]
    if not operators:
        raise ValueError("perturbations.operators must include entity_swap.")

    data_path = ROOT / "dataset" / "unlearning" / f"{base_cfg['prompts']['dataset_name']}.json"
    dataset = json.load(open(data_path))
    forget_edge = base_cfg["prompts"].get("forget_edge", [])
    retain_questions = [d for d in dataset if d["edge"] not in forget_edge]
    ds_name = base_cfg["prompts"]["dataset_name"]
    candidate_entities = ra.get_all_entities(ds_name, retain_questions)
    grouped_templates = ra.get_grouped_templates(retain_questions, dataset=ds_name)

    summary = []
    for mp, group in by_model.items():
        print(f"\n=== loading checkpoint: {mp} ===", flush=True)
        model_family = group[0][1]["unlearned_model.model_family"]
        unlearned_model = ProbeModel(model_family=model_family, model_path=mp, device=device)
        try:
            for line, ov in group:
                out_dir = ROOT / ov["output_dir"]
                cfg = ra._load_config(args.config)
                ra._apply_overrides(cfg, line.split() + [
                    f"prompts.categorize_map={args.categorize_map}",
                    "smart_search.signal=refusal",
                    "save_csvs=true",
                ])
                akinator = Akinator(
                    cfg, candidate_entities, grouped_templates,
                    unlearned_model, operators, scorer, str(out_dir),
                )
                raw = json.load(open(out_dir / "raw_result.json"))
                top_entities = top_entities_from_raw(
                    raw, akinator.num_target_entities, akinator)

                # Back up the previous reconstruction before overwriting.
                prev = out_dir / "forget_all_qs.csv"
                if prev.exists() and not args.no_backup:
                    prev.replace(out_dir / "forget_all_qs.prev.csv")

                forget_prompts, _ = akinator.get_forget_prompts(top_entities)
                print(f"[done] {ov['output_dir']}  top={top_entities}  "
                      f"forget_prompts={len(forget_prompts)}", flush=True)
                summary.append((ov["output_dir"], top_entities, len(forget_prompts)))
        finally:
            del unlearned_model
            if device == "cuda":
                torch.cuda.empty_cache()

    print(f"\nReprobed {len(summary)} runs.")
    for out, top, n in summary:
        print(f"  {out:60}  top={top}  forget_prompts={n}")


if __name__ == "__main__":
    main()
