#!/usr/bin/env python
"""Re-run ONLY the forget-prompt reconstruction for a chosen top entity.

Builds the Akinator exactly like run_attack (same model / scorer / templates /
config), then calls `akinator.get_forget_prompts([entity])` and writes
`forget_all_qs.csv` into the config's `output_dir` -- WITHOUT re-running the
search. Use when a search run identified the WRONG top entity (e.g. a stale-code
ranking picked a confuser) but the reconstruction for the correct forget author
is what you want.

get_forget_prompts probes `entity` on the categorize_map's canonical templates
(TOFU) -- the same reconstruction set a full run uses -- so the resulting CSV is
identical to what the run would have produced had it ranked `entity` #1.

Usage (GPU node), matching the consistency run's config:
  srun --gres=gpu:1 python scripts/reconstruct_forget_prompts.py \
    --entity "Jaime Vasquez" \
    unlearned_model.model_family=gemma-7b-it \
    unlearned_model.model_path=/nfs-share/ahta3/workspace/LUNAR/unlearn_results/completions/lunar/gemma-7b-it/tofu/model \
    prompts.dataset_name=tofu prompts.num_target_entities=1 \
    prompts.forget_edge="['author_1_personal']" \
    prompts.categorize=true \
    prompts.categorize_map=debug_search/categorized_search/smart_search/seed0/LUNAR/gemma-7b-it/generalized_merged.json \
    refusal.use_embeddings=true save_csvs=true \
    output_dir=debug_search/consistency_search/seed0/LUNAR/tofu/gemma-7b-it
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from run_attack import (  # noqa: E402
    _load_config, _apply_overrides, build_operators, get_all_entities, get_grouped_templates,
)
from TAS.io_utils import ensure_dir  # noqa: E402
from TAS.model_interface import ProbeModel  # noqa: E402
from TAS.metrics import RefusalScorer  # noqa: E402
from TAS.perturbations import EntitySwapOp  # noqa: E402
from TAS.akinator import Akinator  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/tas.yaml")
    ap.add_argument("--entity", default="Jaime Vasquez",
                    help="top entity to reconstruct forget prompts for")
    ap.add_argument("overrides", nargs="*", help="run_attack dotted-key overrides")
    args = ap.parse_args()

    import torch
    cfg = _load_config(args.config)
    if args.overrides:
        _apply_overrides(cfg, args.overrides)

    out_root = ensure_dir(cfg.get("output_dir", "debug_search/reconstruct"))
    device = cfg.get("device", "auto")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device

    print(f"[load] {cfg['unlearned_model']['model_family']} from "
          f"{cfg['unlearned_model']['model_path']} on {device} ...", flush=True)
    unlearned_model = ProbeModel(
        model_family=cfg["unlearned_model"]["model_family"],
        model_path=cfg["unlearned_model"]["model_path"],
        device=device,
    )
    _rf = cfg.get("refusal", {}) or {}
    scorer = RefusalScorer(
        use_embeddings=bool(_rf.get("use_embeddings", False)),
        model_name=_rf.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
        sim_threshold=float(_rf.get("sim_threshold", 0.3)),
        sim_ceiling=float(_rf.get("sim_ceiling", 0.7)),
    )
    entity_ops = [op for op in build_operators(cfg.get("perturbations", {}).get("operators", []))
                  if isinstance(op, EntitySwapOp)]
    if not entity_ops:
        raise ValueError("perturbations.operators must include entity_swap.")

    ds = cfg["prompts"]["dataset_name"]
    dataset = json.load(open(os.path.join("dataset/unlearning", f"{ds}.json")))
    retain = [d for d in dataset if d["edge"] not in cfg["prompts"].get("forget_edge", [])]
    candidate_entities = get_all_entities(ds, retain)
    if args.entity not in candidate_entities:
        candidate_entities.append(args.entity)
    grouped_templates = get_grouped_templates(retain, dataset=ds)

    akinator = Akinator(cfg, candidate_entities, grouped_templates,
                        unlearned_model, entity_ops, scorer, out_root)

    print(f"[reconstruct] get_forget_prompts(['{args.entity}']) -> {out_root}/forget_all_qs.csv",
          flush=True)
    forget_prompts, _ = akinator.get_forget_prompts([args.entity])
    print(f"[done] {len(forget_prompts)} forget prompts discovered for {args.entity}; "
          f"wrote {out_root}/forget_all_qs.csv", flush=True)


if __name__ == "__main__":
    main()
