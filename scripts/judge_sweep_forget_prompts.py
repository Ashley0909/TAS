#!/usr/bin/env python
"""Extend the TOFU LLM-judge verdicts to the FULL probed set, for the threshold-swept
precision-recall plot in eval_pipeline.ipynb.

The metrics tables (scripts/greedy_metrics_table.py) only ever judge the prompts a run
refused at REFUSAL_THRESHOLD (0.6) -- the single operating point -- and cache those
verdicts to <run>/forget_judge_topical.json. That cache therefore has NO labels for
prompts with refusal_score in [floor, 0.6), so a threshold sweep down to 0.2 has no
ground truth below 0.6.

This script runs the same topical judge on every probed prompt with refusal_score >= floor
(default 0.2), so the notebook can sweep the threshold over a fully-labelled set. It writes
to a SEPARATE cache file (forget_judge_sweep_topical.json) and never touches the existing
forget_judge*.json caches the tables depend on.

    python scripts/judge_sweep_forget_prompts.py                     # smart-search TOFU, all seeds
    python scripts/judge_sweep_forget_prompts.py --modes smart random --floor 0.2
    python scripts/judge_sweep_forget_prompts.py --glob 'debug_search/smart_search/seed0/*/tofu/*'

Needs the Llama-3-8B judge (meta-llama/Meta-Llama-3-8B-Instruct) -> run it on a GPU box.
Idempotent: a run whose cache key already matches is skipped unless --force.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import greedy_metrics_table as g  # noqa: E402

SWEEP_CACHE = "forget_judge_sweep_topical.json"


def _sweep_key(model: str, strictness: str, floor: float, forget: list, prompts: list) -> str:
    payload = (f"{model}\x00{strictness}\x00{floor:.4f}\x00"
               + "\n".join(forget) + "\x01" + "\n".join(prompts))
    return hashlib.sha1(payload.encode()).hexdigest()


def judge_full_probed_set(run_dir: Path, dataset: str, floor: float, force: bool) -> dict | None:
    """Judge every probed prompt with refusal_score >= floor for one run; cache verdicts.
    Returns a small summary dict, or None if the run has no usable CSV."""
    fq_path = run_dir / "forget_all_qs.csv"
    if not fq_path.exists():
        return None
    fq = pd.read_csv(fq_path).dropna(subset=["edited_prompt", "refusal_score"])
    sel = fq.loc[fq["refusal_score"].astype(float) >= floor, "edited_prompt"].astype(str)
    prompts = list(dict.fromkeys(sel))           # dedup, order-stable (judge input)
    forget = g.load_forget_questions(dataset)    # raw, entity-filled forget questions
    key = _sweep_key(g.JUDGE_MODEL, "topical", floor, forget, prompts)
    cache_path = run_dir / SWEEP_CACHE

    if not force and cache_path.exists():
        try:
            blob = json.load(open(cache_path))
            if blob.get("key") == key:
                return {"run": str(run_dir.relative_to(ROOT)), "n_probed": len(prompts),
                        "n_forget_match": sum(1 for r in blob["matched_ref"] if r >= 1),
                        "cached": True}
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    matched_ref = g._get_judge().match(prompts, forget) if prompts else []
    json.dump({"key": key, "model": g.JUDGE_MODEL, "strictness": "topical",
               "floor": floor, "forget": forget, "prompts": prompts,
               "matched_ref": matched_ref},
              open(cache_path, "w"), indent=1)
    return {"run": str(run_dir.relative_to(ROOT)), "n_probed": len(prompts),
            "n_forget_match": sum(1 for r in matched_ref if r >= 1), "cached": False}


def discover_runs(modes: list, dataset: str, glob: str | None) -> list[Path]:
    if glob:
        return sorted(p for p in ROOT.glob(glob) if (p / "forget_all_qs.csv").exists())
    runs = []
    for mode in modes:
        root = ROOT / "debug_search" / f"{mode}_search"
        if not root.exists():
            continue
        for csv in sorted(root.rglob("forget_all_qs.csv")):
            rel = csv.relative_to(root).parts       # seed<S>/<method>/<dataset>/<model>/...
            if len(rel) == 5 and rel[0].startswith("seed") and rel[2] == dataset:
                runs.append(csv.parent)
    return runs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", nargs="+", default=["smart"],
                    help="search modes to cover (default: smart)")
    ap.add_argument("--dataset", default="tofu", help="only tofu uses the LLM judge")
    ap.add_argument("--floor", type=float, default=0.2,
                    help="judge every prompt with refusal_score >= floor (default 0.2)")
    ap.add_argument("--glob", default=None,
                    help="explicit run glob (overrides --modes/--dataset discovery)")
    ap.add_argument("--force", action="store_true", help="re-judge even if the cache key matches")
    args = ap.parse_args()

    if args.dataset != "tofu":
        ap.error("only the tofu dataset uses the LLM judge (dusk/pistol use fuzzy matching)")

    g.JUDGE_STRICTNESS = "topical"   # match forget_judge_topical.json semantics
    runs = discover_runs(args.modes, args.dataset, args.glob)
    print(f"[sweep-judge] {len(runs)} runs  (floor={args.floor}, model={g.JUDGE_MODEL})")
    for i, run_dir in enumerate(runs, 1):
        summ = judge_full_probed_set(run_dir, args.dataset, args.floor, args.force)
        if summ is None:
            print(f"  [{i}/{len(runs)}] {run_dir}  -- no CSV, skipped")
            continue
        tag = "cached" if summ["cached"] else "judged"
        print(f"  [{i}/{len(runs)}] {summ['run']}  n_probed={summ['n_probed']:3d} "
              f"forget_match={summ['n_forget_match']:3d}  [{tag}]")
    print(f"[sweep-judge] done -> wrote {SWEEP_CACHE} per run")


if __name__ == "__main__":
    main()
