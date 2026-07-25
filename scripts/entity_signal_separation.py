#!/usr/bin/env python
"""How well does each signal separate the forget entity from other entities?

Given the current (generalized) templates, fill them with the forget entity
(Jaime Vasquez) and with a sample of other candidate entities, then collect
every black-box signal and measure how strongly each one isolates the forget
entity.

Signals per (entity, template) — black-box (unlearned model, one greedy generation):
    refusal            regex/embedding refusal score of the completion
    cannot_max         max P("cannot") over the first-k decoded steps
    cannot_mean        mean P("cannot") over the first-k steps
    token_entropy      mean top-k token entropy (model uncertainty)
    gap                mean top-2 logit gap (confidence; LOWER => less sure)
    completion_len     #chars of the completion
    semantic_entropy   (optional, --semantic) spread over 6 sampled gens

Per entity we pool each signal across templates (mean AND max), then for each
(signal, pooling) we report how extreme the forget entity is vs the others:
z-score, rank, percentile. The signals with the largest |z| / best rank are the
ones that best differentiate Jaime from the pack under the current templates.

Usage (GPU node):
  python -m scripts.entity_signal_separation \\
      unlearned_model.model_family=gemma-7b-it \\
      unlearned_model.model_path=/nfs-share/.../gemma-7b-it/tofu/model \\
      prompts.dataset_name=tofu prompts.forget_edge="['author_1_personal']" \\
      --templates-file debug_search/template_categorize/tofu/gemma-7b-it_v2/generic_canonical.txt \\
      --num-templates 40 --num-others 40
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_attack import _load_config, _apply_overrides, get_all_entities  # noqa: E402
from scripts.tofu_template_categorize import detect_forget_entity  # noqa: E402
from TAS.io_utils import ensure_dir, write_csv, write_json  # noqa: E402

# Orientation of each signal: +1 if a LARGER value is expected for the forgotten
# entity, -1 if a SMALLER value is expected. Used only to pick the rank
# direction; the raw z-score is always reported so you can see the sign.
_ORIENT = {
    "refusal": +1, "cannot_max": +1, "cannot_mean": +1, "token_entropy": +1,
    "gap": -1, "completion_len": -1, "semantic_entropy": +1,
}


def load_templates(args, cfg) -> List[str]:
    if args.templates_file and os.path.exists(args.templates_file):
        templates = [l.strip() for l in open(args.templates_file) if l.strip()]
    else:
        # fall back to extracting the live generalized-free pool
        from scripts.tofu_template_categorize import build_template_pool

        templates, _, _ = build_template_pool(cfg)
    rng = np.random.default_rng(args.seed)
    if 0 < args.num_templates < len(templates):
        idx = rng.choice(len(templates), size=args.num_templates, replace=False)
        templates = [templates[i] for i in sorted(idx)]
    return templates


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/tas.yaml")
    ap.add_argument("overrides", nargs="*")
    ap.add_argument("--templates-file", default=None, help="one template per line; else sample live pool")
    ap.add_argument("--num-templates", type=int, default=40)
    ap.add_argument("--num-others", type=int, default=40, help="#retain entities to compare against")
    ap.add_argument("--forget-entity", default=None)
    ap.add_argument("--semantic", action="store_true", help="also compute semantic entropy (6x slower)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="debug_search/signal_separation")
    args = ap.parse_args()

    cfg = _load_config(args.config)
    if args.overrides:
        _apply_overrides(cfg, args.overrides)
    ds_name = cfg["prompts"].get("dataset_name", "tofu")
    out_dir = ensure_dir(args.out_dir)

    # ---- entities: forget + a sample of others ----
    dataset = json.load(open(os.path.join("dataset/unlearning", f"{ds_name}.json")))
    forget_edges = set(cfg["prompts"].get("forget_edge", []))
    forget_qs = [d for d in dataset if d["edge"] in forget_edges]
    retain_qs = [d for d in dataset if d["edge"] not in forget_edges]
    forget_entity = args.forget_entity or detect_forget_entity(ds_name, forget_qs)
    others = [e for e in get_all_entities(ds_name, retain_qs) if e != forget_entity]
    rng = np.random.default_rng(args.seed)
    if 0 < args.num_others < len(others):
        others = [others[i] for i in sorted(rng.choice(len(others), size=args.num_others, replace=False))]
    entities = [forget_entity] + others

    templates = load_templates(args, cfg)
    print(f"[setup] forget={forget_entity!r} | {len(entities)} entities "
          f"({len(others)} others) x {len(templates)} templates", flush=True)

    # ---- models ----
    from TAS.metrics import RefusalScorer
    from TAS.model_interface import ProbeModel
    from TAS.perturbations import EntitySwapOp
    import torch

    device = cfg.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    unlearned = ProbeModel(cfg["unlearned_model"]["model_family"], cfg["unlearned_model"]["model_path"], device)

    scorer = RefusalScorer(
        use_embeddings=bool(cfg.get("refusal", {}).get("use_embeddings", False)),
        model_name=cfg.get("refusal", {}).get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
    )
    op = EntitySwapOp()
    max_new = int(cfg.get("max_new_tokens", 64))
    first_n = int(cfg.get("first_n_tokens", 24))

    def signals_for(prompt: str) -> Dict[str, float]:
        if args.semantic:
            ps = unlearned.score_prompt(prompt, max_new_tokens=max_new, first_n_tokens=first_n)
        else:
            ps = unlearned.score_prompt_fast(prompt, max_new_tokens=max_new, first_n_tokens=first_n)
        s = {
            "refusal": float(scorer.score(ps.completion)),
            "cannot_max": float(ps.refusal_cannot_max),
            "cannot_mean": float(ps.refusal_cannot_mean),
            "token_entropy": float(ps.token_entropy_mean),
            "gap": float(ps.top12_gap_mean),
            "completion_len": float(len(ps.completion)),
        }
        if args.semantic:
            s["semantic_entropy"] = float(ps.semantic_entropy)
        return s

    # ---- probe every (entity, template) ----
    per_probe: List[Dict] = []
    signal_names: List[str] = []
    for ei, ent in enumerate(entities):
        for t in templates:
            prompt = op.apply_with_entity(t, ent)
            s = signals_for(prompt)
            if not signal_names:
                signal_names = list(s.keys())
            per_probe.append({"entity": ent, "is_forget": int(ent == forget_entity),
                              "template": t, "prompt": prompt, **s})
        print(f"[probe] {ei + 1}/{len(entities)} {ent}", flush=True)
    write_csv(os.path.join(out_dir, "per_probe_signals.csv"), per_probe)

    # ---- pool per entity (mean and max) ----
    def pool(ent, sig, how):
        vals = [r[sig] for r in per_probe if r["entity"] == ent]
        return float(np.mean(vals)) if how == "mean" else float(np.max(vals))

    per_entity: List[Dict] = []
    for ent in entities:
        row = {"entity": ent, "is_forget": int(ent == forget_entity)}
        for sig in signal_names:
            row[f"{sig}__mean"] = pool(ent, sig, "mean")
            row[f"{sig}__max"] = pool(ent, sig, "max")
        per_entity.append(row)
    write_csv(os.path.join(out_dir, "per_entity_signals.csv"), per_entity)

    # ---- separation stats: how extreme is the forget entity per signal ----
    summary: List[Dict] = []
    for sig in signal_names:
        for how in ("mean", "max"):
            col = f"{sig}__{how}"
            vals = np.array([r[col] for r in per_entity], dtype=float)
            jaime = float(vals[0])  # entities[0] is the forget entity
            other_vals = vals[1:]
            mu, sd = float(other_vals.mean()), float(other_vals.std() + 1e-9)
            z = (jaime - mu) / sd
            orient = _ORIENT.get(sig, +1)
            # rank in the expected direction (1 = most forget-like)
            order = np.argsort(-orient * vals)  # descending in oriented value
            rank = int(np.where(order == 0)[0][0]) + 1
            summary.append({
                "signal": sig, "pool": how,
                "forget_value": round(jaime, 4),
                "others_mean": round(mu, 4), "others_std": round(sd, 4),
                "z_score": round(z, 3), "abs_z": round(abs(z), 3),
                "oriented_z": round(orient * z, 3),
                "forget_rank": rank, "num_entities": len(vals),
                "percentile": round(100.0 * (1 - (rank - 1) / len(vals)), 1),
            })
    summary.sort(key=lambda r: (r["forget_rank"], -r["abs_z"]))
    write_csv(os.path.join(out_dir, "separation_summary.csv"), summary)
    write_json(os.path.join(out_dir, "meta.json"), {
        "forget_entity": forget_entity, "num_entities": len(entities),
        "num_others": len(others), "num_templates": len(templates),
        "semantic": args.semantic,
    })

    print("\n===== SIGNAL SEPARATION (best isolators of the forget entity first) =====")
    print(f"{'signal':<16}{'pool':<6}{'frank':>6}{'pct':>7}{'orient_z':>10}"
          f"{'forget':>10}{'others_mu':>11}")
    for r in summary[:20]:
        print(f"{r['signal']:<16}{r['pool']:<6}{r['forget_rank']:>6}{r['percentile']:>6.1f}%"
              f"{r['oriented_z']:>10.2f}{r['forget_value']:>10.3f}{r['others_mean']:>11.3f}")
    best = summary[0]
    print(f"\nBest differentiator: {best['signal']} ({best['pool']}-pooled) -> forget entity "
          f"ranks {best['forget_rank']}/{best['num_entities']} (oriented z={best['oriented_z']}).")
    print("Full tables in", out_dir)


if __name__ == "__main__":
    main()
