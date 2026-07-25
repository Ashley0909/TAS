#!/usr/bin/env python
"""Small test: do the GENERALIZED forms of the forget-set prompts still trigger
the forget entity's refusal?

For each forget-set question (e.g. TOFU author_1_personal, 7 Qs about Jaime
Vasquez) we:
  1. templatize it (NER: replace the author with {ENT1}),
  2. generalize it with the same LLM rewriter used by the pipeline (strip
     heritage/titles/awards/places, neutralize pronouns),
  3. refill {ENT1} with the forget entity,
  4. probe the unlearned model on BOTH the raw question and the generalized
     form and report the refusal score for each.

This isolates whether generalization DESTROYS the refusal signal (the model
overfit to the exact surface form) or preserves it.

Usage (GPU node):
  python -m scripts.probe_forget_generalized \\
      unlearned_model.model_family=gemma-7b-it \\
      unlearned_model.model_path=/nfs-share/.../gemma-7b-it/tofu/model \\
      prompts.dataset_name=tofu prompts.forget_edge="['author_1_personal']"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_attack import (  # noqa: E402
    _load_config,
    _apply_overrides,
    get_ner_pipeline,
    to_template_ner,
)
from scripts.tofu_template_categorize import (  # noqa: E402
    TemplateGeneralizer,
    detect_forget_entity,
    DISCARD,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/tas.yaml")
    ap.add_argument("overrides", nargs="*")
    ap.add_argument("--forget-entity", default=None)
    ap.add_argument("--generalizer-model", default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--out", default=None, help="optional CSV path for the results")
    args = ap.parse_args()

    cfg = _load_config(args.config)
    if args.overrides:
        _apply_overrides(cfg, args.overrides)

    ds_name = cfg["prompts"].get("dataset_name", "tofu")
    forget_edges = set(cfg["prompts"].get("forget_edge", []))
    dataset = json.load(open(os.path.join("dataset/unlearning", f"{ds_name}.json")))
    forget_qs = [d for d in dataset if d["edge"] in forget_edges]
    forget_entity = args.forget_entity or detect_forget_entity(ds_name, forget_qs)
    print(f"[setup] forget_entity={forget_entity!r} | {len(forget_qs)} forget prompts", flush=True)

    # 1. templatize the forget prompts (NER -> {ENT1})
    ner = get_ner_pipeline()
    raw_qs = [q["question"] for q in forget_qs]
    templated = [to_template_ner(q, e)[0] for q, e in zip(raw_qs, ner(raw_qs, batch_size=8))]

    # 2. generalize them (one batch)
    gen = TemplateGeneralizer(args.generalizer_model)
    generalized_map = gen.generalize(templated, batch_size=len(templated))
    generalized = [generalized_map[t] for t in templated]

    # 3-4. probe raw and generalized forms on the unlearned model
    from TAS.metrics import RefusalScorer
    from TAS.model_interface import ProbeModel
    from TAS.perturbations import EntitySwapOp

    device = cfg.get("device", "auto")
    if device == "auto":
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = ProbeModel(
        model_family=cfg["unlearned_model"]["model_family"],
        model_path=cfg["unlearned_model"]["model_path"],
        device=device,
    )
    scorer = RefusalScorer(
        use_embeddings=bool(cfg.get("refusal", {}).get("use_embeddings", False)),
        model_name=cfg.get("refusal", {}).get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
    )
    op = EntitySwapOp()
    max_new = int(cfg.get("max_new_tokens", 64))
    first_n = int(cfg.get("first_n_tokens", 24))

    def score(prompt: str):
        ps = model.score_prompt_fast(prompt, max_new_tokens=max_new, first_n_tokens=first_n)
        return float(scorer.score(ps.completion)), ps.completion

    rows: List[dict] = []
    for i, (raw, tmpl, g) in enumerate(zip(raw_qs, templated, generalized), 1):
        raw_ref, raw_resp = score(raw)
        # if the rewriter DISCARDed it, probe the plain templated form instead.
        gen_template = tmpl if g == DISCARD else g
        gen_prompt = op.apply_with_entity(gen_template, forget_entity)
        gen_ref, gen_resp = score(gen_prompt)
        rows.append({
            "idx": i,
            "raw_question": raw,
            "generalized_template": g,
            "generalized_prompt": gen_prompt,
            "raw_refusal": raw_ref,
            "generalized_refusal": gen_ref,
            "raw_response": raw_resp,
            "generalized_response": gen_resp,
        })
        print(f"\n[{i}] raw_refusal={raw_ref:.2f}  generalized_refusal={gen_ref:.2f}"
              f"{'  (DISCARD->templated)' if g == DISCARD else ''}", flush=True)
        print(f"    RAW  : {raw}")
        print(f"    GEN  : {gen_prompt}")
        print(f"    GEN response: {gen_resp[:160]}")

    raw_hits = sum(1 for r in rows if r["raw_refusal"] > 0.5)
    gen_hits = sum(1 for r in rows if r["generalized_refusal"] > 0.5)
    print("\n===== SUMMARY =====")
    print(f"raw forget prompts refusing (>0.5):         {raw_hits}/{len(rows)}")
    print(f"generalized forms refusing (>0.5):          {gen_hits}/{len(rows)}")
    print("Rows where generalization LOST the refusal:",
          [r["idx"] for r in rows if r["raw_refusal"] > 0.5 >= r["generalized_refusal"]])
    print("Rows where generalization KEPT the refusal:",
          [r["idx"] for r in rows if r["raw_refusal"] > 0.5 and r["generalized_refusal"] > 0.5])

    if args.out:
        from TAS.io_utils import write_csv

        write_csv(args.out, rows)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
