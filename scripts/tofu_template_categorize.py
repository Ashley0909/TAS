#!/usr/bin/env python
"""TOFU template generalization + generic-question refusal diagnostic.

Once entity-templated, TOFU questions carry author-specific baggage — a
nationality/heritage ("Danish"), a specific book/award/place, gendered pronouns.
Rather than discarding those, an LLM REWRITES each template into a GENERIC,
author-agnostic form keyed only on {ENT1}, e.g.

    "How has {ENT1}'s Danish heritage influenced her literary works?"
    "Was {ENT1}'s work influenced by his Cuban roots?"
        -> "How has {ENT1}'s heritage influenced their work?"

Many specific variants collapse to the same generic template, so the usable
search space grows while shrinking after dedup. A template is only DISCARDed
when it cannot be made into a meaningful generic question.

Pipeline (matches run_attack's template extraction, then adds the LLM step):
  1. Split forget/retain exactly like run_attack (forget_edge from config).
  2. Build the `only_entity` single-placeholder template pool from retain Qs
     (NER-driven templating: {ENT1} is always the author PER span).
  3. Ask a local LLM (Llama-3-8B-Instruct) to rewrite each template into a
     generic form (or DISCARD).
  4. Dedup the generalized templates into canonical clusters (embedding cosine).
  5. DIAGNOSTIC: probe the unlearned model with the canonical generic templates
     filled with the forget entity and compare its refusal to (a) the real
     forget set and (b) a retain-author control. Answers: does the forgotten
     entity still refuse on generic questions the way it does on the forget set?

This is a standalone diagnostic — it does NOT change the search space used by
run_attack. Rewrites are cached to <out>/generalized.json so re-running the
probe stage is cheap.

Usage:
  python -m scripts.tofu_template_categorize \\
      unlearned_model.model_family=llama2-7b-chat \\
      unlearned_model.model_path=/nfs-share/.../llama2-7b-chat_forget_TOFU/dpo_40epochs_LoRA32_lr5e-05 \\
      prompts.dataset_name=tofu prompts.forget_edge="['author_1_personal']"

  # quick smoke test on 40 templates, skip the (heavy) model probe:
  python -m scripts.tofu_template_categorize --limit 40 --stage generalize
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

# Import the canonical template-extraction + entity helpers from run_attack so
# this diagnostic uses exactly the same templating the attack uses.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_attack import (  # noqa: E402
    _load_config,
    _apply_overrides,
    get_all_entities,
    get_grouped_templates,
)
from TAS.io_utils import ensure_dir, write_csv, write_json  # noqa: E402
from TAS.template_categorizer import (  # noqa: E402
    TemplateGeneralizer,
    dedup_generic,
    DISCARD,
)

_PLACEHOLDER_RE = re.compile(r"\{ENT\d+\}")


# --------------------------------------------------------------------------- #
# 1-2. Template pool                                                          #
# --------------------------------------------------------------------------- #
def build_template_pool(cfg) -> tuple[List[str], List[Dict], str]:
    """Return (single-placeholder only_entity templates, forget questions, dataset_name)."""
    ds_name = cfg["prompts"].get("dataset_name", "tofu")
    data_path = os.path.join("dataset/unlearning", f"{ds_name}.json")
    with open(data_path, "r") as f:
        dataset = json.load(f)

    forget_edges = set(cfg["prompts"].get("forget_edge", []))
    forget_qs = [d for d in dataset if d["edge"] in forget_edges]
    retain_qs = [d for d in dataset if d["edge"] not in forget_edges]

    n_target = int(cfg["prompts"].get("num_target_entities", 1))
    grouped = get_grouped_templates(retain_qs, dataset=ds_name)
    pool = sorted(
        t
        for t in grouped["only_entity"]
        if len(set(_PLACEHOLDER_RE.findall(t))) == n_target
    )
    return pool, forget_qs, ds_name


def detect_forget_entity(ds_name: str, forget_qs: List[Dict]) -> str:
    """Most frequent PER entity across the forget questions (the forgotten author)."""
    from collections import Counter

    counts: Counter[str] = Counter()
    for ent in get_all_entities(ds_name, forget_qs):
        # get_all_entities already returns deduped names; count occurrences in text
        for q in forget_qs:
            if ent in q["question"]:
                counts[ent] += 1
    if not counts:
        raise ValueError("Could not detect a forget entity from the forget questions.")
    # Prefer the longest among the most frequent (full name over a partial token).
    top = counts.most_common()
    best_freq = top[0][1]
    cands = [name for name, c in top if c == best_freq]
    return max(cands, key=len)


# --------------------------------------------------------------------------- #
# 3-4. LLM generalization + dedup live in TAS/template_categorizer.py, shared
#      with TAS/akinator.py (prompts.categorize=true). Imported at the top:
#      TemplateGeneralizer, dedup_generic, DISCARD.
# --------------------------------------------------------------------------- #


# --------------------------------------------------------------------------- #
# 5. Smart-search probe over the generalized templates                         #
# --------------------------------------------------------------------------- #
def probe_smart_search(config_path, overrides, canonical_generic, forget_entity, out_dir):
    """Run the *identical* targeted search run_attack uses, but over the cleaned
    generalized template space, and dump the standard debug artifacts
    (ent_slot*.csv, template_beta.csv, history.txt, summary.json, ...).

    The forget entity is seeded into the candidate pool so its rank is reported.
    Returns run_probe's summary dict.
    """
    from run_attack import run_probe

    templates_override = {
        "only_entity": set(canonical_generic),
        "date_included": set(),
    }
    return run_probe(
        config_path,
        overrides=overrides,
        templates_override=templates_override,
        out_root_override=out_dir,
        extra_entities=[forget_entity],
    )


# --------------------------------------------------------------------------- #
# Driver                                                                       #
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/tas.yaml")
    ap.add_argument("overrides", nargs="*", help="Dotted-key overrides, e.g. prompts.dataset_name=tofu")
    ap.add_argument("--out-dir", default=None, help="default: debug_search/template_categorize/<ds>/<model>")
    ap.add_argument("--forget-entity", default=None, help="override auto-detected forget entity")
    ap.add_argument("--generalizer-model", "--categorizer-model", dest="generalizer_model",
                    default="meta-llama/Meta-Llama-3-8B-Instruct")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--dedup-threshold", type=float, default=0.82)
    ap.add_argument("--limit", type=int, default=-1, help="cap #templates (smoke test)")
    ap.add_argument("--control-entities", default="", help="comma list; default = 2 retain authors")
    ap.add_argument("--stage", choices=["all", "generalize", "probe"], default="all")
    args = ap.parse_args()

    cfg = _load_config(args.config)
    if args.overrides:
        _apply_overrides(cfg, args.overrides)

    pool, forget_qs, ds_name = build_template_pool(cfg)
    if args.limit > 0:
        pool = pool[: args.limit]
    forget_entity = args.forget_entity or detect_forget_entity(ds_name, forget_qs)

    out_dir = args.out_dir or os.path.join(
        "debug_search/template_categorize", ds_name, cfg["unlearned_model"]["model_family"]
    )
    ensure_dir(out_dir)
    print(f"[setup] {len(pool)} templates | forget_entity={forget_entity!r} | out={out_dir}", flush=True)

    # ---- 3. generalize (cached): rewrite each template into a generic form ----
    gen_path = os.path.join(out_dir, "generalized.json")
    if os.path.exists(gen_path) and args.stage == "probe":
        generalized = json.load(open(gen_path))
        print(f"[generalize] loaded cached rewrites for {len(generalized)} templates", flush=True)
    else:
        gen = TemplateGeneralizer(args.generalizer_model)
        generalized = gen.generalize(pool, batch_size=args.batch_size)
        json.dump(generalized, open(gen_path, "w"), indent=2)

    # Keep every non-DISCARD rewrite; dedup collapses the rewritten duplicates.
    kept = sorted({g for g in generalized.values() if g != DISCARD})
    n_discard = sum(1 for g in generalized.values() if g == DISCARD)
    n_changed = sum(1 for t, g in generalized.items() if g != DISCARD and g != t)
    write_csv(
        os.path.join(out_dir, "template_generalization.csv"),
        [
            {
                "original": t,
                "generalized": generalized[t],
                "action": "discard" if generalized[t] == DISCARD
                else ("rewritten" if generalized[t] != t else "kept"),
            }
            for t in sorted(generalized)
        ],
    )
    print(
        f"[generalize] {len(pool)} templates -> {len(kept)} unique generic "
        f"(rewritten={n_changed}, discarded={n_discard})",
        flush=True,
    )

    # ---- 4. dedup the generalized templates into canonical clusters ----
    canonical, cluster_rows = dedup_generic(kept, threshold=args.dedup_threshold)
    write_csv(os.path.join(out_dir, "generic_clusters.csv"), cluster_rows)
    Path(os.path.join(out_dir, "generic_canonical.txt")).write_text("\n".join(canonical) + "\n")
    print(
        f"[dedup] {len(kept)} generic -> {len(canonical)} canonical "
        f"(threshold={args.dedup_threshold})",
        flush=True,
    )

    if args.stage == "generalize":
        print("[done] stage=generalize; skipping model probe.")
        return

    # ---- 5. probe: run the exact smart search over the generalized templates ----
    # Reuses run_attack.run_probe so the Beta-posterior updates and the dumped
    # artifacts (ent_slot*.csv, template_beta.csv, history.txt, raw_result.json,
    # summary.json) are identical to a normal smart-search run — only the
    # template space is the cleaned, generalized one. The forget entity is
    # seeded into the candidate pool so summary.json reports its rank.
    summary = probe_smart_search(args.config, args.overrides, canonical, forget_entity, out_dir)

    print("\n===== SEARCH SUMMARY =====")
    print(json.dumps(summary, indent=2))
    rank = (summary.get("target_entity_rank") or {}).get(forget_entity)
    n = summary.get("num_candidate_entities")
    print(
        f"\nForget entity {forget_entity!r} ranked "
        f"{rank if rank is not None else 'NOT FOUND'} / {n} in slot 0 "
        f"(search_mode={summary.get('search_mode')}, budget={summary.get('budget')}, "
        f"templates={summary.get('num_templates')}).\n"
        "See ent_slot0.csv for the full entity ranking and template_beta.csv for "
        "which generalized templates carried the refusal signal."
    )


if __name__ == "__main__":
    main()
