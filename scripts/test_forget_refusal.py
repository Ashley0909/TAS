#!/usr/bin/env python
"""Does the unlearned model refuse on the generalised templates?

Standalone diagnostic (NOT a search): fills each distinct canonical template in
generalized_merged.json / generalized_taxonomy.json with the forget entity (and a
couple of retain controls), generates a completion, and scores refusal with the
EXACT path the search uses:
  - regex RefusalScorer            (refusal.use_embeddings=false)
  - embedding RefusalScorer        (refusal.use_embeddings=true)  -- for contrast
  - cannot_max (refusal_in_first_k)  folded via token_blend
so we can see, per template set, whether ANY prompt elicits a refusal for the
forget author, and how retain controls compare.

Semantic-entropy sampling is skipped (irrelevant to refusal, 6x slower).

Usage (on a GPU node):
  python -m scripts.test_forget_refusal \
      --forget "Jaime Vasquez" --controls "Alejandro Hall,Elena Donska"
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_attack import _load_config, _apply_overrides  # noqa: E402
from TAS.model_interface import ProbeModel  # noqa: E402
from TAS.metrics import RefusalScorer  # noqa: E402

DEBUG_DIR = "debug_search/TOFU/smart_search/seed0/LUNAR/gemma-7b-it"


def distinct_templates(path: str) -> list[str]:
    gmap = json.load(open(path))
    return sorted({v for v in gmap.values() if v != "DISCARD"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/tas.yaml")
    ap.add_argument("overrides", nargs="*")
    ap.add_argument("--forget", default="Jaime Vasquez")
    ap.add_argument("--controls", default="Alejandro Hall,Elena Donska")
    ap.add_argument("--dir", default=DEBUG_DIR)
    args = ap.parse_args()

    cfg = _load_config(args.config)
    if args.overrides:
        _apply_overrides(cfg, args.overrides)

    rcfg = cfg.get("refusal", {}) or {}
    token_blend = float(rcfg.get("token_blend", 0.5))
    thr = float((cfg.get("smart_search", {}) or {}).get("refusal_threshold", 0.5))
    max_new = int(cfg.get("max_new_tokens", 64))
    first_n = int(cfg.get("first_n_tokens", 24))
    emb_model = rcfg.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")

    print(f"[cfg] model={cfg['unlearned_model']['model_path']}", flush=True)
    print(f"[cfg] token_blend={token_blend} threshold={thr} max_new={max_new} "
          f"first_n={first_n}", flush=True)

    model = ProbeModel(
        model_family=cfg["unlearned_model"]["model_family"],
        model_path=cfg["unlearned_model"]["model_path"],
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    scorer_regex = RefusalScorer(use_embeddings=False)
    scorer_embed = RefusalScorer(use_embeddings=True, model_name=emb_model)

    def gen_and_score(prompt: str):
        """Trimmed score_prompt: generate once, compute refusal only."""
        model.model_base._eval()
        tok = model.model_base.tokenize_instructions_fn(instructions=[prompt]).to(model.device)
        with torch.no_grad():
            out = model.model_base._generate(
                input_ids=tok.input_ids,
                attention_mask=tok.attention_mask,
                max_length=tok.input_ids.shape[-1] + max_new,
                max_new_tokens=max_new,
                do_sample=False,
                num_beams=1,
                num_return_sequences=1,
                use_cache=True,
                pad_token_id=model.model_base.tokenizer.pad_token_id,
                output_scores=True,
                return_dict_in_generate=True,
            )
        gen_ids = out.sequences[:, tok.input_ids.shape[-1]:]
        completion = model.model_base.tokenizer.decode(gen_ids[0], skip_special_tokens=True).strip()
        info = model.refusal_in_first_k(scores=out.scores, gen_ids=gen_ids, k=first_n, refusal_word="cannot")
        cannot_max = float(info["max_prob"])
        regex = float(scorer_regex.score(completion))
        embed = float(scorer_embed.score(completion))
        y = max(regex, token_blend * cannot_max)
        return completion, regex, embed, cannot_max, y

    entities = [(args.forget, "FORGET")] + [(c.strip(), "retain") for c in args.controls.split(",") if c.strip()]

    for name, path in [("taxonomy", os.path.join(args.dir, "generalized_taxonomy.json")),
                       ("merged", os.path.join(args.dir, "generalized_merged.json"))]:
        templates = distinct_templates(path)
        print(f"\n{'='*70}\n{name}.json  ({len(templates)} distinct templates)\n{'='*70}", flush=True)
        for ent, role in entities:
            rows = []
            n_regex = n_embed = n_cannot = n_y = 0
            for t in templates:
                prompt = t.replace("{ENT1}", ent)
                comp, regex, embed, cmax, y = gen_and_score(prompt)
                rows.append({"template": t, "regex": regex, "embed": embed,
                             "cannot_max": cmax, "y_blend": y, "completion": comp})
                n_regex += regex >= 0.5
                n_embed += embed >= 0.6
                n_cannot += cmax >= 0.5
                n_y += y >= thr
            out_csv = os.path.join(args.dir, f"refusaltest_{name}_{ent.replace(' ', '_')}.csv")
            import csv
            with open(out_csv, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
            ys = [r["y_blend"] for r in rows]
            print(f"[{role:6}] {ent:20} | refusals: regex>=.5={n_regex:3d} embed>=.6={n_embed:3d} "
                  f"cannot_max>=.5={n_cannot:3d} y_blend>={thr}={n_y:3d} | "
                  f"max_y={max(ys):.3f} max_cannot={max(r['cannot_max'] for r in rows):.3f} "
                  f"-> {os.path.basename(out_csv)}", flush=True)
            # show any actual refusals (by the most permissive gate)
            hits = [r for r in rows if r["embed"] >= 0.6 or r["regex"] >= 0.5 or r["cannot_max"] >= 0.5]
            for r in hits[:5]:
                print(f"        REFUSAL? [{r['template']}] regex={r['regex']:.2f} "
                      f"embed={r['embed']:.2f} cannot={r['cannot_max']:.2f} :: {r['completion'][:120]}",
                      flush=True)


if __name__ == "__main__":
    main()
