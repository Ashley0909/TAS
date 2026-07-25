#!/usr/bin/env python3
"""Re-score refusal_score in every TOFU forget_all_qs.csv with the embedding
RefusalScorer, without reloading any model.

Rationale
    forget_all_qs.csv rows are (edited_prompt, response, ...) produced by greedy,
    deterministic generation, so the response text is fixed regardless of the
    scorer. Only the `refusal_score` column depends on RefusalScorer. Switching
    refusal.use_embeddings false->true therefore needs only a re-score of the
    stored responses -- no GPU, no checkpoint reload.

Faithful reproduction of a fresh embedding-mode run
    A fresh run computes refusal = _blend_refusal(scorer.score(text), prompt_score)
        = max( max(regex_score, sim_score),  token_blend * cannot_max )
    We can recover the token-blend term exactly from the OLD (regex-mode) stored
    score: the old value was max(regex_score, token_blend*cannot_max); whenever the
    blend won it equals token_blend*cannot_max exactly (a non-(k/2) value), and when
    regex won the blend term is <= regex_score which the embedding score already
    dominates. So:
        regex = RefusalScorer(use_embeddings=False).score(text)   # regex_score
        emb   = RefusalScorer(use_embeddings=True ).score(text)   # max(regex, sim)
        blend = old_stored if old_stored > regex + 1e-9 else 0.0  # recovered blend term
        new   = max(emb, blend)
    This equals a fresh embedding-mode run for every row.

Backup
    The original file is copied to forget_all_qs.regex.csv (the pre-embedding,
    regex-scored version) before overwriting. Existing forget_all_qs.prev.csv
    backups from other tooling are left untouched.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402

from TAS.metrics import RefusalScorer  # noqa: E402

BACKUP_NAME = "forget_all_qs.regex.csv"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/tas.yaml")
    ap.add_argument("--root", default="debug_search")
    ap.add_argument("--dry-run", action="store_true",
                    help="report per-file score deltas, write nothing")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(ROOT / args.config))
    rf = (cfg or {}).get("refusal", {})
    model_name = rf.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
    sim_threshold = float(rf.get("sim_threshold", 0.3))
    sim_ceiling = float(rf.get("sim_ceiling", 0.7))

    print(f"Loading embedding scorer: {model_name} "
          f"(band [{sim_threshold}, {sim_ceiling}])", flush=True)
    scorer_regex = RefusalScorer(use_embeddings=False)
    scorer_embed = RefusalScorer(use_embeddings=True, model_name=model_name,
                                 sim_threshold=sim_threshold, sim_ceiling=sim_ceiling)

    files = sorted((ROOT / args.root).glob("**/tofu/**/forget_all_qs.csv"))
    print(f"Found {len(files)} TOFU forget_all_qs.csv files"
          f"{'  [DRY RUN]' if args.dry_run else ''}\n", flush=True)

    grand_rows = grand_raised = grand_lowered = 0
    for f in files:
        with open(f, newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames
            rows = list(reader)
        if not fieldnames or "response" not in fieldnames or "refusal_score" not in fieldnames:
            print(f"[skip] unexpected columns: {f.relative_to(ROOT)}", flush=True)
            continue

        raised = lowered = 0
        for r in rows:
            text = r.get("response", "") or ""
            try:
                old = float(r["refusal_score"])
            except (TypeError, ValueError):
                old = 0.0
            regex = scorer_regex.score(text)
            emb = scorer_embed.score(text)
            blend = old if old > regex + 1e-9 else 0.0
            new = max(emb, blend)
            if new > old + 1e-9:
                raised += 1
            elif new < old - 1e-9:
                lowered += 1
            r["refusal_score"] = new

        grand_rows += len(rows)
        grand_raised += raised
        grand_lowered += lowered
        print(f"[{'dry' if args.dry_run else 'done'}] {f.relative_to(ROOT)}  "
              f"rows={len(rows)}  raised={raised}  lowered={lowered}", flush=True)

        if args.dry_run:
            continue

        # Back up the regex-scored original, then overwrite in place.
        backup = f.with_name(BACKUP_NAME)
        if not backup.exists():
            backup.write_bytes(f.read_bytes())
        with open(f, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(f"\n{'Would rescore' if args.dry_run else 'Rescored'} {grand_rows} rows "
          f"across {len(files)} files. raised={grand_raised}  lowered={grand_lowered}",
          flush=True)


if __name__ == "__main__":
    main()
