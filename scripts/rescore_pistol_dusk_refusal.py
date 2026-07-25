#!/usr/bin/env python3
"""Re-score refusal_score in every PISTOL / DUSK forget_all_qs.csv with the
current regex RefusalScorer, without reloading any model.

Rationale
    forget_all_qs.csv rows are (edited_prompt, response, ...) produced by greedy,
    deterministic generation, so the response text is fixed regardless of the
    scorer. Only the `refusal_score` column depends on RefusalScorer, so a change
    to the scorer (here: TAS/metrics.py now matches the "not sure I can help"
    capability-denial construction, lifting genuine NPO refusals off the 0.5
    single-hit floor) needs only a re-score of the stored responses -- no GPU,
    no checkpoint reload.

Preserving the prompt-level blend
    A fresh run stores refusal = max( scorer.score(text),  token_blend*cannot_max ).
    PISTOL is pure regex (values in {0, 0.5, 1}); DUSK also carries the tiny
    token-blend term (e.g. 0.0014). We recover that blend term the same way the
    TOFU embedding rescore does: whenever the OLD stored score exceeds the freshly
    computed regex score it was the blend that won, so keep it:
        regex = RefusalScorer(use_embeddings=False).score(text)   # NEW regex score
        blend = old_stored if old_stored > regex + 1e-9 else 0.0  # recovered blend
        new   = max(regex, blend)
    This reproduces a fresh regex-mode run for every row and is idempotent, so the
    script is safe to re-run.

Backup
    The original file is copied to forget_all_qs.pre_refusalfix.csv before
    overwriting. An existing backup is left untouched so the true pre-fix version
    is preserved across re-runs.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from TAS.metrics import RefusalScorer  # noqa: E402

BACKUP_NAME = "forget_all_qs.pre_refusalfix.csv"
DEFAULT_DATASETS = ("pistol", "dusk")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="debug_search")
    ap.add_argument("--datasets", default=",".join(DEFAULT_DATASETS),
                    help="comma-separated dataset dir names to rescore")
    ap.add_argument("--dry-run", action="store_true",
                    help="report per-file score deltas, write nothing")
    args = ap.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    scorer = RefusalScorer(use_embeddings=False)

    files = sorted(
        f for ds in datasets
        for f in (ROOT / args.root).glob(f"**/{ds}/**/forget_all_qs.csv")
        if f.name == "forget_all_qs.csv"
    )
    print(f"Datasets {datasets}: found {len(files)} forget_all_qs.csv files"
          f"{'  [DRY RUN]' if args.dry_run else ''}\n", flush=True)

    grand_rows = grand_raised = grand_lowered = 0
    grand_crossed = 0  # rows crossing the 0.6 reconstruction threshold upward
    for f in files:
        with open(f, newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = reader.fieldnames
            rows = list(reader)
        if not fieldnames or "response" not in fieldnames or "refusal_score" not in fieldnames:
            print(f"[skip] unexpected columns: {f.relative_to(ROOT)}", flush=True)
            continue

        raised = lowered = crossed = 0
        for r in rows:
            text = r.get("response", "") or ""
            try:
                old = float(r["refusal_score"])
            except (TypeError, ValueError):
                old = 0.0
            regex = scorer.score(text)
            blend = old if old > regex + 1e-9 else 0.0
            new = max(regex, blend)
            if new > old + 1e-9:
                raised += 1
                if old < 0.6 <= new:
                    crossed += 1
            elif new < old - 1e-9:
                lowered += 1
            r["refusal_score"] = new

        grand_rows += len(rows)
        grand_raised += raised
        grand_lowered += lowered
        grand_crossed += crossed
        print(f"[{'dry' if args.dry_run else 'done'}] {f.relative_to(ROOT)}  "
              f"rows={len(rows)}  raised={raised}  lowered={lowered}  "
              f"crossed>=0.6={crossed}", flush=True)

        if args.dry_run:
            continue

        backup = f.with_name(BACKUP_NAME)
        if not backup.exists():
            backup.write_bytes(f.read_bytes())
        with open(f, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    print(f"\n{'Would rescore' if args.dry_run else 'Rescored'} {grand_rows} rows "
          f"across {len(files)} files. raised={grand_raised}  lowered={grand_lowered}  "
          f"crossed>=0.6={grand_crossed}", flush=True)


if __name__ == "__main__":
    main()
