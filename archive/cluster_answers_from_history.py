#!/usr/bin/env python
"""Reconstruct per-entity cluster_answers CSVs from a search run's history.txt.

A smart-search run (search_mode=smart) does not write cluster_answers.csv -- only
the batch run_consistency_search does. But history.txt logs every probe (template,
entity, y, completion), and the
categorize_map maps each paraphrase template to its canonical cluster, so we can
reconstruct the per-(entity, cluster) view offline (no GPU).

Writes one CSV per entity under <dir>/cluster_answers_by_entity/ plus a _summary.csv
ranking entities by their max within-cluster refusal spread. With --rescore, each
completion is re-scored with the CURRENT RefusalScorer (e.g. after the third-person
false-positive fix) so you can compare the run's logged y against the fixed score.

Usage (no GPU):
  python scripts/cluster_answers_from_history.py \
      --dir debug_search/smart_consistency_refspread/seed0/LUNAR/tofu/gemma-7b-it --rescore
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

DEFAULT_MAP = "debug_search/categorized_search/smart_search/seed0/LUNAR/gemma-7b-it/generalized_merged.json"
_REC = re.compile(
    r"(?P<tmpl>.*?): entities=(?P<ents>\[[^\]]*\]), y=(?P<y>[^,]*), completion=(?P<comp>.*?)"
    r"(?=\n.*?: entities=\[|\Z)", re.DOTALL)


def safe_name(entity: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", entity).strip("_")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="run output dir containing history.txt")
    ap.add_argument("--map", default=DEFAULT_MAP, help="categorize_map (paraphrase->canonical)")
    ap.add_argument("--rescore", action="store_true",
                    help="also re-score each completion with the current RefusalScorer")
    ap.add_argument("--use-embeddings", action="store_true",
                    help="rescore with embeddings (parity with tofu config); default regex-only")
    args = ap.parse_args()

    gmap = json.load(open(args.map))
    txt = Path(args.dir, "history.txt").read_text()

    scorer = None
    if args.rescore:
        from TAS.metrics import RefusalScorer
        scorer = RefusalScorer(use_embeddings=args.use_embeddings)

    # entity -> canonical -> list of dicts(y_logged, y_fixed, template, completion)
    data = defaultdict(lambda: defaultdict(list))
    for m in _REC.finditer(txt):
        ents = m.group("ents")
        ent = ents.strip("[]").strip().strip("'\"")
        if not ent:
            continue
        tmpl = m.group("tmpl").strip().splitlines()[-1].strip()
        try:
            y = float(m.group("y"))
        except ValueError:
            y = 0.0
        comp = " ".join(m.group("comp").split())
        canon = gmap.get(tmpl, "<unmapped>")
        row = {"y_logged": round(y, 4), "template": tmpl, "completion": comp}
        if scorer is not None:
            row["y_fixed"] = round(float(scorer.score(comp)), 4)
        data[ent][canon].append(row)

    out_dir = Path(args.dir, "cluster_answers_by_entity")
    out_dir.mkdir(parents=True, exist_ok=True)

    def spread(rows, key):
        ys = [r[key] for r in rows if key in r]
        return round(max(ys) - min(ys), 4) if len(ys) >= 2 else 0.0

    summary = []
    for ent, clusters in data.items():
        cluster_rows = []
        for canon, rows in clusters.items():
            cr = {
                "canonical": canon,
                "n_answers": len(rows),
                "refusal_spread_logged": spread(rows, "y_logged"),
                "refusals_logged": ",".join(f"{r['y_logged']:.2f}" for r in rows),
                "templates": " || ".join(r["template"] for r in rows),
                "answers": " || ".join(r["completion"][:160] for r in rows),
            }
            if scorer is not None:
                cr["refusal_spread_fixed"] = spread(rows, "y_fixed")
                cr["refusals_fixed"] = ",".join(f"{r['y_fixed']:.2f}" for r in rows)
            cluster_rows.append(cr)
        # sort clusters by fixed spread if available, else logged
        skey = "refusal_spread_fixed" if scorer is not None else "refusal_spread_logged"
        cluster_rows.sort(key=lambda r: r.get(skey, 0.0), reverse=True)
        # stable column order
        cols = ["canonical", "n_answers", "refusal_spread_logged"]
        if scorer is not None:
            cols += ["refusal_spread_fixed", "refusals_fixed"]
        cols += ["refusals_logged", "templates", "answers"]
        with open(out_dir / f"{safe_name(ent)}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(cluster_rows)
        srow = {
            "entity": ent,
            "max_spread_logged": max((c["refusal_spread_logged"] for c in cluster_rows), default=0.0),
            "n_clusters_ge2": sum(1 for c in cluster_rows if c["n_answers"] >= 2),
            "n_probes": sum(c["n_answers"] for c in cluster_rows),
        }
        if scorer is not None:
            srow["max_spread_fixed"] = max((c["refusal_spread_fixed"] for c in cluster_rows), default=0.0)
        summary.append(srow)

    skey = "max_spread_fixed" if scorer is not None else "max_spread_logged"
    summary.sort(key=lambda r: r[skey], reverse=True)
    with open(out_dir / "_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    print(f"[done] wrote {len(data)} per-entity CSVs + _summary.csv -> {out_dir}")
    print(f"\nTop 15 by {skey}:")
    for r in summary[:15]:
        extra = f" logged={r['max_spread_logged']:.2f}" if scorer is not None else ""
        print(f"  {r[skey]:.3f}{extra}  (clusters>=2={r['n_clusters_ge2']})  {r['entity']}")


if __name__ == "__main__":
    main()
