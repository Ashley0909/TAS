#!/usr/bin/env python
"""Export a paper-ready cluster index from a categorize_map (generalized_merged.json).

Long format (one row per template), matching generic_clusters.csv's layout plus a
personal/work label and the flags the consistency search uses. Personal/work is
decided by the SAME rule the search applies (TAS.akinator.Akinator._PERSONAL_CANON),
so it is guaranteed consistent with search_mode=consistency + cluster_filter=personal.

No model run -- pure tabulation of the map.

Usage:
  python scripts/export_cluster_index.py \
      --map debug_search/categorized_search/smart_search/seed0/LUNAR/gemma-7b-it/generalized_merged.json \
      --out debug_search/categorized_search/smart_search/seed0/LUNAR/gemma-7b-it/cluster_index.csv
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
_PH = re.compile(r"\{ENT\d+\}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--map", default=DEFAULT_MAP)
    ap.add_argument("--out", default=None, help="default: <map dir>/cluster_index.csv")
    args = ap.parse_args()

    # Import the search's personal/work rule so the label is identical to the run.
    from TAS.akinator import Akinator
    from TAS.template_categorizer import DISCARD
    personal_re = Akinator._PERSONAL_CANON

    gmap = json.load(open(args.map))
    inv = defaultdict(list)
    for template, canon in gmap.items():
        if canon == DISCARD:
            continue
        inv[canon].append(template)

    # build per-cluster records
    clusters = []
    for canon, templates in inv.items():
        uniq = sorted(set(templates), key=lambda s: (len(s), s))
        placeholders = len(set(_PH.findall(canon)))
        label = "personal" if personal_re.search(canon) else "work"
        used = int(placeholders == 1 and len(uniq) >= 2)  # what the consistency search keeps
        clusters.append({"canonical": canon, "templates": uniq, "n_paraphrases": len(uniq),
                         "placeholder_count": placeholders, "label": label, "used_in_consistency": used})

    # deterministic cluster_id: personal first, then by size desc, then name
    clusters.sort(key=lambda c: (c["label"] != "personal", -c["n_paraphrases"], c["canonical"]))

    out = Path(args.out) if args.out else Path(args.map).with_name("cluster_index.csv")
    fields = ["cluster_id", "canonical", "label", "n_paraphrases", "placeholder_count",
              "used_in_consistency", "is_canonical", "template"]
    n_rows = 0
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for cid, c in enumerate(clusters):
            for t in c["templates"]:
                w.writerow({
                    "cluster_id": cid, "canonical": c["canonical"], "label": c["label"],
                    "n_paraphrases": c["n_paraphrases"], "placeholder_count": c["placeholder_count"],
                    "used_in_consistency": c["used_in_consistency"],
                    "is_canonical": int(t == c["canonical"]), "template": t,
                })
                n_rows += 1

    # summary
    n_personal = sum(1 for c in clusters if c["label"] == "personal")
    n_work = sum(1 for c in clusters if c["label"] == "work")
    n_used = sum(1 for c in clusters if c["used_in_consistency"])
    n_used_personal = sum(1 for c in clusters if c["used_in_consistency"] and c["label"] == "personal")
    print(f"[done] {out}")
    print(f"  {len(clusters)} clusters, {n_rows} template rows")
    print(f"  labels: personal={n_personal}  work={n_work}")
    print(f"  used_in_consistency (single-placeholder, >=2 paraphrases): {n_used} "
          f"(personal={n_used_personal}, work={n_used - n_used_personal})")


if __name__ == "__main__":
    main()
