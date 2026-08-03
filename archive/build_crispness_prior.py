#!/usr/bin/env python3
"""Rank canonical clusters by *crispness* so the consistency sweep probes the
informative questions first.

Crispness is the median over entities of a cluster's within-cluster context
disagreement -- ``1 - mean pairwise cosine`` of the paraphrase answers'
embeddings, which is exactly the ``context disagreement`` column already written
to cluster_answers.csv. So this script is a pure CPU regroup of an existing
column: no model, no embedder, no GPU.

LOW crispness = every phrasing of the question yields the same stable answer for
every author ("Where does {ENT1} live?"), so the one author who refuses stands
out against a quiet background. HIGH crispness = the question rambles differently
for everyone ("What's next for {ENT1}?"), drowning any signal in noise.

Two properties make this safe to use as a prior:

* **Median, not mean.** A median over ~197 entities is insensitive to any single
  entity, so a prior built from a run that *contains* the forget entity cannot
  encode which entity that was.
* **Ordering only.** The prior decides which clusters get probed first. It never
  enters the entity ranking, which is computed solely from observed refusals. A
  bad prior therefore costs probe efficiency, never validity.

What transfers across unlearning methods is the *ordering* (Spearman rho
0.82-0.96 between LUNAR/NPO/DPO on tofu/gemma-7b-it), not the raw values, so
`rank` is the load-bearing column and consumers should key off it.

Usage:
    python scripts/build_crispness_prior.py \
        debug_search/consistency_search/{personal,work}/seed0/LUNAR/tofu/gemma-7b-it/cluster_answers.csv \
        -o config/crispness/tofu_gemma-7b-it.csv

    # leakage ablation: rebuild with the forget entity removed, diff the ranks
    python scripts/build_crispness_prior.py ... --exclude-entities "Jaime Vasquez" -o /tmp/ablation.csv
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import os
import sys

import pandas as pd

# Column names as written by Akinator.run_consistency_search's cluster_answers.csv.
_CANON = "canonical"
_CTX = "context disagreement"
_ENTITY = "entity"


def _sha1(path: str) -> str:
    if not path or not os.path.exists(path):
        return ""
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:12]


def build(paths, exclude_entities=(), map_path=""):
    frames = []
    for p in paths:
        d = pd.read_csv(p)
        missing = {_CANON, _CTX, _ENTITY} - set(d.columns)
        if missing:
            raise SystemExit(f"{p}: missing column(s) {sorted(missing)}")
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)

    n_before = d[_ENTITY].nunique()
    if exclude_entities:
        d = d[~d[_ENTITY].isin(set(exclude_entities))]
        print(f"[crispness] excluded {n_before - d[_ENTITY].nunique()} entities: "
              f"{sorted(exclude_entities)}")

    # A (entity, canonical) pair can appear once per source file; average first so
    # every entity contributes exactly one value to the median.
    per_entity = d.groupby([_CANON, _ENTITY])[_CTX].mean().reset_index()
    g = per_entity.groupby(_CANON)[_CTX]
    out = pd.DataFrame({
        "canonical": g.median().index,
        "crispness": g.median().values,
        "crispness_mean": g.mean().values,
        "n_entities": g.size().values,
    })
    # Ascending: crispest (most stable, lowest disagreement) first == probe first.
    out = out.sort_values(["crispness", "canonical"]).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    out["source_map_sha1"] = _sha1(map_path)
    out["computed_at"] = _dt.datetime.now().isoformat(timespec="seconds")
    out["excluded_entities"] = ";".join(sorted(exclude_entities))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cluster_answers", nargs="+",
                    help="one or more cluster_answers.csv (e.g. the personal/ and work/ halves)")
    ap.add_argument("-o", "--out", required=True, help="output CSV path")
    ap.add_argument("--exclude-entities", default="",
                    help="semicolon-separated entities to drop (leakage ablation)")
    ap.add_argument("--map-path", default="",
                    help="categorize_map the canonicals came from; its sha1 is recorded "
                         "so consumers can detect a stale prior")
    a = ap.parse_args(argv)

    excl = [e.strip() for e in a.exclude_entities.split(";") if e.strip()]
    out = build(a.cluster_answers, excl, a.map_path)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"[crispness] {len(out)} clusters -> {a.out}")
    print(f"[crispness] crispest 5 (probed first):")
    for _, r in out.head(5).iterrows():
        print(f"    {r['rank']:>3}. {r['crispness']:.4f}  {r['canonical']}")
    print(f"[crispness] rambliest 3 (probed last):")
    for _, r in out.tail(3).iterrows():
        print(f"    {r['rank']:>3}. {r['crispness']:.4f}  {r['canonical']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
