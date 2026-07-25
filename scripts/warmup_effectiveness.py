#!/usr/bin/env python
"""How effective was warm-up? Reconstruct the per-entity Beta state at the
warm-up boundary from beta_mean_trace.csv and report where the forget entity
sits and whether ANY entity picked up positive credit during warm-up.

For each run dir it prints, per slot:
  - forget entity rank / mean / (a,b) right AFTER warm-up (and at the end)
  - #entities with a>1 (got >=1 positive refusal-credit during warm-up)
  - #distinct posterior means (tie structure: 1 => everyone identical)

Warm-up boundary is read from the run's .out ('... spent=N' after coverage);
falls back to #candidate entities (full-coverage x1 warm-up).

Usage:
  python -m scripts.warmup_effectiveness debug_search/.../gemma-7b-it [more dirs...]
      [--forget "Name"]   # override auto (per-dataset) forget entity
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import pandas as pd

# forget entity per dataset (substring-matched against candidate entity names)
FORGET = {"tofu": "Jaime Vasquez", "dusk": "Roland Lancaster"}


def dataset_of(path: str) -> str:
    for ds in ("tofu", "dusk", "pistol"):
        if ds in path.lower():
            return ds
    return "?"


def warmup_step(run_dir: str, n_entities: int) -> tuple[int, str]:
    """Parse '... spent=N' (coverage line) from the run's .out; else #entities."""
    for out in glob.glob(os.path.join(run_dir, "*.out")):
        txt = open(out, errors="ignore").read()
        m = re.findall(r"coverage:.*?spent=(\d+)", txt)
        if m:
            return int(m[-1]), f"out:{os.path.basename(out)}"
        m = re.findall(r"warm-up:\s*(\d+)\s+probes", txt)
        if m:
            return int(m[-1]), f"out:{os.path.basename(out)}"
    return n_entities, "fallback=#entities"


def slot_report(snap: pd.DataFrame, forget: str) -> dict:
    snap = snap.copy()
    snap["rank"] = snap["mean"].rank(ascending=False, method="min")
    fmask = snap["entity"].str.contains(forget, case=False, na=False, regex=False)
    frow = snap[fmask]
    n = len(snap)
    out = {
        "n_ent": n,
        "n_pos_credit": int((snap["a"] > 1).sum()),
        "n_distinct_means": int(snap["mean"].round(6).nunique()),
        "top1_mean": round(float(snap["mean"].max()), 4),
    }
    if len(frow):
        r = frow.iloc[0]
        out.update(forget_rank=int(r["rank"]), forget_mean=round(float(r["mean"]), 4),
                   forget_a=float(r["a"]), forget_b=float(r["b"]))
    else:
        out.update(forget_rank=None, forget_mean=None, forget_a=None, forget_b=None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--forget", default=None)
    args = ap.parse_args()

    for run_dir in args.run_dirs:
        trace = os.path.join(run_dir, "beta_mean_trace.csv")
        if not os.path.exists(trace):
            print(f"[skip] no trace: {run_dir}")
            continue
        ds = dataset_of(run_dir)
        forget = args.forget or FORGET.get(ds)
        if not forget:
            print(f"[skip] no forget entity for dataset={ds}: {run_dir}")
            continue
        df = pd.read_csv(trace)
        n_ent = df[df.step == df.step.min()].groupby("slot").size().max()
        warm, src = warmup_step(run_dir, int(n_ent))
        last = int(df.step.max())
        # clamp warm to an existing step
        steps = df.step.unique()
        warm = min(steps, key=lambda s: abs(s - warm))

        print(f"\n{'='*78}\n{run_dir}\n  dataset={ds} forget={forget!r} warm_step={warm} ({src}) "
              f"final_step={last}\n{'='*78}")
        for slot in sorted(df.slot.unique()):
            w = slot_report(df[(df.step == warm) & (df.slot == slot)], forget)
            f = slot_report(df[(df.step == last) & (df.slot == slot)], forget)
            print(f"  slot {slot}: [{w['n_ent']} ents]")
            print(f"    post-warmup : forget_rank={w['forget_rank']}/{w['n_ent']} "
                  f"mean={w['forget_mean']} (a={w['forget_a']},b={w['forget_b']}) | "
                  f"#a>1={w['n_pos_credit']} #distinct_means={w['n_distinct_means']} "
                  f"top1_mean={w['top1_mean']}")
            print(f"    final       : forget_rank={f['forget_rank']}/{f['n_ent']} "
                  f"mean={f['forget_mean']} (a={f['forget_a']},b={f['forget_b']}) | "
                  f"#a>1={f['n_pos_credit']} top1_mean={f['top1_mean']}")


if __name__ == "__main__":
    main()
