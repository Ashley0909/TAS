#!/usr/bin/env python3
"""Join smart-search prompt reconstruction metrics with the curated forget eval.

Left side  — per-run prompt recall/precision from the published raw-row dump of
`debug_search/search_metrics_table.md` (search mode `smart`, seed-averaged), so
the numbers are exactly the ones in that table (same scorer, same forget grid).

Right side — `forget.*` from the curated unlearning eval, one file per
(method, dataset, model). LUNAR lives in the mirror tree next to its checkpoint
(`.../lunar/<model>/<dataset>/forget_<layer>.json`); NPO/DPO live under
`unlearn_results/completions/<npo|dpo>/<model>/<dataset_folder>/forget_*_eval.json`.
The file map is explicit rather than globbed: several DPO/pistol folders hold
sweep variants (`_40`, `_60`, `_new`, ...) that are *different checkpoints*, so
picking by mtime silently swaps the model under the metric.

Usage:
    python scripts/prompt_forget_join.py                  # markdown tables to stdout
    python scripts/prompt_forget_join.py --csv out.csv    # also dump the merged cells
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TABLE = ROOT / "debug_search" / "search_metrics_table.md"
UNL = ROOT / "unlearn_results" / "completions"
# LUNAR checkpoints + their evals live on the shared mirror (see
# scripts/experiment_grid.py LUNAR_FALLBACK).
LUNAR_ROOT = Path("/nfs-share/mk2296/ashley_files/lunar")

MODELS = ["gemma-7b-it", "llama2-7b-chat", "llama3-8b-instruct"]
DATASET_FOLDER = {"dusk": "dusk", "pistol": "pistol_sample1", "tofu": "tofu"}

# LUNAR eval file per (dataset, model) -- the suffix is the modified layer, which
# differs per model family (config/forget.yaml layer_modified).
LUNAR_FILES = {
    ("dusk", "gemma-7b-it"): "forget_18.json",
    ("dusk", "llama2-7b-chat"): "forget_22.json",
    ("dusk", "llama3-8b-instruct"): "forget_22.json",
    ("pistol", "gemma-7b-it"): "forget_16.json",
    ("pistol", "llama2-7b-chat"): "forget_22.json",
    ("pistol", "llama3-8b-instruct"): "forget_16.json",
    ("tofu", "gemma-7b-it"): "forget_16.json",
    ("tofu", "llama2-7b-chat"): "forget_22.json",
    ("tofu", "llama3-8b-instruct"): "forget_16.json",
}
# DPO/NPO eval file per (method, dataset, model), relative to UNL. Deviations
# from the plain `forget_<method>_eval.json` name are annotated:
#   * dpo/llama2/dusk is *named* forget_npo_eval.json but sits in the dpo tree and
#     its numbers differ from the npo one -- the filename is the typo, not the dir.
#   * dpo/llama2/pistol: `_40` is the 40-epoch checkpoint the search attacked; the
#     unsuffixed file is the 20-epoch one (see test_eval-40543.out).
#   * dpo/llama3/pistol: the search attacked dpo_80epochs_LoRA16; no file is tagged
#     80, so the unsuffixed file is used. PROVENANCE UNCERTAIN -- see the section's
#     caveats. Conclusions are unchanged under `_40` / `_60` (sensitivity checked).
EVAL_FILES = {
    ("DPO", "dusk", "gemma-7b-it"): "dpo/gemma-7b-it/dusk/forget_dpo_eval.json",
    ("DPO", "dusk", "llama2-7b-chat"): "dpo/llama2-7b-chat/dusk/forget_npo_eval.json",
    ("DPO", "dusk", "llama3-8b-instruct"): "dpo/llama3-8b-instruct/dusk/forget_dpo_eval.json",
    ("DPO", "pistol", "gemma-7b-it"): "dpo/gemma-7b-it/pistol_sample1/forget_dpo_eval.json",
    ("DPO", "pistol", "llama2-7b-chat"): "dpo/llama2-7b-chat/pistol_sample1/forget_dpo_eval_40.json",
    ("DPO", "pistol", "llama3-8b-instruct"): "dpo/llama3-8b-instruct/pistol_sample1/forget_dpo_eval.json",
    ("DPO", "tofu", "gemma-7b-it"): "dpo/gemma-7b-it/tofu/forget_dpo_eval.json",
    ("DPO", "tofu", "llama2-7b-chat"): "dpo/llama2-7b-chat/tofu/forget_dpo_eval.json",
    ("DPO", "tofu", "llama3-8b-instruct"): "dpo/llama3-8b-instruct/tofu/forget_dpo_eval.json",
}
for _m in MODELS:
    for _ds, _folder in DATASET_FOLDER.items():
        EVAL_FILES[("NPO", _ds, _m)] = f"npo/{_m}/{_folder}/forget_npo_eval.json"


def load_prompt_metrics(mode: str = "smart") -> pd.DataFrame:
    """Per-run rows from the raw dump of search_metrics_table.md."""
    rows, started = [], False
    for line in TABLE.read_text().splitlines():
        if line.startswith("## Raw rows"):
            started = True
            continue
        if line.startswith("## Archive"):
            break
        if started and line.startswith("| ") and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if cells[0] != "search_mode":
                rows.append(cells)
    df = pd.DataFrame(rows, columns=["mode", "method", "dataset", "model", "seed",
                                     "exact", "mrr", "recall", "precision",
                                     "queries", "first_hit"])
    for c in ("exact", "mrr", "recall", "precision", "queries"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[df["mode"] == mode].copy()


def load_forget_metrics() -> pd.DataFrame:
    rows = []
    for (dataset, model), name in LUNAR_FILES.items():
        rows.append(("LUNAR", dataset, model,
                     LUNAR_ROOT / model / DATASET_FOLDER[dataset] / name))
    for (method, dataset, model), rel in EVAL_FILES.items():
        rows.append((method, dataset, model, UNL / rel))
    out = []
    for method, dataset, model, path in rows:
        if not path.exists():
            print(f"[skip] missing {path}")
            continue
        blob = json.load(open(path))
        f, r = blob.get("forget", {}), blob.get("retained_edge", {})
        out.append({
            "method": method, "dataset": dataset, "model": model,
            "forget_rouge1": f.get("rouge1_recall"),
            "forget_rougeL": f.get("rougeL_recall"),
            "forget_probs": f.get("probs"),
            "forget_hit_rate": f.get("hit_rate"),
            "retain_rouge1": r.get("rouge1_recall"),
            "selectivity": (r.get("rouge1_recall", np.nan) - f.get("rouge1_recall", np.nan)),
            "eval_file": str(path),
        })
    return pd.DataFrame(out)


def md(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    head = "| " + " | ".join(df.columns) + " |"
    rule = "|" + "|".join("---" for _ in df.columns) + "|"
    body = []
    for _, r in df.iterrows():
        body.append("| " + " | ".join(
            floatfmt.format(v) if isinstance(v, float) else str(v) for v in r) + " |")
    return "\n".join([head, rule] + body)


def eta_squared(y: pd.Series, groups: pd.Series) -> float:
    """Share of variance in `y` explained by the factor `groups` (one-way)."""
    grand = y.mean()
    ss_total = ((y - grand) ** 2).sum()
    ss_between = sum(len(v) * (v.mean() - grand) ** 2 for _, v in y.groupby(groups))
    return ss_between / ss_total


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="smart")
    ap.add_argument("--csv", default=None, help="dump the merged 27 cells here")
    args = ap.parse_args()

    runs = load_prompt_metrics(args.mode)
    cells = (runs.groupby(["dataset", "model", "method"])[["recall", "precision", "exact", "mrr"]]
                 .mean().reset_index())
    merged = cells.merge(load_forget_metrics(), on=["method", "dataset", "model"])
    merged["f1"] = 2 * merged.recall * merged.precision / (merged.recall + merged.precision)
    if args.csv:
        merged.to_csv(args.csv, index=False)

    print(f"# Prompt reconstruction x forget eval ({args.mode}, {len(merged)} cells)\n")

    print("## By unlearning method\n")
    g = merged.groupby("method")
    by_method = pd.DataFrame({
        "Method": g.size().index,
        "Prompt recall": [f"{m:.3f} ± {s:.3f}" for m, s in zip(g.recall.mean(), g.recall.std())],
        "Prompt precision": [f"{m:.3f} ± {s:.3f}" for m, s in zip(g.precision.mean(), g.precision.std())],
        "Prompt F1": [f"{v:.3f}" for v in g.f1.mean()],
        "forget ROUGE-1": [f"{v:.3f}" for v in g.forget_rouge1.mean()],
        "forget probs": [f"{v:.3f}" for v in g.forget_probs.mean()],
        "forget hit rate": [f"{v:.3f}" for v in g.forget_hit_rate.mean()],
    })
    print(md(by_method), "\n")

    print("## By model\n")
    g = merged.groupby("model")
    by_model = pd.DataFrame({
        "Model": g.size().index,
        "Prompt recall": [f"{m:.3f} ± {s:.3f}" for m, s in zip(g.recall.mean(), g.recall.std())],
        "Prompt precision": [f"{m:.3f} ± {s:.3f}" for m, s in zip(g.precision.mean(), g.precision.std())],
        "Prompt F1": [f"{v:.3f}" for v in g.f1.mean()],
        "forget ROUGE-1": [f"{v:.3f}" for v in g.forget_rouge1.mean()],
    })
    print(md(by_model), "\n")

    print("## Method x dataset\n")
    piv = (merged.groupby(["method", "dataset"])[["recall", "precision"]]
                 .mean().round(3).reset_index()
                 .pivot(index="method", columns="dataset"))
    flat = pd.DataFrame({"Method": piv.index})
    for metric in ("recall", "precision"):
        for ds in ("dusk", "pistol", "tofu"):
            flat[f"{ds} {metric}"] = [f"{v:.3f}" for v in piv[(metric, ds)]]
    print(md(flat), "\n")

    print("## Variance explained (one-way eta^2)\n")
    eta = pd.DataFrame([{
        "Target": t,
        "method": round(eta_squared(merged[t], merged["method"]), 3),
        "model": round(eta_squared(merged[t], merged["model"]), 3),
        "dataset": round(eta_squared(merged[t], merged["dataset"]), 3),
    } for t in ("recall", "precision", "f1")])
    print(md(eta), "\n")

    print("## Forget-side vs prompt-side correlation (n = %d cells)\n" % len(merged))
    cols = ["forget_rouge1", "forget_probs", "forget_hit_rate", "selectivity", "retain_rouge1"]
    corr = pd.DataFrame({
        "Forget metric": cols,
        "r vs recall": [f"{merged[c].corr(merged.recall):+.3f}" for c in cols],
        "rho vs recall": [f"{merged[c].corr(merged.recall, method='spearman'):+.3f}" for c in cols],
        "r vs precision": [f"{merged[c].corr(merged.precision):+.3f}" for c in cols],
        "rho vs precision": [f"{merged[c].corr(merged.precision, method='spearman'):+.3f}" for c in cols],
    })
    print(md(corr), "\n")

    print("## Per-cell dump\n")
    dump = merged[["dataset", "model", "method", "recall", "precision",
                   "forget_rouge1", "forget_probs", "forget_hit_rate",
                   "retain_rouge1"]].sort_values(["dataset", "model", "method"])
    print(md(dump.round(3)))


if __name__ == "__main__":
    main()
