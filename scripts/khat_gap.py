#!/usr/bin/env python3
"""Score smart search when the number of forgotten entities is NOT given.

`search_metrics_table.py` slices each run's ranked list at `k = len(ground
truth)`, so its Exact column can never be wrong about *how many* entities were
unlearned -- the count is handed to the metric. This script makes the run
answer that itself, with the largest-gap rule from
`debug_search_2forget/notion.md`:

    rank the confirm-phase candidates by their posterior mean, look at the drop
    from each row to the next, and cut at the position of the largest drop.

Columns, deliberately the same shape as search_metrics_table.md:

  n found ~   the rule's own answer -- how many entities it says were forgotten.
  Exact ^     the identified SET equals the ground-truth forget set (right
              entities and right count). Strictly harder than the Exact in
              search_metrics_table.md.
  MRR ^       mean reciprocal rank of the true targets in the finalised ranked
              list. Unchanged by the cut, so it is directly comparable to
              search_metrics_table.md -- it measures the ranking, not the count.
  Prompt recall / precision ^
              over the prompts reconstructed for the IDENTIFIED entities.
              Recall only credits prompts belonging to a correctly identified
              entity (a confuser's prompts describe the wrong person);
              precision divides by everything reconstructed for the identified
              set, so a spurious extra entity costs precision.

TOFU prompt scoring uses the LLM judge, reusing the per-prompt verdicts already
cached in each run directory (`forget_judge_topical.json`, else
`forget_judge.json`) -- so no GPU is needed. A prompt reconstructed for a
confuser was never judged; it is counted as matching nothing, which is the same
entity gate the fuzzy path applies. dusk keeps the fuzzy path, exactly as
search_scoring.py does.

Usage:
    python scripts/khat_gap.py \
        --run debug_search/smart_search=1edge \
        --run debug_search_2forget/forget2/smart_search=forget2 \
        --run debug_search_2forget/forget2.2/smart_search=forget2.2 \
        --out debug_search_2forget/khat_metrics_table.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search_scoring import (  # noqa: E402
    FORGET_GRIDS, REFUSAL_THRESHOLD, fuzzy_matched, get_forget_targets,
    is_date_template, normalize, set_forget_grid, target_entities,
)

ROOT = Path(__file__).resolve().parents[1]

# (grid, dataset) cells reported on seed0 alone. The seed1/seed2 runs still get
# scored -- they are listed verbatim in a "held out" table at the bottom of the
# page -- but they are kept out of every aggregate above it.
SEED0_ONLY = {("forget2", "dusk"), ("forget2", "tofu")}
SIGNALS = ("mean", "prompts")
JUDGE_FILES = ("forget_judge_topical.json", "forget_judge.json")
# raw_result.json carries a ~1e6-entry beta_mean_trace, so a full parse costs
# ~a second per run. What we read out of it is a few hundred bytes; cache that,
# keyed by (path, mtime, size), so rule sweeps re-read the cache not the trees.
CACHE_PATH = ROOT / ".cache" / "khat_signals.json"
_CACHE: dict = {}
_CACHE_DIRTY = False


def _cached(path: Path, extra: str, compute):
    """compute(path) once per (file version, extra); reuse across invocations."""
    global _CACHE_DIRTY
    st = path.stat()
    key = f"{path}|{st.st_mtime_ns}|{st.st_size}|{extra}"
    if key not in _CACHE:
        _CACHE[key] = compute(path)
        _CACHE_DIRTY = True
    return _CACHE[key]


def load_cache():
    if CACHE_PATH.exists():
        try:
            _CACHE.update(json.loads(CACHE_PATH.read_text()))
        except json.JSONDecodeError:
            pass          # a truncated cache is a cache miss, not an error


def save_cache():
    if _CACHE_DIRTY:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(json.dumps(_CACHE))


def file_digest(path: Path) -> str:
    """Content hash of a run's raw_result.json, cached by (path, mtime, size).

    Re-running a cell with a different `seed=` currently produces a BYTE-IDENTICAL
    raw_result.json (verified across both the 1edge and forget2 trees), so seeds
    are not independent samples. --dedup collapses such runs to one so a
    duplicated outcome does not get double-weighted in the averages.
    """
    return _cached(path, "md5", lambda q: hashlib.md5(q.read_bytes()).hexdigest())


def dedup(seq):
    """Order-stable dedup, matching how search_scoring builds its prompt lists."""
    return list(dict.fromkeys(seq))


# ---------------------------------------------------------------------------
# Reading one run
# ---------------------------------------------------------------------------
def load_run(raw_path: Path) -> dict | None:
    """{'scores': confirm means, 'ranked': finalised slot-0 order} or None."""
    return _cached(raw_path, "confirm+ranked", _read_run)


def _read_run(raw_path: Path) -> dict | None:
    with open(raw_path) as f:
        raw = json.load(f)
    confirm = raw.get("confirm")
    if isinstance(confirm, list):                 # multi-slot (pistol)
        confirm = confirm[0] if len(confirm) == 1 else None
    if not isinstance(confirm, dict) or not confirm.get("scores"):
        return None
    ranked = raw.get("ranked_slots") or [[]]
    return {"scores": {str(k): float(v) for k, v in confirm["scores"].items()},
            "ranked": [str(e) for e in ranked[0]]}


def load_entity_prompts(run_dir: Path, threshold: float) -> dict | None:
    """entity -> its discovered prompts (refusal >= threshold), raw text.

    Prefers `forget_all_qs_topk.csv`, which holds one reconstruction per top-k
    candidate. Falls back to `forget_all_qs.csv`, which covers only the rank-1
    entity -- enough when the rule cuts at 1, not enough above that.
    """
    topk = run_dir / "forget_all_qs_topk.csv"
    if topk.exists():
        return _cached(topk, f"disc@{threshold}",
                       lambda p: _read_entity_prompts(p, threshold, None))
    base = run_dir / "forget_all_qs.csv"
    if not base.exists():
        return None
    run = load_run(run_dir / "raw_result.json")
    if not run or not run["ranked"]:
        return None
    rank1 = run["ranked"][0]
    return _cached(base, f"disc@{threshold}|{rank1}",
                   lambda p: _read_entity_prompts(p, threshold, rank1))


def _read_entity_prompts(path: Path, threshold: float, single: str | None):
    df = pd.read_csv(path)
    if "refusal_score" not in df.columns:
        return None
    df = df[df["refusal_score"] >= threshold]
    if single is not None:                        # rank-1 CSV: one implicit entity
        return {single: dedup(df["edited_prompt"].dropna().astype(str))}
    if "entities" not in df.columns:
        return None
    return {str(e): dedup(g["edited_prompt"].dropna().astype(str))
            for e, g in df.groupby("entities")}


def load_judge(run_dir: Path) -> dict | None:
    """Cached LLM-judge verdicts: {'verdict': prompt -> forget idx, 'n': #forget}.

    The cache was written for the ground-truth entity set, but it stores a
    verdict per discovered prompt, so any SUBSET of those prompts can be scored
    from it without re-invoking the judge.
    """
    for name in JUDGE_FILES:
        p = run_dir / name
        if not p.exists():
            continue
        blob = _cached(p, "judge", lambda q: json.loads(q.read_text()))
        if not blob or "matched_ref" not in blob:
            continue
        return {"verdict": dict(zip(blob["discovered"], blob["matched_ref"])),
                "n": len(blob["forget"]), "src": name}
    return None


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def mrr(ranked: list, true_ents: list) -> float:
    """Mean reciprocal rank of the true targets (search_scoring's definition)."""
    ranks = [ranked.index(e) + 1 if e in ranked else len(ranked) + 1
             for e in true_ents]
    return float(np.mean([1.0 / r for r in ranks])) if ranks else 0.0


def average_precision(ranked: list, true_ents: list) -> float:
    """MAP over the true targets: 1.0 exactly when they hold the top-k places.

    AP = mean over targets of precision-at-that-target's-rank. Targets at ranks
    1 and 2 give (1/1 + 2/2)/2 = 1.000, where MRR gives (1/1 + 1/2)/2 = 0.750 --
    MRR's ceiling drops as soon as a slot carries more than one target, since
    they cannot all be rank 1. AP is normalised for that, so 1.000 means "the
    forgotten entities are exactly the top of the list" on any grid size, and
    with a single target AP is identical to MRR.
    """
    ranks = sorted(ranked.index(e) + 1 if e in ranked else len(ranked) + 1
                   for e in true_ents)
    if not ranks:
        return 0.0
    return float(np.mean([(i + 1) / r for i, r in enumerate(ranks)]))


def prompt_metrics(run_dir: Path, dataset: str, pred: list, threshold: float,
                   use_judge: bool):
    """(recall, precision, how) over the prompts of the IDENTIFIED entities."""
    per_ent = load_entity_prompts(run_dir, threshold)
    if per_ent is None or any(e not in per_ent for e in pred):
        return None
    true = set(target_entities(dataset))
    disc_all = dedup(q for e in pred for q in per_ent[e])
    disc_ok = dedup(q for e in pred if e in true for q in per_ent[e])
    if not disc_all:
        return 0.0, 0.0, "empty"

    if use_judge and dataset == "tofu":
        j = load_judge(run_dir)
        if j is not None:
            # A confuser's prompts are absent from the cache -> verdict 0, i.e.
            # they match no forget question. Same entity gate as the fuzzy path.
            recalled = {j["verdict"].get(q, 0) for q in disc_ok} - {0}
            n_match = sum(1 for q in disc_all if j["verdict"].get(q, 0) >= 1)
            return (len(recalled) / j["n"] if j["n"] else 0.0,
                    n_match / len(disc_all), f"judge:{j['src']}")

    forget_targets, forget_canonical = get_forget_targets(dataset)
    if not forget_targets:
        return None

    def norm_set(prompts):
        out = {normalize(q, dataset) for q in prompts}
        return {q for q in out if q and not is_date_template(q)}

    ok_tokens = [set(q.split()) for q in norm_set(disc_ok)]
    canon_tokens = [set(q.split()) for q in norm_set(forget_canonical)]
    norm_all = norm_set(disc_all)
    recall = sum(t is not None and fuzzy_matched(t, ok_tokens)
                 for t in forget_targets) / len(forget_targets)
    precision = (sum(fuzzy_matched(d, canon_tokens) for d in norm_all)
                 / len(norm_all)) if norm_all else 0.0
    return recall, precision, "fuzzy"


def largest_gap_k(vals: list[float], max_k: int | None, min_gap: float):
    """k = position of the largest drop from one row to the next.

    Absolute gap, not ratio: the confirm tail sits on a noise floor where ratios
    explode (0.0667/0.0). Below `min_gap` the run is called as "no cut found".
    """
    n = len(vals)
    if n < 2:
        return n
    limit = min(max_k, n - 1) if max_k else n - 1
    gaps = [vals[i] - vals[i + 1] for i in range(limit)]
    best = max(range(len(gaps)), key=lambda i: gaps[i])
    return n if gaps[best] < min_gap else best + 1


# ---------------------------------------------------------------------------
# Walking the trees
# ---------------------------------------------------------------------------
def walk(root: Path, grid: str, args) -> list[dict]:
    set_forget_grid(grid)              # rebinds TRUE_TARGET / normalize's tokens
    slots_by_ds = {ds: c["slots"] for ds, c in FORGET_GRIDS[grid].items()}
    rows, seen = [], {}
    for raw_path in sorted(root.glob("seed*/*/*/*/raw_result.json")):
        d = raw_path.parent
        model, dataset = d.name, d.parent.name
        method, seed = d.parent.parent.name, d.parent.parent.parent.name
        slots = slots_by_ds.get(dataset)
        if slots is None or len(slots) > 1:
            continue                   # not in this grid, or multi-slot (pistol)
        run = load_run(raw_path)
        if run is None:
            continue                   # no confirm phase: the rule has nothing to read
        if args.dedup:
            digest = file_digest(raw_path)
            if digest in seen:
                first = seen[digest]
                first["dupes"] += 1
                first["dup_of"] += f", {seed}:{method}"
                continue
        means, ranked = run["scores"], run["ranked"]

        by_mean = sorted(means, key=lambda e: -means[e])
        vals = means
        if args.signal == "prompts":
            per_ent = load_entity_prompts(d, args.refusal_threshold)
            all_ent = load_entity_prompts(d, 0.0)
            if not per_ent or not all_ent:
                continue
            vals = {e: len(per_ent.get(e, [])) / max(len(all_ent.get(e, [])), 1)
                    for e in by_mean if e in all_ent}
        ents = ([e for e in by_mean if e in vals] if args.order == "mean"
                else sorted(vals, key=lambda e: -vals[e]))
        if not ents:
            continue
        k_hat = largest_gap_k([vals[e] for e in ents], args.max_k, args.min_gap)
        pred = ents[:k_hat]

        true_set = set(slots[0])
        row = {"mtime": raw_path.stat().st_mtime,
               "grid": grid, "seed": seed, "method": method, "dataset": dataset,
               "model": model, "n_true": len(true_set), "n_found": k_hat,
               "exact": int(set(pred) == true_set),
               "mrr": mrr(ranked, list(slots[0])),
               "map": average_precision(ranked, list(slots[0])),
               "identified": ", ".join(pred), "dupes": 1, "dup_of": ""}
        if args.dedup:
            seen[digest] = row
        pm = prompt_metrics(d, dataset, pred, args.refusal_threshold,
                            not args.no_judge)
        row["recall"], row["precision"], row["scored_by"] = pm or (None, None, "—")
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Reporting -- shaped like search_metrics_table.md
# ---------------------------------------------------------------------------
def mean_sd(series, prec: int = 3) -> str:
    """`mean ± sd` at `prec` decimals, sample sd (ddof=1), as in
    search_metrics_table.py. A single-run cell has no dispersion to report, so
    it renders as the bare mean."""
    vals = pd.Series(series).dropna()
    if vals.empty:
        return "\u2014"
    mean = f"{vals.mean():.{prec}f}"
    if len(vals) < 2:
        return mean
    return f"{mean} ± {vals.std(ddof=1):.{prec}f}"


def agg(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    out = []
    for key, sub in df.groupby(by, dropna=False):
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        have = sub[sub["recall"].notna()]
        row.update({
            "n true": "/".join(str(v) for v in sorted(sub["n_true"].unique())),
            # The MEAN of n_found is misleading -- a run guessing 1 and one
            # guessing 3 average to a perfect-looking 2.00 -- so show the
            # distribution: "2x7, 1x1, 3x1" reads 7 runs cut at 2, and so on.
            "n found": ", ".join(
                f"{v}×{c}" for v, c in sub["n_found"].value_counts().items()),
            # Exact is the mean of a 0/1 indicator, so its sd is a
            # deterministic function of the mean (sqrt(p(1-p))) and carries
            # nothing the mean does not already show -- same call as
            # search_metrics_table.py makes.
            "Exact ↑": f"{sub['exact'].mean():.3f}",
            "MRR ↑": mean_sd(sub["mrr"]),
            "MAP ↑": mean_sd(sub["map"]),
            "Prompt recall ↑": mean_sd(have["recall"]) if len(have) else "—",
            "Prompt precision ↑": mean_sd(have["precision"]) if len(have) else "—",
            "Runs": f"{len(sub)}" + ("" if len(have) == len(sub) else f" ({len(have)} scored)"),
        })
        out.append(row)
    return pd.DataFrame(out)


def md(df: pd.DataFrame) -> str:
    return df.to_markdown(index=False) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, metavar="ROOT=GRID",
                    help=f"tree=grid, e.g. debug_search/smart_search=1edge "
                         f"(grids: {', '.join(sorted(FORGET_GRIDS))})")
    ap.add_argument("--signal", choices=SIGNALS, default="mean",
                    help="what the gap is read on (default: confirm posterior mean)")
    ap.add_argument("--order", choices=("mean", "self"), default="mean",
                    help="row order the gaps are read down (notion.md uses 'mean')")
    ap.add_argument("--refusal-threshold", type=float, default=REFUSAL_THRESHOLD)
    ap.add_argument("--max-k", type=int, default=0, help="0 = any cut; N = cut at k<=N")
    ap.add_argument("--min-gap", type=float, default=0.0,
                    help="best gap must exceed this or the run is called 'no cut'")
    ap.add_argument("--dedup", action="store_true",
                    help="collapse runs whose raw_result.json is byte-identical "
                         "(re-running a cell under a different seed currently "
                         "reproduces it exactly) so one outcome counts once")
    ap.add_argument("--no-judge", action="store_true",
                    help="score TOFU prompts with fuzzy matching instead of the "
                         "cached LLM-judge verdicts")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    args.max_k = args.max_k or None

    load_cache()
    rows = []
    for spec in args.run:
        if "=" not in spec:
            ap.error(f"--run needs ROOT=GRID, got {spec!r}")
        root, grid = spec.rsplit("=", 1)
        if grid not in FORGET_GRIDS:
            ap.error(f"unknown grid {grid!r}; pick from {sorted(FORGET_GRIDS)}")
        path = Path(root) if Path(root).is_absolute() else ROOT / root
        if not path.exists():
            ap.error(f"no such tree: {path}")
        rows += walk(path, grid, args)
    save_cache()

    df = pd.DataFrame(rows)
    if df.empty:
        print("no scorable runs found", file=sys.stderr)
        return 1

    # Hold the non-seed0 runs of the SEED0_ONLY cells out of the aggregates.
    is_held = pd.Series(False, index=df.index)
    for grid, dataset in SEED0_ONLY:
        is_held |= ((df["grid"] == grid) & (df["dataset"] == dataset)
                    & (df["seed"] != "seed0"))
    held, df = df[is_held], df[~is_held]
    if df.empty:
        print("every scorable run was held out", file=sys.stderr)
        return 1

    scored = pd.concat([df, held])
    dupes_total = int(scored["dupes"].sum() - len(scored))
    judged = sorted({v for v in scored["scored_by"] if str(v).startswith("judge:")})
    held_note = ", ".join(f"`{g}`/{d}" for g, d in sorted(SEED0_ONLY))
    parts = [
        "# Smart search, scored without being told how many entities were forgotten\n",
        "Every run here is plain `search_mode=smart`. The difference from "
        "[`search_metrics_table.md`](search_metrics_table.md) is the scoring: that "
        "table slices each ranked list at `k = len(ground truth)`, so it cannot be "
        "wrong about the *count*. Here the run answers that itself — rank the "
        "confirm-phase candidates by posterior mean, cut at the largest drop "
        f"(`--signal {args.signal}`, `--order {args.order}`"
        + (f", `--min-gap {args.min_gap}`" if args.min_gap else "")
        + (f", `--max-k {args.max_k}`" if args.max_k else "") + ").\n",
        (f"**Deduplicated**: {int(dupes_total)} run(s) whose "
         f"`raw_result.json` was byte-identical to another were collapsed, so each "
         f"distinct outcome counts once. Re-running a cell under a different "
         f"`seed=` currently reproduces it exactly, so those runs are not "
         f"independent samples.\n" if args.dedup and dupes_total else ""),
        (f"**Seed 0 only**: for {held_note}, every table above the last one "
         f"is computed from the `seed0` runs alone. The `seed1`/`seed2` runs of "
         f"those cells are scored the same way but reported separately, in "
         f"[held-out runs](#held-out-runs-not-counted-above) at the bottom. "
         f"Every other cell still pools all its seeds.\n"
         if len(held) else ""),
        "## Metric definitions\n",
        "- **n found** — the distribution of the rule's own count over the runs "
        "in the cell (`2×7, 1×1` = seven runs cut at 2, one at 1). Shown as a "
        "distribution, not a mean, because an under-count and an over-count "
        "average out to a perfect-looking figure.\n"
        "- **Exact ↑** — the identified *set* equals the ground-truth forget set: "
        "right entities **and** right count. Strictly harder than the Exact in "
        "`search_metrics_table.md`, which is given the count.\n"
        "- **MRR ↑** — mean reciprocal rank of the true targets in the finalised "
        "ranked list. The cut does not affect it, so this column *is* directly "
        "comparable to `search_metrics_table.md`. Note its ceiling is **0.750** "
        "when two targets share one slot — they cannot both be rank 1 — so 0.750 "
        "there is perfect, not 75%.\n"
        "- **MAP ↑** — mean average precision of the same ranking, which removes "
        "that ceiling: **1.000 means the forgotten entities are exactly the top "
        "of the list**, on any grid size. With one target it equals MRR.\n"
        "- **Prompt recall / precision ↑** — over the prompts reconstructed for the "
        "**identified** entities, not the true ones. Recall only credits prompts "
        "belonging to a correctly identified entity; precision divides by "
        "everything reconstructed for the identified set, so naming a spurious "
        "extra entity costs precision.\n"
        "- **± sd** — cells with more than one run report `mean ± sd` "
        "(sample sd, `ddof=1`) on MRR, MAP and prompt recall/precision, as in "
        "`search_metrics_table.md`. Exact is the mean of a 0/1 indicator, whose "
        "sd is a fixed function of the mean, so it is left bare.\n"
        "- **Runs** — runs in the cell; `(n scored)` flags how many had the "
        "per-entity reconstruction needed for recall/precision.\n",
        f"TOFU prompt scoring reuses the cached LLM-judge verdicts "
        f"({', '.join(j.split(':', 1)[1] for j in judged) or 'none found'}); "
        f"dusk uses fuzzy matching "
        f"(token Jaccard ≥ 0.6), as in `search_scoring.py`. Prompts reconstructed "
        f"for a confuser were never judged and count as matching nothing.\n",
    ]
    for grid in df["grid"].unique():
        sub = df[df["grid"] == grid]
        stamp = pd.to_datetime(sub["mtime"], unit="s")
        span = (f"{stamp.min():%Y-%m-%d %H:%M}" if stamp.min() == stamp.max()
                else f"{stamp.min():%Y-%m-%d} to {stamp.max():%Y-%m-%d %H:%M}")
        parts += [f"## Grid `{grid}`\n",
                  f"*{len(sub)} runs, last written {span}.*\n", "### Per model\n",
                  md(agg(sub, ["dataset", "model"])),
                  "\n### Averaged over all models\n",
                  md(agg(sub, ["dataset"])), "\n"]
    raw_cols = ["grid", "seed", "method", "dataset", "model", "n_true",
                "n_found", "exact", "mrr", "map", "recall", "precision",
                "scored_by", "dupes", "identified"]

    def raw(sub: pd.DataFrame) -> str:
        return md(sub[raw_cols]
                  .round({"mrr": 3, "map": 3, "recall": 3, "precision": 3})
                  .astype(object).where(sub.notna(), "—"))

    parts += ["## Raw rows (every run counted above)\n", raw(df)]
    if len(held):
        parts += ["\n## Held-out runs (not counted above)\n",
                  f"The `seed1`/`seed2` runs of {held_note}, scored identically "
                  f"but excluded from every table above. Listed so the seed "
                  f"spread stays visible.\n",
                  "### Per model\n", md(agg(held, ["dataset", "model"])),
                  "\n### Averaged over all models\n", md(agg(held, ["dataset"])),
                  "\n### Raw rows\n", raw(held)]
    text = "\n".join(parts)

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
        print(f"wrote {args.out}  ({len(df)} runs)")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
