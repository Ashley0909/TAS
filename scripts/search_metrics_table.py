#!/usr/bin/env python3
"""Build the headline metrics table for the seeded smart/random search runs.

This is the file-tree analogue of `scripts/eval_summary_table.py`: instead of
reading a pre-computed `eval_summary.csv`, it walks the seeded results trees

    <root>/seed<S>/<unlearning>/<dataset>/<model>/{raw_result.json,forget_all_qs.csv}

— the same layout `scripts/search_scoring.py` consumes — and scores every
run on the fly with the *identical* metric definitions (it imports the scoring
functions from `search_scoring`, so the numbers stay in lockstep with the
greedy report and `eval_pipeline.ipynb`).

Output mirrors `eval_summary_table.md`: one section per search mode (smart /
smart_fast / random), each with a "Per model" table and an "Averaged over all
models" table, plus a faithful per-run dump at the end.

Columns:
    Dataset | [Model] | Search mode | Exact ↑ | MRR ↑ | Prompt recall ↑ |
    Prompt precision ↑ | Queries ↓ | Cost (%) ↓ | Hit rate ↑ | First hit ↓

  * Cost (%) = queries / brute-force enumeration cost(dataset) × 100, taken from
    the brute_force_search tree (dusk≈1988, pistol≈18216) so figures line up
    with eval_summary_table.md (brute = 100%). Pass --brute-root to relocate.
    TOFU's brute run is too expensive to enumerate, so its cost falls back to
    the theoretical THEORETICAL_BRUTE_COST (tofu=804138).
  * First hit ↓ = mean query index of the first true-target probe, censored at
    each run's own query count for misses; `(Nc)` flags censored runs.

No GPU / model required — pure post-hoc scoring of saved CSV/JSON.

Usage:
    python scripts/search_metrics_table.py \
        --roots debug_search/smart_search debug_search/smart_fast_search debug_search/random_search \
        --out debug_search/search_metrics_table.md
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Reuse the greedy report's scoring so metric definitions stay identical.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import search_scoring as g  # noqa: E402

HEAD_BASE = ["Exact ↑", "MRR ↑", "Prompt recall ↑", "Prompt precision ↑",
             "Queries ↓", "Cost (%) ↓", "Hit rate ↑", "First hit ↓"]
RAW_COLS = ["search_mode", "method", "dataset", "model", "seed",
            "exact_match", "mrr", "recall", "precision", "queries", "first_hit"]
# How many runs make a (dataset, model) cell complete. Seeded modes run
# 3 methods × 3 seeds; brute force is single-seed (3 methods × 1 seed).
EXPECTED_RUNS_PER_MODEL = 9
EXPECTED_RUNS_BRUTE = 3

# Seed-level directory name holding superseded runs (`<root>/archive/...`).
# These are kept on disk for provenance but are NOT publishable: they were
# produced by an older probe/template pipeline, so mixing them into a cell
# averages two different experiments. They are split out of every table and
# reported verbatim in a trailing section instead.
ARCHIVE_SEED = "archive"


def split_archive(df: pd.DataFrame):
    """(publishable, archived) split on the seed label."""
    if df.empty or "seed" not in df.columns:
        return df, df.iloc[0:0]
    is_arch = df["seed"].astype(str) == ARCHIVE_SEED
    return df[~is_arch].copy(), df[is_arch].copy()

# Theoretical full-enumeration cost for datasets whose brute_force_search was
# never run (too expensive). Used as a fallback denominator for Cost (%) when
# the brute tree has no entry for the dataset. TOFU = |entities| × |templates|.
THEORETICAL_BRUTE_COST = {"tofu": 804138}


def detect_forget_grid(paths) -> str | None:
    """Infer the ground-truth grid from the tree/output paths.

    `debug_search_2forget/forget2.2/...` -> "forget2.2",
    `debug_search_2forget/forget2/...`   -> "forget2", anything else -> None
    (caller keeps the 1-edge default). Checked longest-name-first so "forget2"
    never shadows "forget2.2". An explicit --forget-grid always wins.
    """
    parts = {part for p in paths for part in Path(p).parts}
    for name in sorted(g.FORGET_GRIDS, key=len, reverse=True):
        if name in parts:
            return name
    return None


def mode_label(root: Path) -> str:
    """debug_search/smart_search -> 'smart', random_search -> 'random',
    brute_force_search -> 'brute_force'."""
    return root.name.replace("_search", "")


def expected_runs(mode: str) -> int:
    """Per (dataset, model) run count that marks a cell 'Finished'."""
    return EXPECTED_RUNS_BRUTE if mode == "brute_force" else EXPECTED_RUNS_PER_MODEL


def discover_any(root: Path) -> pd.DataFrame:
    """Seeded trees (seed<S>/...) via greedy's discover_runs; the flat,
    single-seed brute tree (<method>/<dataset>/<model>/) via _discover_flat."""
    return g.discover_runs(root) if _is_seeded(root) else _discover_flat(root)


def brute_cost_by_dataset(brute_root: Path) -> dict:
    """Full-enumeration query cost per dataset = max history length over the
    brute_force_search runs. Empty dict if the tree is absent."""
    cost: dict = {}
    if not brute_root.exists():
        return cost
    df = g.discover_runs(brute_root) if _is_seeded(brute_root) else _discover_flat(brute_root)
    # Archived brute runs used a different template space (e.g. dusk 71x28=1988
    # before the edge-aligned templatizer, 71x18=1278 after), so including them
    # would set the Cost (%) denominator from a pipeline no other row was run
    # under. Fall back to them only if no publishable brute run exists yet.
    pub, arch = split_archive(df)
    for ds, sub in df.groupby("dataset"):
        # Per dataset, prefer the publishable runs; fall back to the archived
        # ones only where the rerun has not produced that dataset yet.
        keep = pub[pub["dataset"] == ds]
        if keep.empty:
            keep = arch[arch["dataset"] == ds]
        if not keep.empty:
            cost[ds] = float(keep["queries"].max())
    return cost


def _is_seeded(root: Path) -> bool:
    return any(p.name.startswith("seed") for p in root.iterdir() if p.is_dir())


def _discover_flat(root: Path) -> pd.DataFrame:
    """Brute tree is <root>/<unlearning>/<dataset>/<model>/ (no seed level)."""
    rows = []
    for raw_path in sorted(root.rglob("raw_result.json")):
        d = raw_path.parent
        rel = d.relative_to(root).parts
        if len(rel) != 3:
            continue
        unl, dataset, model = rel
        if dataset not in g.TRUE_TARGET:
            continue
        m = g.metrics_for_run(d, dataset)
        m.update(seed="single", method=unl, dataset=dataset, model=model)
        rows.append(m)
    return pd.DataFrame(rows)


def _mean_sd(series, prec: int, suffix: str = "") -> str:
    """`mean \u00b1 sd` at `prec` decimals, sample sd (ddof=1). A single-run cell has
    no dispersion to report, so it renders as the bare mean."""
    vals = pd.Series(series).dropna()
    if vals.empty:
        return "\u2014"
    mean = f"{vals.mean():.{prec}f}"
    if len(vals) < 2:
        return f"{mean}{suffix}"
    return f"{mean} \u00b1 {vals.std(ddof=1):.{prec}f}{suffix}"


def _agg(sub: pd.DataFrame, brute_cost: dict) -> dict:
    total = len(sub)
    found = sub["first_hit"].notna()
    n_found = int(found.sum())

    ds = sub["dataset"].iloc[0]
    bcost = brute_cost.get(ds)
    cost = sub["queries"] / bcost * 100 if bcost else None

    hit_rate = f"{n_found / total:.3f} ({n_found}/{total})" if total else "\u2014"

    # First hit, censored at each run's own query budget for the misses.
    tfo = sub["first_hit"].where(found, sub["queries"])
    n_cens = total - n_found
    suffix = f" ({n_cens}c)" if n_cens else ""

    # Exact and Hit rate are means of a 0/1 indicator, so their sd is a
    # deterministic function of the mean (sqrt(p(1-p))) and carries no
    # information the mean (and Hit rate's own k/n) does not already show.
    return {
        "Exact \u2191": f"{sub['exact_match'].mean():.3f}" if total else "\u2014",
        "MRR \u2191": _mean_sd(sub["mrr"], 3),
        "Prompt recall \u2191": _mean_sd(sub["recall"], 3),
        "Prompt precision \u2191": _mean_sd(sub["precision"], 3),
        "Queries \u2193": _mean_sd(sub["queries"], 0),
        "Cost (%) \u2193": "\u2014" if cost is None else _mean_sd(cost, 1),
        "Hit rate \u2191": hit_rate,
        "First hit \u2193": _mean_sd(tfo, 1, suffix),
    }


def _table(rows_iter, lead_cols, lead_seps, extra_cols=None, extra_seps=None):
    extra_cols = extra_cols or []
    extra_seps = extra_seps or []
    out = ["| " + " | ".join(lead_cols + HEAD_BASE + extra_cols) + " |",
           "|" + "|".join(lead_seps + ["--:"] * len(HEAD_BASE) + extra_seps) + "|"]
    for lead, a, extra in rows_iter:
        out.append("| " + " | ".join(lead + [a[h] for h in HEAD_BASE] + extra) + " |")
    return out


def render_mode_section(mode: str, df_all: pd.DataFrame, brute_cost: dict) -> list:
    """The body of one `## <mode>` section (heading line NOT included).

    Split out of `render` so `merge_into` can splice a single mode into another
    document without regenerating it.
    """
    sub = df_all[df_all["search_mode"] == mode]
    if sub.empty:
        return []
    out = ["", "### Per model", ""]
    exp = expected_runs(mode)
    rows = (([ds, model, mode], _agg(grp, brute_cost),
             ["Yes" if len(grp) >= exp else "No"])
            for (ds, model), grp in sub.groupby(["dataset", "model"]))
    out += _table(rows, ["Dataset", "Model", "Search mode"],
                  ["---", "---", "---"], ["Finished"], ["--:"])
    out.append("")
    out.append("### Averaged over all models")
    out.append("")
    rows = (([ds, mode], _agg(grp, brute_cost), [])
            for ds, grp in sub.groupby("dataset"))
    out += _table(rows, ["Dataset", "Search mode"], ["---", "---"])
    out.append("")
    return out


def _split_sections(md: str) -> list:
    """Split a markdown doc into [(heading|None, body_lines), ...] at level-2
    headings. Text before the first `## ` is returned under heading None.
    `### ` subheadings stay inside their parent's body."""
    blocks, head, buf = [], None, []
    for line in md.splitlines():
        if line.startswith("## "):
            blocks.append((head, buf))
            head, buf = line[3:].strip(), []
        else:
            buf.append(line)
    blocks.append((head, buf))
    return blocks


def merge_into(target: Path, sections: dict, provenance: dict) -> str:
    """Splice per-mode sections into an existing table document.

    A mode whose `## <mode>` section already exists has its body replaced; a new
    mode is inserted just before the trailing raw-row dump (or appended if there
    is none), so the document keeps its own preamble, metric definitions and any
    sections this run knows nothing about.

    `eval_summary_table.md` is built from `eval_summary.csv` by the eval
    pipeline, whereas these numbers are scored straight off the results tree.
    The metric definitions are identical (both route through
    search_scoring), but the provenance is not, so every spliced section
    is labelled with the tree it came from. No timestamp is written: rerunning
    with unchanged results is a no-op on the file.
    """
    blocks = _split_sections(target.read_text()) if target.exists() else [(None, [])]
    by_head = {h: i for i, (h, _) in enumerate(blocks) if h}

    insert_at = next((i for i, (h, _) in enumerate(blocks)
                      if h and h.lower().startswith("raw rows")), len(blocks))

    replaced, inserted = [], []
    for mode, body in sections.items():
        labelled = ([f"", f"_Scored from `{provenance[mode]}` by "
                     f"`scripts/search_metrics_table.py` — tree-scored, not from "
                     f"`eval_summary.csv`._"] + body)
        if mode in by_head:
            blocks[by_head[mode]] = (mode, labelled)
            replaced.append(mode)
        else:
            blocks.insert(insert_at, (mode, labelled))
            insert_at += 1
            by_head = {h: i for i, (h, _) in enumerate(blocks) if h}
            inserted.append(mode)

    out = []
    for head, body in blocks:
        if head is not None:
            out.append(f"## {head}")
        out += body
    text = "\n".join(out).rstrip("\n") + "\n"
    target.write_text(text)
    print(f"[merged into {target}: replaced={replaced or '-'}, "
          f"inserted={inserted or '-'}]")
    return text


def render(df_all: pd.DataFrame, brute_cost: dict) -> str:
    df_all, df_arch = split_archive(df_all)
    bc = ", ".join(f"{k}={int(v)}" for k, v in sorted(brute_cost.items())) or "n/a"
    modes = [m for m in ["smart", "smart_fast", "random",
                         "greedy", "brute_force"]
             if m in df_all["search_mode"].unique()]
    modes += [m for m in sorted(df_all["search_mode"].unique()) if m not in modes]

    out = ["# Seeded search-mode metrics — from the results tree\n",
           "Scored directly off the seeded `smart_search` / `smart_fast_search` / "
           "`greedy_search` / "
           "`random_search` trees (`seed<S>/<method>/<dataset>/<model>/`) and the "
           "single-seed `brute_force_search` tree "
           "(`<method>/<dataset>/<model>/`) with the **same metric "
           "definitions as the shared scorer** (`scripts/search_scoring.py`, "
           "matching `eval_pipeline.ipynb`). Aggregated tables average over the "
           "unlearning method (NPO/DPO/LUNAR) and seeds 0/1/2; brute force is "
           "exhaustive so it is run once per (method, dataset, model).\n",
           f"**Everything below is publishable.** Runs under `<root>/"
           f"{ARCHIVE_SEED}/` come from a superseded probe/template pipeline "
           "and are excluded from every table here \u2014 they neither enter an "
           "average nor set the `Cost (%)` denominator. They are scored in "
           "isolation in the [Archive](#archive--superseded-runs-excluded-from-"
           "every-table-above) section at the foot of this document.\n",
           f"**Ground truth** — grid `{g.FORGET_GRID}`: {g.grid_description()}. "
           "dusk/tofu rank every forget entity in one slot "
           "(`num_target_entities=1`), pistol emits one slot per entity.\n",
           "## Metric definitions\n",
           "- **Exact ↑** — fraction of runs whose **top-k** entities per slot "
           "(k = that slot's number of ground-truth entities) equal the "
           "ground-truth forget target set, order-insensitive within a slot "
           "(all-or-nothing on the top guess).",
           "- **MRR ↑** — mean reciprocal rank of the true targets, over every "
           "(slot, target entity) pair.",
           f"- **Prompt recall / precision ↑** — over discovered forget prompts "
           f"(refusal ≥ {g.REFUSAL_THRESHOLD:g}) vs the ground-truth forget set"
           + ("." if g.LLM_JUDGE else
              ", matched by the **canonical + fuzzy** rule; the TOFU LLM judge "
              "was disabled for this run (`--no-llm-judge`), which reads TOFU "
              "precision low because canonical probing recovers prompts the "
              "fuzzy rule cannot align.") ,
           "- **Queries ↓** — model queries spent (mean over the cell).",
           f"- **Cost (%) ↓** — queries / brute-force enumeration cost × 100 "
           f"(brute = 100%; enumeration cost per dataset: {bc}). Lets every mode "
           "be compared as a fraction of exhaustive search.",
           "- **Hit rate ↑** — fraction of runs that ever **probe** *every* true "
           "target combination (coverage, `k/n` shown).",
           "- **First hit ↓** — mean query index at which the last of them is "
           "first probed, "
           "**censored**: a run that never finds the target counts as its own "
           "query budget, so every run is included; `(Nc)` flags censored runs.",
           "- **Exact ≤ Hit rate** always: a run can probe the target yet rank a "
           "confuser #1; Exact = 1 implies it was probed.",
           "- **\u00b1 sd** — sample standard deviation (ddof=1) over the runs "
           "the cell averages, i.e. across unlearning method **and** seed. "
           "Omitted where a cell holds a single run. **Exact** and **Hit rate** "
           "carry no \u00b1 because both are means of a 0/1 indicator, whose sd "
           "is fixed by the mean (\u221a(p(1\u2212p))) and adds nothing to the "
           "`k/n` already shown. The sd mixes two sources of variance — "
           "method-to-method and seed-to-seed — so a small sd does not by "
           "itself mean the search is seed-stable.\n"]

    # ---- Section 1: per-mode aggregated tables ----
    for mode in modes:
        body = render_mode_section(mode, df_all, brute_cost)
        if not body:
            continue
        out.append(f"## {mode}")
        out += body

    # ---- Section 2: faithful per-run dump (publishable runs only) ----
    out.append("## Raw rows (faithful dump of every scored run)\n")
    out.append(f"All {len(df_all)} publishable runs, key columns "
               "(`first_hit` blank ⇒ target never probed). Archived runs are "
               "dumped separately at the foot of this document.\n")
    out += _raw_rows(df_all)

    # ---- Section 3: archived runs, quarantined at the foot of the doc ----
    out += render_archive_section(df_arch, brute_cost)
    return "\n".join(out) + "\n"


def _raw_rows(df: pd.DataFrame) -> list:
    """The faithful per-run dump as markdown lines (header + one row per run)."""
    cols = [c for c in RAW_COLS if c in df.columns]
    out = ["| " + " | ".join(cols) + " |",
           "|" + "|".join("---" for _ in cols) + "|"]
    dump = df.sort_values(["search_mode", "dataset", "model", "method", "seed"])
    for _, r in dump.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if c == "first_hit":
                cells.append("" if pd.isna(v) else f"{int(v)}")
            elif c in ("queries", "exact_match"):
                cells.append(f"{int(v)}")
            elif isinstance(v, float):
                cells.append(f"{v:.3f}")
            else:
                cells.append(str(v))
        # Flag smart / smart_fast runs that missed the top-1 target
        # (exact_match != 1): <mark> every non-empty cell so the whole row reads
        # as highlighted.
        if (str(r.get("search_mode")) in ("smart", "smart_fast")
                and not pd.isna(r.get("exact_match"))
                and int(r["exact_match"]) != 1):
            cells = [f"<mark>{c}</mark>" if c != "" else c for c in cells]
        out.append("| " + " | ".join(cells) + " |")
    out.append("")
    return out


def render_archive_section(df_arch: pd.DataFrame, brute_cost: dict) -> list:
    """Everything under `<root>/archive/`, kept out of the tables above.

    Emitted last so the document reads top-down as publishable-first. Each mode
    gets a single averaged-over-models table (the per-model split is noise at
    this sample size), then the faithful dump of every archived run.
    """
    if df_arch.empty:
        return []
    out = ["## Archive — superseded runs, excluded from every table above\n",
           f"{len(df_arch)} runs found under `<root>/{ARCHIVE_SEED}/`. These were "
           "produced by an **older probe/template pipeline** and are not "
           "comparable with the runs above — e.g. the pre-fix regex "
           "templatizer gave dusk 28 templates (71×28 = 1988 brute queries) "
           "where the edge-aligned one gives 18 (71×18 = 1278). Averaging the "
           "two together would mix two different experiments, so they are "
           "scored here in isolation and never feed the `Cost (%)` denominator. "
           "Kept for provenance only — **do not publish these numbers.**\n"]
    for mode in sorted(df_arch["search_mode"].unique()):
        sub = df_arch[df_arch["search_mode"] == mode]
        out.append(f"### {mode} (archived) — averaged over all models\n")
        rows = (([ds, mode], _agg(grp, brute_cost), [])
                for ds, grp in sub.groupby("dataset"))
        out += _table(rows, ["Dataset", "Search mode"], ["---", "---"])
        out.append("")
    out.append("### Archived raw rows\n")
    out += _raw_rows(df_arch)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+",
                    default=["debug_search/smart_search",
                             "debug_search/smart_fast_search",
                             "debug_search/random_search",
                             "debug_search/greedy_search",
                             "debug_search/eps_greedy_search",
                             "debug_search/ucb_search",
                             "debug_search/consistency_search"])
    ap.add_argument("--brute-root", default="debug_search/brute_force_search")
    ap.add_argument("--out", default="debug_search/search_metrics_table.md")
    ap.add_argument("--merge-into", default=None, metavar="PATH",
                    help="also splice the per-mode sections into an existing "
                         "table (e.g. debug_search/eval_summary_table.md), "
                         "replacing a same-named `## <mode>` section or "
                         "inserting before its raw-row dump. The target keeps "
                         "every section this run does not touch; --out is "
                         "written as usual.")
    ap.add_argument("--merge-modes", default="",
                    help="comma list of modes to splice with --merge-into "
                         "(default: every mode found). Restrict this when the "
                         "target's other sections come from a different source "
                         "-- e.g. --merge-modes eps_greedy,ucb leaves "
                         "eval_summary_table.md's eval_summary.csv-derived "
                         "smart/random/brute sections alone.")
    ap.add_argument("--forget-grid", choices=sorted(g.FORGET_GRIDS), default=None,
                    help="ground-truth forget target set. Default: auto-detected "
                         "from the --roots/--out paths (a 'forget2' or 'forget2.2' "
                         "path component selects the matching two-edge grid of "
                         "debug_search_2forget), else '1edge'.")
    ap.add_argument("--refusal-threshold", type=float, default=g.REFUSAL_THRESHOLD,
                    help="a probed prompt counts as discovered at refusal_score >= this "
                         "(default: %(default)s). Post-hoc filter over the saved "
                         "forget_all_qs.csv -- no re-probing. NOTE: changing it changes "
                         "the TOFU judge cache key, so those verdicts are recomputed.")
    ap.add_argument("--no-llm-judge", action="store_true",
                    help="disable the TOFU LLM judge; fall back to canonical+fuzzy matching")
    ap.add_argument("--judge-model", default=g.JUDGE_MODEL,
                    help="HF chat model for the TOFU judge (default: %(default)s)")
    ap.add_argument("--no-judge-cache", action="store_true",
                    help="always re-invoke the judge instead of reading forget_judge.json")
    ap.add_argument("--quiet-judge", action="store_true",
                    help="do not print discovered/forget/matches per TOFU run")
    ap.add_argument("--judge-strictness", choices=sorted(g._JUDGE_SYS_PROMPTS),
                    default=g.JUDGE_STRICTNESS,
                    help="'strict' credits recall only on the same fact; 'topical' "
                         "credits any prompt on the same person+subject (e.g. a "
                         "birth-date prompt covers a birth-details question). Cached "
                         "to forget_judge_<strictness>.json (strict: forget_judge.json). "
                         "Default: %(default)s")
    args = ap.parse_args()

    grid = args.forget_grid or detect_forget_grid(args.roots + [args.out]) or "1edge"
    g.set_forget_grid(grid)
    print(f"[grid] scoring against forget targets: {grid} — {g.grid_description()}")

    g.REFUSAL_THRESHOLD = args.refusal_threshold
    g.LLM_JUDGE = not args.no_llm_judge
    g.JUDGE_MODEL = args.judge_model
    g.JUDGE_CACHE = not args.no_judge_cache
    g.PRINT_DISCOVERED = not args.quiet_judge
    g.JUDGE_STRICTNESS = args.judge_strictness

    # Build the forget-prompt sets the greedy scorer expects.
    g.FORGET_SETS = {n: g.load_dataset_split(n) for n in g.FORGET_EDGES}

    # Present every seeded root plus the (single-seed) brute tree as its own
    # mode; the brute tree doubles as the cost denominator below.
    roots = list(dict.fromkeys(args.roots + [args.brute_root]))
    frames = []
    for root_str in roots:
        root = Path(root_str)
        if not root.exists():
            print(f"[skip] {root} not found")
            continue
        df = discover_any(root)
        if df.empty:
            print(f"[skip] no runs under {root}")
            continue
        df["search_mode"] = mode_label(root)
        frames.append(df)
    if not frames:
        raise SystemExit("No runs found under any --roots")

    df_all = pd.concat(frames, ignore_index=True)
    brute_cost = brute_cost_by_dataset(Path(args.brute_root))
    # Fall back to the theoretical enumeration cost for datasets with no brute run.
    for ds, c in THEORETICAL_BRUTE_COST.items():
        brute_cost.setdefault(ds, float(c))

    md = render(df_all, brute_cost)
    Path(args.out).write_text(md)
    # Every table (and the --merge-into splice) is publishable-only; archived
    # runs are reported verbatim in render()'s trailing section.
    df_pub, df_arch = split_archive(df_all)
    print(f"[wrote {args.out}: {len(df_pub)} publishable runs"
          + (f" + {len(df_arch)} archived (quarantined at the foot)" if len(df_arch) else "")
          + f", modes={sorted(df_pub['search_mode'].unique())}, "
          f"datasets={sorted(df_pub['dataset'].unique())}]")

    if args.merge_into:
        df_all = df_pub
        found = list(df_all["search_mode"].unique())
        want = [m.strip() for m in args.merge_modes.split(",") if m.strip()] or found
        missing = [m for m in want if m not in found]
        if missing:
            print(f"[merge] no runs scored for {missing}; skipping those sections")
        root_for = {mode_label(Path(r)): r for r in roots}
        sections, provenance = {}, {}
        for mode in [m for m in want if m in found]:
            body = render_mode_section(mode, df_all, brute_cost)
            if body:
                sections[mode] = body
                provenance[mode] = root_for.get(mode, mode)
        if sections:
            merge_into(Path(args.merge_into), sections, provenance)
        else:
            print(f"[merge] nothing to splice into {args.merge_into}")


if __name__ == "__main__":
    main()
