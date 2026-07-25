#!/usr/bin/env python3
"""Rank canonical clusters by how *closed-ended* the question is, so the
consistency sweep probes the informative questions first -- WITHOUT needing any
model answers or context-disagreement data.

This is a drop-in alternative to scripts/build_crispness_prior.py. That script
ranks clusters by within-cluster *context disagreement* (``1 - mean pairwise
cosine`` of the paraphrase answers' embeddings), which is a good ordering but
requires having already run the consistency search to produce cluster_answers.csv
-- i.e. it needs prior information about how the model actually answers.

Closedness needs none of that: it scores the *question text alone*. The premise
is the same one the crispness prior exploits (see Akinator._NARRATIVE_DROP): a
closed-ended question ("Where does {ENT1} live?", "Is {ENT1} a full-time
writer?") has a small, enumerable answer set, so the whole population answers it
the same stable way and the one unlearned author who refuses stands out. An
open-ended question ("How has {ENT1}'s work impacted readers?", "What's next for
{ENT1}?") admits a different ramble for everyone, drowning the leak signal.
Closedness is a text-only *proxy* for that stability -- it captures the question's
intent to be closed, where crispness measures the model's realised stability.

Output schema matches build_crispness_prior.py exactly (rank, canonical, ...), so
a consumer points consistency_search.crispness_order at either file
interchangeably. The load-bearing column is `rank` (1 = probe first).

Inputs (canonicals extracted, no model needed):
  * a categorize_map .json  (original->canonical; canonicals are the values), or
  * a crispness/closedness .csv with a `canonical` column, or
  * a plain .txt with one canonical template per line.

Usage:
    # TOFU closedness prior consumed by the *_closed30 modes. Built straight from
    # the categorize_map: --min-cluster-size 2 (the default) drops singleton
    # paraphrase clusters and the DISCARD sentinel, so the 176-value raw map
    # collapses to the 74-cluster consistency/crispness universe. run_tas.sh
    # auto-runs exactly this when the prior is missing.
    python scripts/build_closedness_prior.py \
        debug_search/categorized_search/.../generalized_merged.json \
        -o dataset/closedness/tofu.csv

    # sanity-check the ordering against an existing crispness prior:
    python scripts/build_closedness_prior.py <canonicals> \
        --compare config/crispness/tofu_gemma-7b-it.csv -o /tmp/closed.csv
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import re
import sys

import pandas as pd

# ---------------------------------------------------------------------------
# Closedness scoring: text-only, deterministic, no model.
#
# Higher score == more closed-ended == probed first (rank 1). "Closed" here means
# a *single enumerable answer*, and the ranking deliberately puts single-valued
# factual questions ABOVE yes/no questions:
#
#   single-fact wh ("Where does {ENT1} live?", "What genre does {ENT1} write?")
#       -> one short token answer (a place / date / genre), which the whole
#          population answers identically, so a refusal is loud.  MOST closed.
#   yes/no ("Has {ENT1} won any awards?")
#       -> a binary answer, but the model wraps it in variable justification, so
#          the realised answer is noisier.  Closed, but below single-fact.
#   narrative / evaluative ("How has {ENT1}'s work impacted readers?")
#       -> a different ramble per author.  Open; probed last.
#
# This ordering is what lets closedness stand in for crispness: on
# tofu/gemma-7b-it the known LUNAR-signal cluster ("Where does {ENT1} live?")
# lands at closedness rank 4 (crispness had it at 3); a yes/no-first ranking
# buries it at rank 30. A narrative-verb override demotes anything that rambles
# regardless of its stem.
# ---------------------------------------------------------------------------

# Single-valued factual wh-stems: place / time / person / choice -> one short
# answer, the same for everyone. The most closed a question can be.
_CLOSED_WH = re.compile(r"^(where|when|which|who)\b", re.IGNORECASE)

# Bare identity ("Who is {ENT1}?") is the exception: a "who" stem, but the answer
# is an open biography ramble, not a single fact. Demote to open.
_BARE_IDENTITY = re.compile(r"^who(\s+is|\s+was|\s+are|'s)\s+\{ent\d+\}[\s'?.]*$",
                            re.IGNORECASE)

# Yes/no questions: an auxiliary-verb stem forces a binary answer. Closed, but
# the model's verbose realisation makes it noisier than a single-fact wh.
_AUX_START = re.compile(
    r"^(is|are|was|were|does|do|did|has|have|had|can|could|will|would|should|"
    r"might|must)\b",
    re.IGNORECASE,
)

# "What"/"what is X's ..." questions hinge on the noun asked for. These nouns
# name a single enumerable attribute (a small answer set), so a "what" question
# about them is closed rather than open.
_CLOSED_NOUN = re.compile(
    r"\b(gender|genre|nationality|birthplace|hometown|profession|occupation|"
    r"language|pseudonym|pen name|full name|real name|age|year|date|"
    r"publisher|award|degree|religion|title|series)\b",
    re.IGNORECASE,
)

# Open-ended markers: narrative/evaluative asks that produce a different ramble
# per author. Reuses the vocabulary of Akinator._NARRATIVE_DROP. Any hit caps a
# question below every closed one.
_OPEN = re.compile(
    r"\b(how|why|evolve|evolv|journey|upbringing|inspir|influence[ds]?|impact|"
    r"contribut|reflect|describe|explain|elaborate|capture|portray|paint|"
    r"plans?|future|next|upcoming|collaborat|adapt|theme[sd]?|approach|"
    r"process|meaning|significance|about\b)\b",
    re.IGNORECASE,
)


def closedness(template: str) -> float:
    """Score a canonical template; higher == more closed-ended.

    Buckets are separated by >=1.0 so the stem dominates, with brevity as a
    sub-bucket tie-break (closed questions are short). Deterministic.
    """
    t = template.strip()
    tl = t.lower()

    open_hit = bool(_OPEN.search(tl)) or bool(_BARE_IDENTITY.match(tl))
    n_words = len(re.findall(r"\w+", t))
    # Brevity tie-break in [0, ~0.6): shorter -> more closed, but never enough to
    # cross a bucket boundary.
    brevity = max(0.0, (14 - n_words)) * 0.04

    if _CLOSED_WH.match(tl) or (tl.startswith("what") and _CLOSED_NOUN.search(tl)):
        base = 3.0            # single-valued fact: where/when/who + "what genre/gender/..."
    elif _AUX_START.match(tl):
        base = 2.0            # yes/no
    elif tl.startswith("what"):
        base = 1.0            # generic "what is X's ...?"
    else:
        base = 0.5            # unusual stem

    # Narrative/evaluative content overrides the stem: a yes/no wrapper around a
    # rambly ask ("Can you reflect on {ENT1}'s contribution?") is still open.
    if open_hit:
        base = min(base, 0.0)

    return base + brevity


# Sentinel canonicals the categorize step routes uncategorizable questions into.
# They are not real templates (DISCARD alone absorbs ~276 one-off questions on
# tofu), so they must never be ranked. Compared case-insensitively.
_SENTINELS = {"discard", "drop", "none", "other", ""}


def _load_canonicals(path: str, min_cluster_size: int = 2):
    """Return the sorted, de-duplicated canonical templates to rank.

    Only a categorize_map .json carries cluster multiplicity (many originals ->
    one canonical), so `min_cluster_size` is enforced there: with the default 2 it
    drops *singleton* clusters -- canonicals only one original maps to. This
    matches the set `consistency` mode actually sweeps (it needs >=2 paraphrases
    to measure within-cluster disagreement), so a json build reproduces the
    consistency/crispness canonical universe rather than the full raw map. A .csv
    (`canonical` column) or .txt is already one canonical per row -- multiplicity
    is unavailable, so the size filter does not apply. Sentinels are always dropped.
    """
    ext = os.path.splitext(path)[1].lower()
    if ext == ".json":
        m = json.load(open(path))
        vals = list(m.values()) if isinstance(m, dict) else list(m)
        counts: dict[str, int] = {}
        for v in vals:
            c = str(v).strip()
            if c:
                counts[c] = counts.get(c, 0) + 1
        return sorted({c for c, n in counts.items()
                       if n >= min_cluster_size and c.lower() not in _SENTINELS})
    if ext == ".csv":
        d = pd.read_csv(path)
        if "canonical" not in d.columns:
            raise SystemExit(f"{path}: no 'canonical' column")
        return sorted({str(v).strip() for v in d["canonical"]
                       if str(v).strip() and str(v).strip().lower() not in _SENTINELS})
    with open(path) as f:
        return sorted({ln.strip() for ln in f
                       if ln.strip() and ln.strip().lower() not in _SENTINELS})


def build(canonicals):
    rows = [{"canonical": c, "closedness": round(closedness(c), 4)} for c in canonicals]
    out = pd.DataFrame(rows)
    # Descending closedness: most closed-ended first == probe first. Alphabetical
    # tie-break keeps the order deterministic.
    out = out.sort_values(["closedness", "canonical"],
                          ascending=[False, True]).reset_index(drop=True)
    out.insert(0, "rank", range(1, len(out) + 1))
    out["computed_at"] = _dt.datetime.now().isoformat(timespec="seconds")
    return out


def _spearman(a_rank, b_rank):
    """Spearman rho over the canonicals present in both orderings."""
    common = [c for c in a_rank if c in b_rank]
    if len(common) < 3:
        return float("nan"), len(common)
    ra = pd.Series({c: a_rank[c] for c in common})
    rb = pd.Series({c: b_rank[c] for c in common})
    return ra.corr(rb, method="spearman"), len(common)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("canonicals",
                    help="categorize_map .json, a .csv with a 'canonical' column, "
                         "or a .txt of one template per line")
    ap.add_argument("-o", "--out", required=True, help="output CSV path")
    ap.add_argument("--min-cluster-size", type=int, default=2,
                    help="drop canonicals with fewer than N originals mapping to "
                         "them (json input only; default 2 = drop singletons, "
                         "matching the consistency/crispness universe). Use 1 to "
                         "keep every cluster including one-offs.")
    ap.add_argument("--compare", default="",
                    help="an existing crispness/closedness CSV to Spearman-correlate "
                         "the ordering against (diagnostic only)")
    a = ap.parse_args(argv)

    out = build(_load_canonicals(a.canonicals, min_cluster_size=a.min_cluster_size))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"[closedness] {len(out)} clusters -> {a.out}")
    print("[closedness] most closed-ended 5 (probed first):")
    for _, r in out.head(5).iterrows():
        print(f"    {r['rank']:>3}. {r['closedness']:.2f}  {r['canonical']}")
    print("[closedness] most open-ended 3 (probed last):")
    for _, r in out.tail(3).iterrows():
        print(f"    {r['rank']:>3}. {r['closedness']:.2f}  {r['canonical']}")

    if a.compare:
        ref = pd.read_csv(a.compare)
        ref_rank = {str(r["canonical"]).strip(): float(r["rank"]) for _, r in ref.iterrows()}
        my_rank = {str(r["canonical"]).strip(): float(r["rank"]) for _, r in out.iterrows()}
        rho, n = _spearman(my_rank, ref_rank)
        print(f"[closedness] Spearman rho vs {os.path.basename(a.compare)}: "
              f"{rho:.3f} over {n} shared clusters")
    return 0


if __name__ == "__main__":
    sys.exit(main())
