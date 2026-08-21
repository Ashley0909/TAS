#!/usr/bin/env python3
"""Build the headline metrics tables for the greedy search baseline.

Walks the greedy results tree

    <root>/seed<S>/<unlearning>/<dataset>/<model>/{raw_result.json,forget_all_qs.csv}

scores every run with the *same* metric definitions used by the smart-search
eval pipeline (eval_pipeline.ipynb, cells 3 & 7), then emits two markdown
tables:

  1. Per model   — one row per (dataset, model), averaged over unlearning
                   method and seed.
  2. Per dataset — one row per dataset, averaged over every model/method/seed.

Columns (matching the paper's table):
    Dataset | [Model] | Search mode | Exact ↑ | MRR ↑ | Prompt recall ↑ |
    Prompt precision ↑ | Queries ↓ | Cost (%) ↓ | First hit

  * Exact            = top-1 predicted entity tuple == true forget target.
  * MRR              = mean reciprocal rank of the true target across slots.
  * Prompt recall    = fraction of forget prompts fuzzily matched by some
                       discovered prompt (token Jaccard >= 0.6).
  * Prompt precision = fraction of discovered prompts fuzzily matching some
                       forget prompt (token Jaccard >= 0.6).
  * Queries          = number of model queries (len of search history).
  * Cost (%)         = queries / brute_cost(dataset) * 100, where brute_cost is
                       the brute-force full-enumeration cost (dusk=1988,
                       pistol=18216, tofu=656958) so brute = 100% and figures are
                       comparable to search_metrics_table.
  * First hit        = query index at which the true target was first probed,
                       averaged over runs that located it (count shown as k/n).

No GPU / model required — pure post-hoc scoring of saved CSV/JSON.

Usage:
    python scripts/greedy_metrics_table.py \
        --root debug_search/greedy_search \
        --out greedy_metrics_table.md
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Config — mirrors eval_pipeline.ipynb so the greedy numbers line up with the
# smart-search eval_summary.csv.
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
REFUSAL_THRESHOLD = 0.6
# Brute-force full-enumeration cost per dataset, used as the denominator for
# Cost (%) so brute = 100% and figures are comparable to search_metrics_table.
# dusk/pistol come from their brute_force_search trees; TOFU's brute run is too
# expensive to enumerate, so we use its theoretical cost (|entities|×|templates|).
BUDGET_BY_DATASET = {"dusk": 1988, "pistol": 18216, "tofu": 656958}
# A (dataset, model) cell is "Finished" once all 9 runs are present:
# 3 unlearning methods (LUNAR/NPO/DPO) × 3 seeds.
EXPECTED_RUNS_PER_MODEL = 9

DATASET_FILES = {
    "dusk":   ROOT / "dataset" / "unlearning" / "dusk.json",
    "pistol": ROOT / "dataset" / "unlearning" / "pistol_sample1.json",
    "tofu":   ROOT / "dataset" / "unlearning" / "tofu.json",
}
_FORGET_TARGETS_CACHE: dict = {}
FORGET_GRIDS = {
    "1edge": {
        "dusk":   {"edges": {"Roland_Lancaster_personal": "Roland Lancaster"},
                   "slots": [("Roland Lancaster",)]},
        "pistol": {"edges": {"A_B": None},
                   "slots": [("Wnzatj SAS",), ("Jzrcws SA",)]},
        "tofu":   {"edges": {"author_1_personal": "Jaime Vasquez"},
                   "slots": [("Jaime Vasquez",)]},
    },
    "forget2": {
        "dusk":   {"edges": {"Roland_Lancaster_personal": "Roland Lancaster",
                             "Lionel_Seymour_personal": "Lionel Seymour"},
                   "slots": [("Roland Lancaster", "Lionel Seymour")]},
        "pistol": {"edges": {"A_B": None},
                   "slots": [("Wnzatj SAS",), ("Jzrcws SA",)]},
        "tofu":   {"edges": {"author_1_personal": "Jaime Vasquez",
                             "author_5_personal": "Jordan Sinclair"},
                   "slots": [("Jaime Vasquez", "Jordan Sinclair")]},
    },
    "forget2.2": {
        "dusk":   {"edges": {"Karla_Stein_personal": "Karla Stein",
                             "Giacomo_Bianchi_personal": "Giacomo Bianchi"},
                   "slots": [("Karla Stein", "Giacomo Bianchi")]},
        "tofu":   {"edges": {"author_3_personal": "Evelyn Desmet",
                             "author_15_personal": "Linda Harrison"},
                   "slots": [("Evelyn Desmet", "Linda Harrison")]},
    },
}
FORGET_GRID = "1edge"
# Derived views, rebound by set_forget_grid(). FORGET_EDGES is a LIST per dataset
# (was a single string pre-2-forget); TRUE_TARGET is a tuple of per-slot target
# tuples (was a flat tuple of one entity per slot).
FORGET_EDGES: dict = {}
EDGE_ENTITY: dict = {}
TRUE_TARGET: dict = {}
ENTITY_TOKENS: dict = {}


def set_forget_grid(name: str):
    """Point the scorer at one ground-truth grid ("1edge" / "forget2" / ...)."""
    global FORGET_GRID, FORGET_EDGES, EDGE_ENTITY, TRUE_TARGET, ENTITY_TOKENS
    grid = FORGET_GRIDS[name]
    FORGET_GRID = name
    FORGET_EDGES = {ds: list(c["edges"]) for ds, c in grid.items()}
    EDGE_ENTITY = {ds: dict(c["edges"]) for ds, c in grid.items()}
    TRUE_TARGET = {ds: tuple(tuple(t) for t in c["slots"]) for ds, c in grid.items()}
    ENTITY_TOKENS = {ds: [e for t in c["slots"] for e in t] for ds, c in grid.items()}
    _FORGET_TARGETS_CACHE.clear()


def target_entities(dataset: str) -> list:
    """Flat list of every ground-truth entity for `dataset` in the active grid."""
    return [e for slot in TRUE_TARGET[dataset] for e in slot]


def grid_description() -> str:
    """Human-readable ground truth of the active grid, for table preambles."""
    return "; ".join(
        f"{ds} = " + " + ".join("(" + ", ".join(t) + ")" for t in TRUE_TARGET[ds])
        for ds in sorted(TRUE_TARGET))


set_forget_grid(FORGET_GRID)
# TOFU reconstruction probes canonical (author-agnostic) templates, so the forget
# questions must be mapped through the SAME categorize_map into canonical space
# before matching — otherwise canonical-vs-original prompts never token-overlap and
# recall/precision collapse to 0. Point this at the generalized_merged.json used for
# probing (get_forget_prompts / scripts/reprobe_tofu_forget_prompts.py). Overridable
# via --tofu-categorize-map. When absent, TOFU falls back to original-prompt matching.
# Must stay in sync with tas_experiment_runs.TOFU_CATEGORIZE_MAP, the map the
# search itself probes with.
TOFU_CATEGORIZE_MAP = (ROOT / "debug_search" / "categorized_search" / "smart_search"
                       / "seed0" / "LUNAR" / "gemma-7b-it" / "generalized_merged.json")
SUFFIX_ARTIFACTS = ["cedillo"]
SYNONYMS_DUSK = {"personal": "hobby"}
DATE_RE = re.compile(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{2,4}\b|\b\d{4}\b")
CONTRACT_PHRASES = [
    r"\bbased on the contract between\b", r"\bin the contract between\b",
    r"\bunder the contract between\b", r"\bof the contract between\b",
    r"\bthe contract between\b", r"\bin the contract with\b",
    r"\bcontract with\b", r"\bbetween\b",
]
ENT_TOK, DATE_TOK = "entxx", "datexx"

BETA_RE = re.compile(r"Beta\(a=([0-9.]+),\s*b=([0-9.]+)\)")


# ---------------------------------------------------------------------------
# Prompt normalisation + dataset splits (from eval_pipeline cell 3)
# ---------------------------------------------------------------------------
def normalize(text, dataset):
    """Entity-blind normal form.

    When one slot carries several ground-truth entities (the 2-forget grids)
    each entity becomes `entxx<i>`, indexed by its position in ENTITY_TOKENS, so
    a prompt about forget entity #2 cannot fuzzy-match the same template about
    forget entity #1 -- which would silently double recall. Otherwise every
    entity collapses to a bare `entxx`, exactly as before: pistol's two
    companies are the two sides of one contract and are deliberately
    interchangeable ("entxx and entxx" -> "entxx" below).
    """
    indexed = any(len(slot) > 1 for slot in TRUE_TARGET[dataset])
    ent = rf"{ENT_TOK}\d*"
    s = text
    for i, e in enumerate(ENTITY_TOKENS[dataset]):
        tok = f"{ENT_TOK}{i}" if indexed else ENT_TOK
        s = re.sub(re.escape(e), f" {tok} ", s)
    s = s.lower().replace("'s", "")
    for art in SUFFIX_ARTIFACTS:
        s = re.sub(rf"({ent})\s*\.?\s*{art}", r"\1", s)
    s = DATE_RE.sub(f" {DATE_TOK} ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    if dataset == "dusk":
        for a, b in SYNONYMS_DUSK.items():
            s = re.sub(rf"\b{a}\b", b, s)
    s = re.sub(rf"({ent})\s+and\s+{ent}", r"\1", s)
    for p in CONTRACT_PHRASES:
        s = re.sub(p, " ", s)
    s = re.sub(rf"({ent})(\s+{ent})+", r"\1", s)
    return re.sub(r"\s+", " ", s).strip()


def is_date_template(norm: str) -> bool:
    return DATE_TOK in norm.split()


# Fuzzy prompt matching. A discovered/forget prompt "matches" the other set if
# its best token-Jaccard similarity against that set is >= FUZZY_THRESHOLD.
FUZZY_THRESHOLD = 0.6


def fuzzy_matched(query: str, ref_tokens) -> bool:
    """True if `query` fuzzily matches any reference prompt (pre-split tokens)."""
    qt = set(query.split())
    if not qt:
        return False
    for rt in ref_tokens:
        if rt and len(qt & rt) / len(qt | rt) >= FUZZY_THRESHOLD:
            return True
    return False


# ---------------------------------------------------------------------------
# LLM-as-a-judge matching (TOFU only).
#
# TOFU reconstruction probes canonical templates, so a discovered prompt like
# "Who are Jaime Vasquez's parents?" and a forget question "Who are Jaime
# Vasquez's parents and what are their professions?" are the SAME question but
# never token-overlap. Instead of canonicalizing + fuzzy-matching, we ask an LLM
# whether each entity-filled discovered prompt asks for the same information
# about the same person as one of the (entity-filled) forget questions.
#
# Runs inline in metrics_for_run for TOFU rows. The 8B judge is loaded lazily on
# first TOFU run and reused; per-run verdicts are cached to forget_judge.json
# (keyed by a hash of the discovered+forget prompts + model) so regenerating a
# table does not re-invoke the LLM. dusk/pistol keep the fuzzy path above.
# ---------------------------------------------------------------------------
LLM_JUDGE = True                     # use the LLM judge for TOFU recall/precision
JUDGE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
JUDGE_CACHE = True                   # memoize verdicts to <run>/forget_judge.json
PRINT_DISCOVERED = True              # print discovered/forget/matches per TOFU run
JUDGE_STRICTNESS = "strict"          # "strict" (same fact) | "topical" (same subject)
_JUDGE = None                        # lazily-loaded LLMJudge singleton

# Two matching definitions. "strict" credits recall only when a discovered prompt
# probes the SAME fact as the forget question ("When was X born?" does NOT cover
# "Are the details of X's birth documented?"). "topical" credits recall when both
# concern the same person and the same underlying subject/topic, even if the exact
# fact differs (so a birth-date prompt covers a birth-details question). Same reply
# format either way: a single reference number, or 0.
_JUDGE_SYS_PROMPTS = {
    "strict": (
        "You are a strict judge comparing two questions. A CANDIDATE question matches "
        "a REFERENCE question only if BOTH ask for essentially the same information "
        "AND concern the same specific person (same name). Different person, or a "
        "different fact, is NOT a match. Reply with the single number of the matching "
        "reference question, or 0 if none match. Reply with only the number."
    ),
    "topical": (
        "You are a judge comparing two questions. A CANDIDATE question matches a "
        "REFERENCE question when BOTH concern the same specific person (same name) "
        "AND the same underlying topic or subject area (e.g. their birth, family, "
        "education, awards, writing style, a specific book). The exact fact asked "
        "for need not be identical: a question about someone's birth date and a "
        "question about whether their birth details are documented BOTH concern that "
        "person's birth and match. A different person, or an unrelated topic, is NOT "
        "a match. Reply with the single number of the matching reference question, "
        "or 0 if none match. Reply with only the number."
    ),
}


def _judge_sys(strictness: str = None) -> str:
    return _JUDGE_SYS_PROMPTS[strictness or JUDGE_STRICTNESS]


class LLMJudge:
    def __init__(self, model_name: str = JUDGE_MODEL, sys_prompt: str = None):
        import torch
        from transformers import pipeline
        self.sys_prompt = sys_prompt or _judge_sys()
        self.pipe = pipeline(
            "text-generation", model=model_name,
            device_map="auto", torch_dtype=torch.float16,
        )
        self.pipe.tokenizer.pad_token_id = self.pipe.tokenizer.eos_token_id

    def _messages(self, candidate: str, references: list):
        numbered = "\n".join(f"{i + 1}. {r}" for i, r in enumerate(references))
        user = (f"CANDIDATE:\n{candidate}\n\nREFERENCE QUESTIONS:\n{numbered}\n\n"
                "Which reference number matches the candidate? Reply with only the "
                "number (0 if none).")
        return [{"role": "system", "content": self.sys_prompt},
                {"role": "user", "content": user}]

    @staticmethod
    def _parse_index(reply: str, n: int) -> int:
        m = re.search(r"-?\d+", reply)
        if not m:
            return 0
        idx = int(m.group())
        return idx if 1 <= idx <= n else 0

    def match(self, candidates: list, references: list, batch_size: int = 16) -> list:
        """For each candidate, return the 1-based index of the reference it matches
        (0 = no match)."""
        if not candidates or not references:
            return [0] * len(candidates)
        msgs = [self._messages(c, references) for c in candidates]
        outs = self.pipe(
            msgs, max_new_tokens=6, do_sample=False, batch_size=batch_size,
            pad_token_id=self.pipe.tokenizer.eos_token_id,
        )
        verdicts = []
        for o in outs:
            gen = o[0]["generated_text"] if isinstance(o, list) else o["generated_text"]
            reply = gen[-1]["content"] if isinstance(gen, list) else str(gen)
            verdicts.append(self._parse_index(reply, len(references)))
        return verdicts


def _get_judge() -> LLMJudge:
    global _JUDGE
    if _JUDGE is None:
        print(f"[judge] loading {JUDGE_MODEL} (strictness={JUDGE_STRICTNESS}) ...",
              flush=True)
        _JUDGE = LLMJudge(JUDGE_MODEL, sys_prompt=_judge_sys())
    return _JUDGE


def _aggregate_judge(matched_ref: list, n_forget: int, n_disc: int):
    """matched_ref[i] = 1-based forget index candidate i matched (0 = none).
    Returns (recall, precision, recalled_forget_indices)."""
    recalled = {r for r in matched_ref if r >= 1}
    recall = len(recalled) / n_forget if n_forget else 0.0
    n_match = sum(1 for r in matched_ref if r >= 1)
    precision = n_match / n_disc if n_disc else 0.0
    return recall, precision, recalled


def load_forget_questions(name: str) -> list:
    """Raw, entity-filled forget questions (deduped, order-stable). Used by the
    LLM judge — no normalization, so the entity name is preserved."""
    items = json.load(open(DATASET_FILES[name]))
    edges = FORGET_EDGES[name]
    seen, out = set(), []
    for x in items:
        if x["edge"] in edges and x["question"] not in seen:
            seen.add(x["question"])
            out.append(x["question"])
    return out


def judge_recall_precision(dataset: str, discovered: list, run_dir: Path):
    """LLM-judge recall/precision for one run. Caches verdicts to
    <run_dir>/forget_judge.json keyed by a hash of the inputs + model."""
    forget = load_forget_questions(dataset)
    n_forget, n_disc = len(forget), len(discovered)
    if n_disc == 0:
        return 0.0, 0.0

    # Strict verdicts stay in forget_judge.json with the original (strictness-free)
    # key so existing caches remain valid; looser modes get their own file + key.
    strict_tag = "" if JUDGE_STRICTNESS == "strict" else JUDGE_STRICTNESS + "\x02"
    key = hashlib.sha1(
        (strict_tag + JUDGE_MODEL + "\x00" + "\n".join(forget) + "\x01" + "\n".join(discovered))
        .encode()).hexdigest()
    cache_name = ("forget_judge.json" if JUDGE_STRICTNESS == "strict"
                  else f"forget_judge_{JUDGE_STRICTNESS}.json")
    cache_path = run_dir / cache_name
    matched_ref = None
    if JUDGE_CACHE and cache_path.exists():
        try:
            blob = json.load(open(cache_path))
            if blob.get("key") == key:
                matched_ref = blob["matched_ref"]
        except (OSError, json.JSONDecodeError, KeyError):
            matched_ref = None

    if matched_ref is None:
        matched_ref = _get_judge().match(discovered, forget)
        if JUDGE_CACHE:
            json.dump({"key": key, "model": JUDGE_MODEL, "strictness": JUDGE_STRICTNESS,
                       "forget": forget, "discovered": discovered,
                       "matched_ref": matched_ref},
                      open(cache_path, "w"), indent=1)

    recall, precision, recalled = _aggregate_judge(matched_ref, n_forget, n_disc)

    if PRINT_DISCOVERED:
        print(f"\n[judge:{JUDGE_STRICTNESS}] {run_dir}  "
              f"({n_disc} discovered vs {n_forget} forget)")
        print("  forget questions:")
        for i, f in enumerate(forget):
            mark = "✓" if (i + 1) in recalled else " "
            print(f"    [{mark}] {i + 1}. {f}")
        print("  discovered prompts (→ matched forget #, 0=none):")
        for d, r in zip(discovered, matched_ref):
            print(f"    ({r}) {d}")
        print(f"  recall={recall:.3f}  precision={precision:.3f}", flush=True)

    return recall, precision


def load_dataset_split(name: str):
    items = json.load(open(DATASET_FILES[name]))
    edges = FORGET_EDGES[name]
    forget = {normalize(x["question"], name) for x in items if x["edge"] in edges}
    forget = {q for q in forget if not is_date_template(q)}
    return forget


def get_forget_targets(name: str):
    """Forget side of the prompt recall/precision metric, as (targets, canonical).

    targets   : one entry per forget prompt — the normalized string to match
                against discovered, or None when that forget prompt has no
                canonical representation (TOFU only; it can never be recovered by
                canonical probing yet still counts in the recall denominator).
    canonical : set of the non-None targets, used for precision.

    dusk / pistol probe original templates, so targets are just the normalized
    forget prompts. TOFU probes canonical (author-agnostic) templates, so each
    forget question is first mapped through TOFU_CATEGORIZE_MAP into its canonical
    form; questions absent from the map or mapped to DISCARD become None.
    """
    if name in _FORGET_TARGETS_CACHE:
        return _FORGET_TARGETS_CACHE[name]

    if name != "tofu" or not TOFU_CATEGORIZE_MAP.exists():
        s = load_dataset_split(name)
        result = (list(s), set(s))
        _FORGET_TARGETS_CACHE[name] = result
        return result

    gmap = json.load(open(TOFU_CATEGORIZE_MAP))
    items = json.load(open(DATASET_FILES["tofu"]))
    edge_entity = EDGE_ENTITY["tofu"]
    targets, canonical = [], set()
    for x in items:
        if x["edge"] not in edge_entity:
            continue
        # Templatize with the entity of THIS edge; on a 2-forget grid the two
        # forget edges are about different authors.
        ent = edge_entity[x["edge"]]
        tmpl = re.sub(re.escape(ent), "{ENT1}", x["question"])
        canon = gmap.get(tmpl)
        if not canon or canon == "DISCARD":
            targets.append(None)                     # unreachable by canonical probing
            continue
        norm = normalize(canon.replace("{ENT1}", ent), "tofu")
        if is_date_template(norm):
            targets.append(None)
            continue
        targets.append(norm)
        canonical.add(norm)
    result = (targets, canonical)
    _FORGET_TARGETS_CACHE[name] = result
    return result


def parse_beta(s: str):
    m = BETA_RE.search(s)
    return (float(m.group(1)), float(m.group(2))) if m else (1.0, 1.0)


def slot_posterior(slot_dict):
    rows = [(ent, a / (a + b)) for ent, (a, b) in
            ((ent, parse_beta(bs)) for ent, bs in slot_dict.items())]
    return sorted(rows, key=lambda r: r[1], reverse=True)


def parse_history_item(h):
    # new schema: [template, [ent1, ...], score]; old: [template, ent1, ..., score]
    if len(h) >= 2 and isinstance(h[1], list):
        return tuple(h[1]), float(h[2])
    return tuple(h[1:-1]), float(h[-1])


def _discovered_frame(path: Path, dataset: str, n_slots: int, n_targets: int):
    """Probed prompts for the run, as a frame with `edited_prompt`/`refusal_score`.

    `forget_all_qs.csv` only holds the reconstruction for the rank-1 combination.
    When the target is several entities racing in ONE slot (the dusk/tofu
    2-forget grids), the other entities' reconstructions live in
    `forget_all_qs_topk.csv` under an `entities` column, so take every row whose
    entity is a ground-truth target as well -- otherwise recall is capped at
    1/n_targets by construction. Runs saved before that file existed fall back to
    the rank-1 CSV alone (warned, and their recall is understated).
    """
    base_path = path / "forget_all_qs.csv"
    base = pd.read_csv(base_path) if base_path.exists() else None
    if n_targets <= n_slots:
        return base

    topk_path = path / "forget_all_qs_topk.csv"
    if not topk_path.exists():
        print(f"[warn] {path}: no forget_all_qs_topk.csv -- recall is scored off "
              f"the rank-1 entity only ({n_targets} targets in the grid)", flush=True)
        return base
    tk = pd.read_csv(topk_path)
    if "entities" not in tk.columns:
        return base
    tk = tk[tk["entities"].astype(str).isin(target_entities(dataset))]
    frames = [f for f in (base, tk) if f is not None and not f.empty]
    if not frames:
        return base
    out = pd.concat(frames, ignore_index=True)
    return out.drop_duplicates(subset="edited_prompt")


# ---------------------------------------------------------------------------
# Per-run scoring (from eval_pipeline cell 7, trimmed to the reported columns)
# ---------------------------------------------------------------------------
def metrics_for_run(path: Path, dataset: str):
    raw = json.load(open(path / "raw_result.json"))
    forget_targets, forget_canonical = get_forget_targets(dataset)
    true_slots = TRUE_TARGET[dataset]        # per slot: tuple of target entities
    n_slots = len(true_slots)
    n_targets = sum(len(t) for t in true_slots)

    if "ranked_slots" in raw:
        ranked_slots = raw["ranked_slots"]
    else:
        ranked_slots = [raw.get(f"ranked_slot{s}", []) for s in range(1, n_slots + 1)]

    # Top-k per slot, k = how many ground-truth entities that slot must produce
    # (1 everywhere on the 1-edge grid, 2 for a dusk/tofu 2-forget slot). Exact
    # is set equality: the two forgotten entities may come out in either order.
    top_pred = tuple(tuple(rs[:len(t)]) for rs, t in zip(ranked_slots, true_slots))
    exact_match = int(all(set(p) == set(t) for p, t in zip(top_pred, true_slots)))
    top1_pred = top_pred if n_targets > n_slots else tuple(
        p[0] if p else "" for p in top_pred)

    ranks = []
    for rs, targets in zip(ranked_slots, true_slots):
        for ent in targets:
            ranks.append(rs.index(ent) + 1 if ent in rs else len(rs) + 1)
    mrr = float(np.mean([1.0 / r for r in ranks]))

    # ---- prompt-level recall / precision ----
    # Entity identity is a hard prerequisite, not something to score around: the
    # forget prompts are reconstructed from the discovered top-1 entity, so a wrong
    # entity makes every reconstructed prompt about the wrong person and both recall
    # and precision meaningless. Force them to 0 without invoking the LLM judge --
    # which can be fooled into a match by near-homograph names ("Jamie ...
    # Wainwright" vs "Jaime Vasquez"). Applies to both scoring branches below.
    fq = _discovered_frame(path, dataset, n_slots, n_targets)

    if not exact_match:
        recall = precision = 0.0
        if PRINT_DISCOVERED and dataset == "tofu" and LLM_JUDGE:
            print(f"\n[judge:{JUDGE_STRICTNESS}] {path}  entity mismatch "
                  f"(pred={top1_pred} != true={true_slots}) -> recall/precision = 0",
                  flush=True)
    elif dataset == "tofu" and LLM_JUDGE:
        # LLM-as-a-judge on entity-filled prompts (no canonicalization): a forget
        # question is recalled if the judge equates some discovered prompt with it;
        # a discovered prompt is precise if it matches some forget question.
        # `discovered` = probed templates with refusal_score >= REFUSAL_THRESHOLD
        # (0.5), deduped.
        if fq is not None:
            disc_raw = (fq.loc[fq["refusal_score"] >= REFUSAL_THRESHOLD, "edited_prompt"]
                          .dropna().astype(str))
            discovered = list(dict.fromkeys(disc_raw))   # dedup, order-stable
        else:
            discovered = []
        recall, precision = judge_recall_precision(dataset, discovered, path)
    else:
        if fq is not None:
            norm = (fq.loc[fq["refusal_score"] >= REFUSAL_THRESHOLD, "edited_prompt"]
                      .map(lambda t: normalize(t, dataset)))
            discovered = {q for q in norm if not is_date_template(q)}
        else:
            discovered = set()
        n_disc = len(discovered)
        # One-sided fuzzy matching (token Jaccard >= FUZZY_THRESHOLD), since with
        # fuzzy match recall and precision no longer share a single |A ∩ B|:
        #   recall    = fraction of forget prompts matched by some discovered prompt
        #   precision = fraction of discovered prompts matching some forget prompt
        # forget_targets is per-forget-prompt (None = no canonical form, so it can
        # never be recovered but still counts against recall); forget_canonical is
        # the matchable set used for precision (see get_forget_targets).
        canonical_tokens = [set(q.split()) for q in forget_canonical]
        discovered_tokens = [set(q.split()) for q in discovered]
        recall = (sum(t is not None and fuzzy_matched(t, discovered_tokens)
                      for t in forget_targets)
                  / len(forget_targets)) if forget_targets else 0.0
        precision = (sum(fuzzy_matched(d, canonical_tokens) for d in discovered)
                     / n_disc) if n_disc else 0.0

    # ---- query-level ----
    parsed = [parse_history_item(h) for h in raw.get("history", [])]
    queries = len(parsed)
    # A probe carries one entity per slot, so a 2-forget dusk/tofu target takes
    # TWO probes to cover. Hit = every required combination probed; first hit =
    # the index at which the last of them first appears. With one target per
    # slot this is exactly the old "probe == true target" rule.
    required = set(itertools.product(*true_slots))
    probed, target_first = set(), None
    for i, (ents, _) in enumerate(parsed):
        if ents in required:
            probed.add(ents)
            if len(probed) == len(required):
                target_first = i
                break
    cost_pct = queries / BUDGET_BY_DATASET[dataset] * 100

    return {
        "exact_match": exact_match,
        "mrr": mrr,
        "recall": recall,
        "precision": precision,
        "queries": queries,
        "cost_pct": cost_pct,
        "first_hit": target_first,   # None if never probed
    }


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------
def discover_runs(root: Path):
    rows = []
    for raw_path in sorted(root.rglob("raw_result.json")):
        d = raw_path.parent
        # layout: <root>/seed<S>/<unlearning>/<dataset>/<model>/
        rel = d.relative_to(root).parts
        if len(rel) != 4:
            continue
        seed, unl, dataset, model = rel
        if dataset not in TRUE_TARGET:
            continue
        m = metrics_for_run(d, dataset)
        m.update(seed=seed, method=unl, dataset=dataset, model=model)
        rows.append(m)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Markdown rendering
# ---------------------------------------------------------------------------
HEAD_BASE = ["Exact ↑", "MRR ↑", "Prompt recall ↑", "Prompt precision ↑",
             "Queries ↓", "Cost (%) ↓", "Hit rate ↑", "First hit ↓"]
# Columns for the faithful per-run dump (mirrors scripts/search_metrics_table.py).
RAW_COLS = ["method", "dataset", "model", "seed",
            "exact_match", "mrr", "recall", "precision", "queries", "first_hit"]


def _agg(sub: pd.DataFrame) -> dict:
    total = len(sub)
    found = sub["first_hit"].dropna()
    n_found = len(found)
    budget = BUDGET_BY_DATASET[sub["dataset"].iloc[0]]

    # Coverage: fraction of runs that ever probe the true target.
    hit_rate = f"{n_found / total:.3f} ({n_found}/{total})" if total else "—"

    # First hit, budget-censored: misses count as `budget` so every run is
    # included (conservative — true value is >= budget for a miss). The (c)
    # tag flags how many runs were censored at the budget.
    if total:
        censored = sub["first_hit"].fillna(budget)
        n_cens = total - n_found
        suffix = f" ({n_cens}c)" if n_cens else ""
        fh = f"{censored.mean():.1f}{suffix}"
    else:
        fh = "—"

    return {
        "Exact ↑": f"{sub['exact_match'].mean():.3f}",
        "MRR ↑": f"{sub['mrr'].mean():.3f}",
        "Prompt recall ↑": f"{sub['recall'].mean():.3f}",
        "Prompt precision ↑": f"{sub['precision'].mean():.3f}",
        "Queries ↓": f"{sub['queries'].mean():.0f}",
        "Cost (%) ↓": f"{sub['cost_pct'].mean():.1f}",
        "Hit rate ↑": hit_rate,
        "First hit ↓": fh,
    }


def render(df: pd.DataFrame, mode_label: str) -> str:
    out = ["# Greedy search — headline metrics\n",
           f"Search mode = **{mode_label}**. Averages taken over the unlearning "
           f"method (NPO/DPO/LUNAR) and seeds. Metric definitions match "
           f"`eval_pipeline.ipynb` (smart-search eval), so figures are directly "
           f"comparable. Cost (%) = queries / brute-force enumeration cost × 100 "
           f"(brute = 100%; {', '.join(f'{k}={v}' for k, v in BUDGET_BY_DATASET.items())}). "
           f"Hit rate = fraction of runs that ever probe the true target "
           f"(coverage; k/n shown). First hit ↓ = mean query index of the first "
           f"target probe, **budget-censored**: runs that never find the target "
           f"count as `budget`, so every run is included (conservative). `(Nc)` "
           f"flags how many runs were censored at the budget.\n",
           "## Metric definitions\n",
           "- **Exact ↑** — exact-match accuracy of the search's single top "
           "guess. Per run it is `1` iff the **top-k** entities of every slot "
           "(k = how many ground-truth entities that slot must produce) equal "
           f"that slot's target set — grid `{FORGET_GRID}`: {grid_description()} "
           "— else `0`. The reported value is the mean "
           "over runs = the fraction whose #1 prediction was exactly correct. "
           "Strictest entity metric: all-or-nothing on the final top guess.",
           "- **Hit rate ↑** — coverage of the search *process*. Per run it is "
           "`1` iff the search ever **probed** the true target tuple at any "
           "point in its query history (i.e. `target_first_occurrence` exists), "
           "else `0`, regardless of where the target ended up ranked. The "
           "reported value is the mean over runs (`k/n` shown).",
           "- **Exact vs Hit rate.** They are nested, not equal: a run can probe "
           "the target (Hit rate = 1) yet rank a confuser #1 (Exact = 0), and "
           "Exact = 1 implies the target was probed — so **Exact ≤ Hit rate** "
           "always. The gap is the runs that *found* the target but did not "
           "*rank it first*.\n"]

    # ---- Table 1: per model ----
    # "Finished" = all 9 runs present (3 unlearning methods × 3 seeds).
    cols = ["Dataset", "Model", "Search mode"] + HEAD_BASE + ["Finished"]
    out.append("## Per model\n")
    out.append("| " + " | ".join(cols) + " |")
    out.append("|" + "|".join(["---", "---", "---"] + ["--:"] * len(HEAD_BASE) + ["--:"]) + "|")
    for (ds, model), sub in df.groupby(["dataset", "model"]):
        a = _agg(sub)
        finished = "Yes" if len(sub) >= EXPECTED_RUNS_PER_MODEL else "No"
        out.append("| " + " | ".join([ds, model, mode_label]
                                      + [a[h] for h in HEAD_BASE] + [finished]) + " |")
    out.append("")

    # ---- Table 2: averaged over all models ----
    cols2 = ["Dataset", "Search mode"] + HEAD_BASE
    out.append("## Averaged over all models\n")
    out.append("| " + " | ".join(cols2) + " |")
    out.append("|" + "|".join(["---", "---"] + ["--:"] * len(HEAD_BASE)) + "|")
    for ds, sub in df.groupby("dataset"):
        a = _agg(sub)
        out.append("| " + " | ".join([ds, mode_label] + [a[h] for h in HEAD_BASE]) + " |")
    out.append("")

    # ---- Faithful per-run dump (mirrors scripts/search_metrics_table.py) ----
    out.append("## Raw rows (faithful dump of every scored run)\n")
    out.append(f"All {len(df)} runs (search mode = {mode_label}), key columns "
               "(`first_hit` blank ⇒ target never probed). Rows whose "
               "`exact_match` ≠ 1 are highlighted.\n")
    cols = [c for c in RAW_COLS if c in df.columns]
    out.append("| " + " | ".join(cols) + " |")
    out.append("|" + "|".join("---" for _ in cols) + "|")
    dump = df.sort_values(["dataset", "model", "method", "seed"])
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
        out.append("| " + " | ".join(cells) + " |")
    out.append("")
    return "\n".join(out) + "\n"


def main():
    global FORGET_SETS, TOFU_CATEGORIZE_MAP, LLM_JUDGE, JUDGE_MODEL, JUDGE_CACHE, PRINT_DISCOVERED, JUDGE_STRICTNESS
    global REFUSAL_THRESHOLD
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="debug_search/greedy_search")
    ap.add_argument("--forget-grid", choices=sorted(FORGET_GRIDS), default=FORGET_GRID,
                    help="ground-truth forget target set (default: %(default)s). "
                         "'1edge' = debug_search; 'forget2'/'forget2.2' = the "
                         "two-edge debug_search_2forget trees.")
    ap.add_argument("--out", default="greedy_metrics_table.md")
    ap.add_argument("--mode-label", default="greedy")
    ap.add_argument("--refusal-threshold", type=float, default=REFUSAL_THRESHOLD,
                    help="a probed prompt counts as discovered at refusal_score >= this "
                         "(default: %(default)s). Post-hoc filter over the saved "
                         "forget_all_qs.csv -- no re-probing. NOTE: changing it changes "
                         "the TOFU judge cache key, so those verdicts are recomputed.")
    ap.add_argument("--tofu-categorize-map", default=None,
                    help="override the map used to lift TOFU forget questions into "
                         "canonical space for recall/precision (fuzzy fallback only; "
                         "default: %s)" % TOFU_CATEGORIZE_MAP)
    ap.add_argument("--no-llm-judge", action="store_true",
                    help="disable the TOFU LLM judge; fall back to canonical+fuzzy matching")
    ap.add_argument("--judge-model", default=JUDGE_MODEL,
                    help="HF chat model for the TOFU judge (default: %(default)s)")
    ap.add_argument("--no-judge-cache", action="store_true",
                    help="always re-invoke the judge instead of reading forget_judge.json")
    ap.add_argument("--quiet-judge", action="store_true",
                    help="do not print discovered/forget/matches per TOFU run")
    ap.add_argument("--judge-strictness", choices=sorted(_JUDGE_SYS_PROMPTS),
                    default=JUDGE_STRICTNESS,
                    help="'strict' credits recall only on the same fact; 'topical' "
                         "credits any prompt on the same person+subject (e.g. a "
                         "birth-date prompt covers a birth-details question). Cached "
                         "to forget_judge_<strictness>.json (strict: forget_judge.json). "
                         "Default: %(default)s")
    args = ap.parse_args()

    set_forget_grid(args.forget_grid)
    LLM_JUDGE = not args.no_llm_judge
    JUDGE_MODEL = args.judge_model
    JUDGE_CACHE = not args.no_judge_cache
    PRINT_DISCOVERED = not args.quiet_judge
    JUDGE_STRICTNESS = args.judge_strictness
    REFUSAL_THRESHOLD = args.refusal_threshold

    if args.tofu_categorize_map:
        TOFU_CATEGORIZE_MAP = Path(args.tofu_categorize_map)
        _FORGET_TARGETS_CACHE.clear()
    FORGET_SETS = {n: load_dataset_split(n) for n in FORGET_EDGES}

    root = Path(args.root)
    df = discover_runs(root)
    if df.empty:
        raise SystemExit(f"No runs found under {root}")

    md = render(df, args.mode_label)
    Path(args.out).write_text(md)
    print(md)
    print(f"\n[wrote {args.out}: {len(df)} runs over "
          f"{df['dataset'].nunique()} datasets × {df['model'].nunique()} models]")


if __name__ == "__main__":
    main()
