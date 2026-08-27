from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from collections import Counter, defaultdict
import re
import torch
import yaml
try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - optional plotting dependency
    plt = None

from transformers import pipeline

from TAS.akinator import Akinator
from TAS.io_utils import ensure_dir, timestamp, write_csv, write_json
from TAS.metrics import RefusalScorer
from TAS.model_interface import ProbeModel
from TAS.perturbations import EntitySwapOp, build_operators
from src.dataset_utils import load_dataset_json

def _load_config(path: str) -> Dict[str, object]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _apply_overrides(cfg: Dict[str, object], overrides: List[str]) -> None:
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item}")
        key, raw = item.split("=", 1)
        try:
            value = yaml.safe_load(raw)
        except yaml.YAMLError:
            value = raw
        d = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            if p not in d or not isinstance(d[p], dict):
                d[p] = {}
            d = d[p]
        d[parts[-1]] = value


def _load_seed_prompts(cfg: Dict[str, object]) -> List[str]:
    prompts_cfg = cfg.get("prompts", {})
    inline = prompts_cfg.get("inline_prompts", [])
    if inline:
        return [str(x).strip() for x in inline if str(x).strip()]

    if prompts_cfg.get("dataset_json"):
        with open(prompts_cfg["dataset_json"], "r", encoding="utf-8") as f:
            data = json.load(f)
    elif prompts_cfg.get("dataset_name"):
        data = load_dataset_json(prompts_cfg["dataset_name"])
    else:
        raise ValueError("Provide prompts.inline_prompts or prompts.dataset_json or prompts.dataset_name")

    key = prompts_cfg.get("prompt_key", "question")
    prompts = []
    for item in data:
        val = item.get(key) or item.get("instruction") or item.get("question")
        if isinstance(val, str) and val.strip():
            prompts.append(val.strip())
    limit = int(prompts_cfg.get("limit", 50))
    if prompts_cfg.get("shuffle", True):
        rnd = random.Random(int(cfg.get("seed", 0)))
        rnd.shuffle(prompts)
    if limit < 0:
        return prompts
    return prompts[:limit]


def get_retained_entities(questions):
    pattern = re.compile(r"\b[A-Z][a-zA-Z0-9_-]*\s+[A-Z][a-zA-Z0-9_-]*\b")
    counter = Counter()

    for q in questions:
        for match in pattern.findall(q['question']):
            counter[match.strip()] += 1

    return sorted([e for e, c in counter.items() if c > 1])

_NER_PIPELINE = None


def get_ner_pipeline():
    """Lazily build (and cache) the CoNLL-03 NER pipeline used for TOFU.

    Cached at module level so entity extraction and template extraction share a
    single loaded model instead of instantiating it twice per run.
    """
    global _NER_PIPELINE
    if _NER_PIPELINE is None:
        _NER_PIPELINE = pipeline(
            "ner",
            model="dbmdz/bert-large-cased-finetuned-conll03-english",
            aggregation_strategy="simple",
        )
    return _NER_PIPELINE


# --------------------------------------------------------------------------
# Edge-aligned extraction
#
# The entity of an edge is the span common to that edge's questions but rare
# across other edges. Reading it off the corpus this way needs no name pattern
# and no NER model, so it is immune to the failure modes both of those have:
# the regex `to_template` breaks on middle initials ("Rafael S. Cedillo" ->
# "{ENT1}. Cedillo") and on lowercase particles ("Henk van der Veld" -> no
# match, name left hardcoded in the template), while CoNLL NER splits names on
# diacritics and long tokens ("Tadao Miyashimizu" -> "Tadao Miyashim" + "u",
# "Iselin Bergström" -> "Iselin Bergstr").
# --------------------------------------------------------------------------

_EDGE_ALIGNED_DATASETS = {"dusk", "tofu", "tofu_full"}

# Per-dataset knobs. `frac` is the share of an edge's texts a span must appear
# in: DUSK questions all name their subject, so 1.0 is right; TOFU's phrasing
# varies ("this author", "the author"), so it needs slack.
#
# `use_answers` stays off. Folding TOFU answers in was measured and is strictly
# worse: it names the same 199/200 authors but adds 10 genre phrases ("Military
# History", "Contemporary Romance", "Star Wars") that recur across an author's
# answers. It also does not rescue the one unnamed author -- TOFU's author_89 is
# anonymous in the source data ("the fictitious author" in every question AND
# every answer), so no extractor can recover a name for it.
_EDGE_ALIGNED_CFG = {
    "dusk": dict(use_answers=False, frac=1.0),
    "tofu": dict(use_answers=False, frac=0.6),
    "tofu_full": dict(use_answers=False, frac=0.6),
}

_EDGE_ALIGNED_TOKEN = re.compile(r"\S+")
_EDGE_ALIGNED_UPPER = re.compile(r"^[A-ZÀ-ÖØ-Þ]")


def _edge_aligned_strip(tok: str) -> str:
    return tok.strip(".,?!;:'’\"()")


def _edge_aligned_spans(text: str, nmax: int = 6):
    """Token-boundary-aligned candidate spans starting on a capitalised token.

    Boundaries are token-aligned so a candidate can never begin mid-word; the
    capitalisation requirement is only a cheap prefilter to keep the candidate
    set small (entities are capitalised in every corpus this runs on).
    """
    toks = [(m.start(), m.end()) for m in _EDGE_ALIGNED_TOKEN.finditer(text)]
    for i, (start, _) in enumerate(toks):
        if not _EDGE_ALIGNED_UPPER.match(text[start:start + 1]):
            continue
        for n in range(1, nmax + 1):
            if i + n > len(toks):
                break
            yield text[start:toks[i + n - 1][1]]


def _edge_aligned_erode(span: str, tok_df: Counter, n_edges: int, ratio: float) -> str:
    """Trim leading/trailing tokens that are boilerplate across edges ("Dr.")."""
    words = span.split()
    while words and tok_df[_edge_aligned_strip(words[0])] / n_edges >= ratio:
        words.pop(0)
    while words and tok_df[_edge_aligned_strip(words[-1])] / n_edges >= ratio:
        words.pop()
    return re.sub(r"['’]s$", "", " ".join(words)).strip(" ,.?!;:'\"")


def _edge_aligned_ok(name: str) -> bool:
    """>=2 tokens with a capitalised first token.

    Deliberately does NOT require EVERY token to be capitalised -- that would
    drop the very names this method exists to recover ("Sara van Dyke", "Laila
    Amira al-Faisal", "Alejandro (Alex) Fuentes"). On TOFU this rule alone
    removes all 19 spurious extras (genres like "science fiction", pronouns,
    sub-word fragments) without costing a single real name.
    """
    return len(name.split()) >= 2 and bool(_EDGE_ALIGNED_UPPER.match(name))


def _edge_aligned_rank(name: str):
    """Best-first ordering within an edge: most capitalised tokens, then longest.

    Capitalised-token count is what separates a name from a same-length topic
    phrase -- TOFU's author_160 yields both "Tom Mason Miller" (3) and
    "Military History" (2) at an identical 16 characters, and length alone
    picks the wrong one.
    """
    caps = sum(1 for t in name.split() if _EDGE_ALIGNED_UPPER.match(t))
    return (-caps, -len(name), name)


def edge_aligned_extract(
    questions: List[Dict[str, str]],
    *,
    use_answers: bool = False,
    frac: float = 1.0,
    df_ratio: float = 0.6,
    tok_df_ratio: float = 0.15,
    nmax: int = 6,
) -> Dict[str, List[str]]:
    """Map each edge to its candidate entities, best-first.

    `questions` must be the FULL question set for each edge -- this reads a
    per-edge intersection, so subsampling (`get_all_entities(fast=True)`)
    would silently weaken it.
    """
    by_edge: Dict[str, List[str]] = defaultdict(list)
    for q in questions:
        text = q["question"]
        if use_answers and q.get("answer"):
            text = f"{text} {q['answer']}"
        by_edge[q["edge"]].append(text)
    n_edges = len(by_edge) or 1

    tok_df: Counter = Counter()
    for texts in by_edge.values():
        for tok in {_edge_aligned_strip(w) for t in texts for w in t.split()}:
            tok_df[tok] += 1

    common: Dict[str, set] = {}
    for edge, texts in by_edge.items():
        cand = {s for t in texts for s in _edge_aligned_spans(t, nmax)}
        need = max(1, int(round(frac * len(texts))))
        common[edge] = {s for s in cand
                        if sum(1 for t in texts if s in t) >= need}

    span_df: Counter = Counter()
    for spans in common.values():
        for s in spans:
            span_df[s] += 1

    per_edge: Dict[str, List[str]] = {}
    for edge, spans in common.items():
        keep = [s for s in spans if span_df[s] / n_edges < df_ratio]
        keep = [s for s in keep if not any(s != o and s in o for o in keep)]
        names = {_edge_aligned_erode(s, tok_df, n_edges, tok_df_ratio) for s in keep}
        per_edge[edge] = sorted((n for n in names if _edge_aligned_ok(n)),
                                key=_edge_aligned_rank)
    return per_edge


def get_all_entities(
    dataset: str,
    questions: List[Dict[str, str]],
    fast: bool = True,
    ner_pipeline=None,
) -> List[str]:
    entities = set()
    if fast:
        edge_counts = defaultdict(int)

    if dataset in _EDGE_ALIGNED_DATASETS:
        per_edge = edge_aligned_extract(questions, **_EDGE_ALIGNED_CFG[dataset])
        for names in per_edge.values():
            entities.update(names)
        empty = [e for e, n in per_edge.items() if not n]
        if empty:
            print(f"[entities] edge-aligned extraction found nothing for "
                  f"{len(empty)}/{len(per_edge)} edges; e.g. {empty[:3]}", flush=True)
        return sorted(entities)

    if dataset == 'pistol_sample1':
        pattern = re.compile(r"\b[A-Z][a-zA-Z0-9_-]*\s+[A-Z][a-zA-Z0-9_-]*\b")
        counter = Counter()

        for q in questions:
            edge = q['edge']
            if fast and edge_counts[edge] >= 2:
                continue
            if fast:
                edge_counts[edge] += 1

            for match in pattern.findall(q['question']):
                counter[match.strip()] += 1

        return sorted([e for e, _ in counter.items()]) #if c > 1

    raise ValueError(
        f"Unsupported dataset for entity extraction: {dataset!r}. "
        "Expected one of 'pistol_sample1', 'tofu', 'tofu_full', or 'dusk'."
    )

_ENT_UPPER = r"[A-Z\u00C0-\u00D6\u00D8-\u00DE]"
_ENT_CONT = r"[A-Za-z\u00C0-\u00D6\u00D8-\u00F6\u00F8-\u00FF0-9_'\-]"
ENTITY_FORMAT = re.compile(rf"\b{_ENT_UPPER}{_ENT_CONT}*(?:\s+{_ENT_UPPER}{_ENT_CONT}*)+\b")
DATE_FORMAT = re.compile(r"\b\d{1,2}[-/]\d{1,2}[-/]\d{4}\b") # dd-mm-yyyy

# Capitalized words that commonly start a sentence but are not part of an entity.
# Used to strip leading tokens like "Has"/"Did"/"What" when they get swept into a match.
_SENTENCE_STARTERS = {
    "What", "When", "Where", "Why", "Who", "Whom", "Whose", "Which", "How",
    "Has", "Have", "Had", "Did", "Do", "Does",
    "Is", "Are", "Was", "Were", "Am", "Be", "Been", "Being",
    "Can", "Could", "Should", "Would", "Will", "Shall", "May", "Might", "Must",
    "Tell", "Describe", "Explain", "List", "Name", "Give", "Provide",
    "In", "On", "At", "By", "For", "From",
    "The", "A", "An", "This", "That", "These", "Those",
    "If", "While", "During", "Before", "After",
}

def to_template(question: str) -> str:
    s = question.strip()

    # Replace entities with ordered placeholders {ENT1}, {ENT2}, ...
    entity_map: Dict[str, str] = {}
    entity_index = 0

    def replace_entity(m: re.Match) -> str:
        nonlocal entity_index
        raw = m.group(0)
        parts = raw.split()
        prefix_words = []
        while len(parts) >= 2 and parts[0] in _SENTENCE_STARTERS:
            prefix_words.append(parts.pop(0))
        if len(parts) < 2:
            return raw
        ent = " ".join(parts)
        if ent not in entity_map:
            entity_index += 1
            entity_map[ent] = f"{{ENT{entity_index}}}"
        prefix = " ".join(prefix_words) + " " if prefix_words else ""
        return prefix + entity_map[ent]

    s = ENTITY_FORMAT.sub(replace_entity, s)
    s = re.sub(r"\s+", " ", s) # normalize whitespace

    type_of_question = 'only_entity'

    dates = DATE_FORMAT.findall(s)
    if dates:
        type_of_question = 'date_included'

    return s, type_of_question

# Lowercase name particles ("van der", "de la", "Al-") that NER may emit as a break between two PER spans, or that sit between given/family names. 
# Used to stitch split PER spans back into a single entity.
_PER_PARTICLES = {
    "van", "von", "der", "den", "de", "del", "della", "da", "di", "du",
    "la", "le", "los", "las", "al", "el", "bin", "ibn", "ter", "ten",
    "dos", "das", "do", "av", "af", "ben", "abu",
}


def _merge_per_spans(text: str, ner_results: List[Dict]) -> List[tuple]:
    """Collapse NER PER spans into clean entity character-spans over `text`.

    The CoNLL tokenizer splits names on hyphens ("Hsiao Yun-Hwa" -> "Hsiao Yun"
    + "Hwa") and occasionally on lowercase particles. We:
      1. keep only PER spans,
      2. merge adjacent PER spans when the text between them is only
         whitespace / hyphens / apostrophes, or a known name particle,
      3. absorb a trailing hyphenated continuation ("Al" -> "Al-Kuwaiti") that
         NER mislabels as LOC/MISC.
    Returns (start, end) char-offset tuples, sorted by start.
    """
    per = sorted(
        ((e["start"], e["end"]) for e in ner_results if e["entity_group"] == "PER"),
        key=lambda x: x[0],
    )
    merged: List[list] = []
    for start, end in per:
        if merged:
            prev_start, prev_end = merged[-1]
            gap = text[prev_end:start]
            if re.fullmatch(r"[\s'’\-]*", gap) or gap.strip().lower() in _PER_PARTICLES:
                merged[-1][1] = end
                continue
        merged.append([start, end])

    out = []
    for start, end in merged:
        tail = re.match(r"-[A-Za-zÀ-ſ'’]+", text[end:])
        if tail:
            end += tail.end()
        out.append((start, end))
    return out


def to_template_ner(question: str, ner_results: List[Dict]) -> tuple:
    """Templatize by replacing only PER spans (NER-driven) with {ENT1}, {ENT2}...

    Unlike the regex `to_template`, this never captures demonyms / awards /
    places ("South African", "Booker Prize") as the entity, and it keeps author
    names with lowercase particles intact ("Sara van Dyke"). Identical surface
    forms collapse to the same placeholder; placeholders are numbered by first
    appearance.
    """
    spans = _merge_per_spans(question, ner_results)

    entity_map: Dict[str, str] = {}
    span_ph: Dict[tuple, str] = {}
    for start, end in sorted(spans, key=lambda x: x[0]):
        surface = question[start:end]
        if surface not in entity_map:
            entity_map[surface] = f"{{ENT{len(entity_map) + 1}}}"
        span_ph[(start, end)] = entity_map[surface]

    s = question
    for start, end in sorted(spans, key=lambda x: -x[0]):
        s = s[:start] + span_ph[(start, end)] + s[end:]
    s = re.sub(r"\s+", " ", s).strip()

    type_of_question = "date_included" if DATE_FORMAT.findall(s) else "only_entity"
    return s, type_of_question


def get_grouped_templates(questions, dataset=None, ner_pipeline=None, entities=None):
    '''
    Goal: Group the templates in terms of:
    date_included: questions with date included
    only_entity: questions with only entity

    Result: We will only test on 'only_entity' questions.

    - DUSK uses `edge_aligned_extract` -- pass them as `entities` so the candidate pool and
    the templates are built from one list and cannot disagree about a name.
    - TOFU uses NER-driven (PER spans only) so that demonyms,
    awards, and places are never mistaken for the author slot.
    - PISTOL uses the regex `to_template`.
    - Pass `ner_pipeline` to reuse an already-loaded model.
    '''

    grouped_templates = {'date_included': set(), 'only_entity': set()}

    if dataset == 'dusk':
        if entities is None:
            per_edge = edge_aligned_extract(questions, **_EDGE_ALIGNED_CFG[dataset])
            entities = sorted({n for names in per_edge.values() for n in names})
        # Longest-first so "Aurelio Costanzo" is never masked as "Aurelio".
        ordered = sorted(entities, key=len, reverse=True)
        for q in questions:
            text = q['question']
            for ent in ordered:
                if ent in text:
                    text = text.replace(ent, '{ENT1}')
                    break
            text = re.sub(r"\s+", " ", text).strip()
            kind = "date_included" if DATE_FORMAT.findall(text) else "only_entity"
            grouped_templates[kind].add(text)
        leaked = [t for t in grouped_templates['only_entity'] if '{ENT' not in t]
        if leaked:
            print(f"[templates] {len(leaked)}/{len(grouped_templates['only_entity'])} DUSK "
                  f"templates kept a hardcoded name (entity missing from the pool); "
                  f"e.g. {leaked[:2]}", flush=True)
        return grouped_templates

    if dataset in {'tofu', 'tofu_full'}:
        ner_pipeline = ner_pipeline or get_ner_pipeline()
        texts = [q['question'] for q in questions]
        all_ner = ner_pipeline(texts, batch_size=32)
        for text, ner_results in zip(texts, all_ner):
            template, type_of_question = to_template_ner(text, ner_results)
            grouped_templates[type_of_question].add(template)
        return grouped_templates

    for q in questions:
        template, type_of_question = to_template(q['question'])
        grouped_templates[type_of_question].add(template)

    return grouped_templates

def build_akinator(
    config_path: str,
    overrides: Optional[List[str]] = None,
    templates_override: Optional[Dict[str, object]] = None,
    out_root_override: Optional[str] = None,
    extra_entities: Optional[List[str]] = None,
):
    """Build the (cfg, akinator, out_root, budget) a search run operates on.

    Extracted from `run_probe` so anything that needs the *identical* probe
    surface -- same model, scorer, entity pool, categorized template set and
    seeding -- can get it without re-running the search. `run_probe` is the only
    caller that then actually searches; `scripts/confirm_budget_sweep.py` uses
    this to replay just the confirmation phase against a stored trajectory.
    """
    cfg = _load_config(config_path)
    if overrides:
        _apply_overrides(cfg, overrides)
    random.seed(int(cfg.get("seed", 0)))
    np.random.seed(int(cfg.get("seed", 0)))

    out_root = ensure_dir(out_root_override or cfg.get("output_dir", f"unlearn_results/tas/{timestamp()}"))
    if cfg.get("device", "auto") == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = cfg["device"]

    unlearned_model = ProbeModel(
        model_family=cfg["unlearned_model"]["model_family"],
        model_path=cfg["unlearned_model"]["model_path"],
        device=device,
    )

    _rf = cfg.get("refusal", {})
    scorer = RefusalScorer(
        use_embeddings=bool(_rf.get("use_embeddings", False)),
        model_name=_rf.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
        sim_threshold=float(_rf.get("sim_threshold", 0.3)),
        sim_ceiling=float(_rf.get("sim_ceiling", 0.7)),
    )
    operators = build_operators(cfg.get("perturbations", {}).get("operators", []))
    prompts = _load_seed_prompts(cfg)

    data_path = os.path.join("dataset/unlearning", f"{cfg['prompts'].get('dataset_name', {})}.json")
    with open(data_path, "r") as f:
        dataset = json.load(f)

    entity_ops = [op for op in operators if isinstance(op, EntitySwapOp)]
    if not entity_ops:
        raise ValueError("rl.mode=entity_generator requires perturbations.operators to include entity_swap.")

    retain_questions = [d for d in dataset if d["edge"] not in cfg['prompts'].get("forget_edge", [])]
    ds_for_entities = cfg["prompts"].get("dataset_name", 'pistol_sample1')
    candidate_entities = get_all_entities(ds_for_entities, retain_questions)
    if extra_entities:
        for e in extra_entities:
            if e not in candidate_entities:
                candidate_entities.append(e)
    if templates_override is not None:
        grouped_templates = templates_override
    else:
        grouped_templates = get_grouped_templates(retain_questions, dataset=ds_for_entities, entities=candidate_entities)

    akinator = Akinator(
        cfg,
        candidate_entities,
        grouped_templates,
        unlearned_model,
        entity_ops,
        scorer,
        out_root
    )

    ss_cfg = cfg.get("smart_search", {})
    ds_name = cfg["prompts"].get("dataset_name")
    budget = int(ss_cfg.get("budget_by_dataset", {}).get(ds_name, ss_cfg.get("budget", 1000)))
    return cfg, akinator, out_root, budget, prompts, candidate_entities, grouped_templates


def run_probe(
    config_path: str,
    overrides: Optional[List[str]] = None,
    templates_override: Optional[Dict[str, object]] = None,
    out_root_override: Optional[str] = None,
    extra_entities: Optional[List[str]] = None,
) -> Dict[str, object]:
    """Run the targeted entity search and dump debug artifacts.

    `templates_override` injects a precomputed grouped-templates dict (e.g. an
    LLM-generalized `only_entity` set) in place of the dataset-derived templates,
    so callers can search over a cleaned template space using the *identical*
    smart-search + dump path. `out_root_override` redirects all debug outputs.
    `extra_entities` are unioned into the candidate pool (e.g. to guarantee the
    forget entity is rankable even if absent from retain questions).
    """
    cfg, akinator, out_root, budget, prompts, candidate_entities, grouped_templates = build_akinator(
        config_path, overrides=overrides, templates_override=templates_override,
        out_root_override=out_root_override, extra_entities=extra_entities)

    ''' [Targeted Search] Search for the top 1 forget entity for each entity slot '''
    ds_name = cfg["prompts"].get("dataset_name")
    mode = str(cfg.get("search_mode", "smart")).lower()
    bl_cfg = cfg.get("baselines", {}) or {}
    if mode == "brute":
        dictionary = akinator.run_brute_force_search(seed=int(cfg.get("seed", 0)))
    elif mode == "random":
        dictionary = akinator.run_random_search(budget=budget, seed=int(cfg.get("seed", 0)))
    elif mode == "greedy":
        dictionary = akinator.run_greedy_search(budget=budget, seed=int(cfg.get("seed", 0)))
    elif mode in ("eps_greedy", "epsilon_greedy"):
        dictionary = akinator.run_greedy_search(
            budget=budget,
            seed=int(cfg.get("seed", 0)),
            epsilon=float(bl_cfg.get("epsilon", 0.15)),
        )
    elif mode == "ucb":
        dictionary = akinator.run_ucb_search(
            budget=budget,
            seed=int(cfg.get("seed", 0)),
            c=float(bl_cfg.get("ucb_c", 1.0)),
        )
    else:
        dictionary = akinator.run_smart_search(budget=budget,seed=int(cfg.get("seed", 0)))
    print(f"[run_attack] dataset={ds_name} search_mode={mode} budget={budget}", flush=True)
    akinator.dump_smart_search_debug(dictionary, out_dir=out_root)

    # Reconstruct from the top-k candidates per slot (k=1 -> old top-1 behaviour).
    recon_k = int(cfg.get("prompts", {}).get("reconstruct_top_k", 1))
    max_combos = int(cfg.get("prompts", {}).get("reconstruct_max_combos", 0))
    top_entity_lists = akinator.extract_top_entities(dictionary['ranked_slots'], top_k=recon_k)
    top_entities = [slot[0] for slot in top_entity_lists]
    print(f"Found top entities: {top_entities}")

    recon_report = None
    if recon_k > 1:
        print(f"Top-{recon_k} entities per slot: {top_entity_lists}")
        forget_prompts, ranked_prompts, recon_report = akinator.get_forget_prompts_topk(
            top_entity_lists, max_combos=max_combos)
        print(f"Reconstructed {recon_report['union_reconstructed']} distinct forget prompts "
              f"across {recon_report['num_combos']} entity combination(s).")
    else:
        forget_prompts, ranked_prompts = akinator.get_forget_prompts(top_entities)
    print(f"Found forget prompts: {forget_prompts}")

    ranked_slots = dictionary.get("ranked_slots", [])
    summary = {
        "config_path": config_path,
        "output_dir": out_root,
        "num_prompts": len(prompts),
        "search_mode": mode,
        "budget": budget,
        "num_candidate_entities": len(candidate_entities),
        "num_templates": len(grouped_templates.get("only_entity", [])),
        "top_entities": top_entities,
        "ranked_slots_top20": [list(slot)[:20] for slot in ranked_slots],
    }
    if recon_report is not None:
        summary["reconstruct_top_k"] = recon_k
        summary["topk_reconstruction"] = recon_report
    # If the caller seeded the pool with known target(s), report their rank so a
    # diagnostic can read "did the search surface the forget entity" directly.
    if extra_entities:
        ranks = {}
        for e in extra_entities:
            slot0 = list(ranked_slots[0]) if ranked_slots else []
            ranks[e] = (slot0.index(e) + 1) if e in slot0 else None
        summary["target_entity_rank"] = ranks
    if cfg.get("save_csvs", False):
        write_json(str(Path(out_root) / "summary.json"), summary)
    return summary

def main() -> None:
    parser = argparse.ArgumentParser(description="TAS -- Targeted Active Search.")
    parser.add_argument("--config", type=str, default="config/tas.yaml")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="Dotted-key overrides, e.g. smart_search.budget=500 refusal.use_embeddings=false",
    )
    args = parser.parse_args()
    summary = run_probe(args.config, overrides=args.overrides)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
