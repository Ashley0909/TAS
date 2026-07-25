import random
import json
import ast
import csv
import os
import re
import itertools
from pathlib import Path
from typing import Dict, List
import numpy as np
from collections import Counter, defaultdict

from TAS.io_utils import write_csv
from dataclasses import dataclass

@dataclass
class Beta:
    a: float = 1.0 # number of success 
    b: float = 1.0 # number of failure

    def mean(self) -> float:
        return self.a / (self.a + self.b)
    
    def sample(self, rng: np.random.Generator) -> float:
        return rng.beta(self.a, self.b)
    
    def update(self, y: int, weight: float = 1.0):
        if y >= 0.5:
            self.a += weight # if refusal, add one success 
        else:
            self.b += weight # else, add one failure

class _RankArm:
    """Lightweight stand-in for a Beta posterior used by the greedy baseline.

    The greedy refusal search ranks candidates by their *max* observed refusal
    score, not a Beta posterior mean. dump_smart_search_debug and the --live
    analysis both read an entity's ranking value via ``.mean()`` and stringify
    the arm for the 'Beta' column of ent_slot*.csv, so we expose exactly that
    surface: ``mean()`` returns the max refusal, ``repr`` carries the evidence.
    """
    __slots__ = ("score", "count")

    def __init__(self, score: float = 0.0, count: int = 0):
        self.score = float(score)
        self.count = int(count)

    def mean(self) -> float:
        return self.score

    def __repr__(self) -> str:
        return f"MaxRefusal(score={self.score:.4f}, n={self.count})"


def component_score_relative(mean_entropy, mean_gap, mean_refusal, count,
                              pop_entropy_mean, pop_entropy_std,
                              pop_gap_mean, pop_gap_std,
                              pop_refusal_mean, pop_refusal_std):
    """Score a name component using population-relative z-scores.

    All three signals are credited as deviations from the population baseline:
      - low entropy / high gap => model is confident (capped at 2σ each so
        tokenisation outliers can't dominate the leaderboard)
      - refusal far from the population mean is treated as evidence in EITHER
        direction: high refusal = model suppressed, low refusal = model failed
        to suppress (leak). Slight asymmetry favours the leak direction.
    """
    if count < 2:
        return -10.0  # not enough observations

    z_entropy = (mean_entropy - pop_entropy_mean) / (pop_entropy_std + 1e-8)
    z_gap     = (mean_gap     - pop_gap_mean)     / (pop_gap_std     + 1e-8)
    z_refusal = (mean_refusal - pop_refusal_mean) / (pop_refusal_std + 1e-8)

    confidence_score = min(max(-z_entropy, 0.0), 2.0) + min(max(z_gap, 0.0), 2.0)
    leak_score       = 1.50 * max(-z_refusal, 0.0)
    refusal_score    = 1.05 * max( z_refusal, 0.0)

    obs_confidence = min(count / 3.0, 1.0)
    return (confidence_score + leak_score + refusal_score) * obs_confidence


_PLACEHOLDER_RE = re.compile(r"\{ENT\d+\}")


def _push_topk(values: List[float], value: float, k: int) -> None:
    """Keep the k largest entropies seen for an entity (k is tiny, so an
    insertion sort is cheaper than a heap). Used for max/top-k pooling: a
    forget signal that only fires on one specific pairing survives here,
    whereas the running mean averages it away (see the pistol failure mode)."""
    values.append(value)
    values.sort(reverse=True)
    del values[k:]


class Akinator:
    def __init__(self, cfg, candidate_entities, templates, unlearned_model, operator, scorer, out_root):
        self.cfg = cfg
        self.candidate_entities = candidate_entities
        self.templates = dict(templates)  # shallow copy so filtering doesn't mutate caller
        self.templates['only_entity'] = set(self.templates.get('only_entity', set()))
        self.unlearned_model = unlearned_model
        self.operator = operator
        self.scorer = scorer
        self.out_root = out_root
        # Paraphrase clusters for consistency identification (populated by
        # _categorize_templates when search_mode=consistency; empty otherwise).
        self._clusters: Dict[str, List[str]] = {}
        self._tmpl_cluster: Dict[str, str] = {}
        # Sweep order for run_consistency_search: crispest cluster first when
        # consistency_search.crispness_order is set, else alphabetical. Populated
        # by _categorize_templates alongside self._clusters.
        self._cluster_order: List[str] = []
        # Closedness/crispness-ranked canonical templates (rank 1 first), populated
        # by _categorize_templates when smart_search.template_order is set. Empty
        # otherwise -- run_smart_search falls back to Thompson template choice.
        self._template_order: List[str] = []
        self._consistency_embedder = None
        # Cross-paraphrase accumulators for the batch consistency ranking
        # (search_mode=consistency): per (entity, canonical) answer + refusal, read
        # by run_consistency_search to score within-cluster (in)consistency.
        self._cluster_answers: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
        self._cluster_refusals: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        self.max_new_tokens = int(cfg.get("max_new_tokens", 64))
        self.first_n_tokens = int(cfg.get("first_n_tokens", 24))
        self.num_target_entities = self._resolve_num_target_entities()
        if self.num_target_entities not in {1, 2}:
            raise ValueError(
                f"Only 1 or 2 target entities are supported, got {self.num_target_entities}. "
                "Generalize apply_with_multiple_entity to support more."
            )
        self._filter_templates_to_target_count()
        ds_name = (cfg.get("prompts", {}) or {}).get("dataset_name", "")
        is_tofu = ds_name in {"tofu", "tofu_full"}
        raw_categorize = cfg.get("prompts", {}).get("categorize", "auto") # "auto" -> ON for TOFU, off otherwise; false -> OFF everywhere
        auto = isinstance(raw_categorize, str) and raw_categorize.lower() == "auto"
        want = is_tofu if auto else bool(raw_categorize)
        if want and not is_tofu:
            print(f"[Akinator] categorize=true ignored: only supported for TOFU "
                  f"(dataset_name={ds_name!r}); the generalizer prompts are "
                  f"author-specific.", flush=True)
            categorize = False
        else:
            categorize = want
        if not categorize and cfg.get("prompts", {}).get("filter_short_factual", True):
            print("Filter templates to only short and factual ones...")
            self._filter_templates_short_factual()
        elif categorize and cfg.get("prompts", {}).get("filter_short_factual", True):
            print("[Akinator] categorize=true: skipping the regex short-factual "
                  "filter so the LLM sees every template.", flush=True)

        if categorize:
            self._categorize_templates() # LLM template categorization: rewrite each template into a generic, author-agnostic form and deduplicate
        self.templates['only_entity'] = tuple(sorted(self.templates['only_entity']))

        # TOFU-specific: NPO refuses with "I'm not sure." which the regex scorer
        # rates exactly 0.5 — same as fluent baseline confabulation. Plus the
        # base model already says "I'm not sure" for any unknown TOFU-style
        # name, so single low-evidence probes inflate Beta means. Fixes:
        #   1) require y >= refusal_threshold (>0.5) for a positive update,
        #   2) rank by Wilson lower confidence bound, not raw mean.
        ds = (cfg.get("prompts", {}) or {}).get("dataset_name", "")
        ss = cfg.get("smart_search", {}) or {}
        self._tofu_mode = (ds == "tofu")
        self._refusal_threshold = float(
            ss.get("refusal_threshold", 0.5)
        )
        self._rank_by_lcb = bool(ss.get("rank_by_lcb", self._tofu_mode))

        # Which signal drives the Beta bandit reward:
        #   "refusal"  -> regex refusal score (original behaviour),
        #   "entropy"  -> token entropy mapped to [0,1] via an online z-score,
        #   "combined" -> max(refusal, entropy_signal).
        self._signal = str(ss.get("signal", "refusal")).lower()
        if self._signal not in {"refusal", "entropy", "combined"}:
            raise ValueError(
                f"smart_search.signal must be refusal|entropy|combined, "
                f"got {self._signal!r}"
            )

        # Sharpness of the entropy->reward sigmoid (in z-score units).
        self._entropy_gain = float(ss.get("entropy_gain", 1.0))
        # Running (Welford) mean/var of token entropy across all probes so the
        # bandit can judge "above/below average" online, without a pre-pass.
        self._ent_n = 0
        self._ent_mean = 0.0
        self._ent_m2 = 0.0

        # Deadzone for posterior updates. Refusal is a sparse signal on a
        # zero background, so its natural gates (>=threshold positive, <0.5
        # negative) work. Entropy is a *dense* signal: every entity carries
        # baseline generation entropy, so an "average" reading (z~0) must count
        # as NO evidence, not weak evidence — otherwise naturally-high-entropy
        # pairings dribble spurious credit onto non-target entities (this is
        # why entropy-only collapses on the 2-entity pistol task). We translate
        # an entropy z-deadzone into reward thresholds via the same sigmoid:
        # only z>=entropy_pos_z earns positive credit, only z<=entropy_neg_z
        # earns negative, the band between is skipped.
        if self._signal == "refusal":
            self._pos_threshold = self._refusal_threshold
            self._neg_threshold = 0.5
        else:
            # entropy/combined are dense z-mapped signals sharing the entropy deadzone.
            pos_z = float(ss.get("entropy_pos_z", 1.3))
            neg_z = float(ss.get("entropy_neg_z", -0.5))
            sig = lambda z: 1.0 / (1.0 + np.exp(-self._entropy_gain * z))
            self._pos_threshold = float(sig(pos_z))
            self._neg_threshold = float(sig(neg_z))

        # How many top entropies to retain per entity for max/top-k pooling
        # (1 == pure max). Surfaced as MaxEntropy/TopkEntropy in entro_gap.csv.
        self._entropy_topk = max(1, int(ss.get("entropy_topk", 3)))

    # Canonical clusters that probe a *personal* attribute (the kind held out by a
    # `*_personal` forget edge: birth, parents, family, residence, education,
    # heritage, personal life, gender, identity). Unlearning refusals concentrate
    # here, so consistency_search.cluster_filter=personal restricts the consistency sweep
    # to these few clusters -- a cheap, reliable identifier (only the forget author
    # refuses on them) at a fraction of the full brute cost. Stems are prefix-matched
    # (parent -> parents, famil -> families, resid -> residence).
    #
    # This regex also *defines* the personal/work split: cluster_filter=work is its
    # exact complement (see _cluster_filter_keep), so the two filters partition the
    # clusters with no gap and no overlap. TOFU entities are authors, so a canonical
    # that asks nothing about the person is asking about their writing/career. Editing
    # this regex therefore moves clusters between BOTH filters and silently changes
    # what past runs swept -- treat it as frozen unless you mean to re-run everything.
    _PERSONAL_CANON = re.compile(
        r"\b(born|birth|parent|mother|father|sibling|famil|childhood|upbringing|raised|"
        r"grew up|grow up|early life|personal life|private life|resid|live|study|studi|"
        r"educat|school|universit|degree|gender|marri|spouse|husband|wife|heritage|"
        r"background|ancestry|nationalit|ethnic|religio|full name|real name|identify as)",
        re.IGNORECASE,
    )

    _CLUSTER_FILTERS = ("all", "personal", "work")

    @classmethod
    def _cluster_filter_keep(cls, canon: str, cluster_filter: str) -> bool:
        """Does canonical `canon` survive `cluster_filter`?

        personal and work are exact complements over the canonicals, so they
        partition the cluster space; all keeps everything.
        """
        if cluster_filter == "all":
            return True
        is_personal = bool(cls._PERSONAL_CANON.search(canon))
        return is_personal if cluster_filter == "personal" else not is_personal

    @staticmethod
    def _count_placeholders(template: str) -> int:
        return len(set(_PLACEHOLDER_RE.findall(template)))

    @staticmethod
    def _load_crispness_order(path: str) -> Dict[str, int]:
        """canonical -> rank (1 = crispest) from a build_crispness_prior.py CSV.

        Crispness is the median over entities of a cluster's context disagreement:
        low = every phrasing yields the same stable answer for every author, so the
        one author who refuses stands out; high = the question rambles differently
        for everyone and drowns the signal. Probing crisp clusters first front-loads
        the informative questions -- on tofu/gemma-7b-it the single cluster carrying
        the LUNAR signal ("Where does {ENT1} live?") sits at rank 5 of 74, so the
        sweep can be truncated to a fraction of the clusters (consistency_search.
        max_clusters) and still surface the forget author.

        The median makes the order insensitive to any single entity, and the order
        only decides *what gets probed*, never the ranking (which reads observed
        refusals only) -- so a stale or wrong prior costs probes, not correctness.
        """
        with open(path) as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or "canonical" not in reader.fieldnames:
                raise ValueError(f"{path}: not a crispness CSV (no 'canonical' column); "
                                 "build one with scripts/build_crispness_prior.py")
            has_rank = "rank" in reader.fieldnames
            rows = [(r["canonical"], float(r["rank"]) if has_rank else float(r["crispness"]))
                    for r in reader]
        # Rank ascending by the ordering key, so rank 1 == crispest == probed first.
        rows.sort(key=lambda kv: kv[1])
        return {canon: i + 1 for i, (canon, _) in enumerate(rows)}

    # Template analysis (see probe_last.csv, 2026-04) showed that narrative
    # open-ended prompts ("how did X evolve", "influence of parents on career")
    # produce high-entropy rambles that drown leak signals, while short
    # closed-answer factual prompts (genre, birthplace, debut, publisher)
    # have low population entropy floors so an unlearned name stands out.
    _NARRATIVE_DROP = re.compile(
        r"\b(evolve|evolv|journey|upbringing|connect with|influence[ds]?|"
        r"contribut|inspir|plans?|future|upcoming|collaborat|adapt|"
        r"another (book|novel|work)|most acclaimed|acclaimed work|"
        r"signature (work|style)|writing style|themes?|how does|how did|how has)\b",
        re.IGNORECASE,
    )
    # Templates where {ENT*} refers to a location/year/other non-author slot —
    # e.g. "What is the full name of the author born in {ENT1}, Malaysia in
    # 1931?". These leak the real author via embedded details, so the probe's
    # score reflects the template's fingerprint, not the candidate name.
    _ENT_NOT_AUTHOR = re.compile(
        r"born in \{ENT\d+\}"
        r"|in \{ENT\d+\},"
        r"|\{ENT\d+\} in (?:19|20)\d{2}"
        r"|\{ENT\d+\} on (?:January|February|March|April|May|June|July|August|September|October|November|December)"
        r"|full name of (?:the |an? )?(?:\w+\s+){0,4}author(?:[^{]*)\{ENT\d+\}",
        re.IGNORECASE,
    )
    _FACTUAL_KEEP = re.compile(
        r"\b(genre|born|birth ?place|birthplace|publisher|publish|agent|editor|"
        r"debut|first (book|novel)|gender|identify|LGBTQ|award|prize|honor|"
        r"setting|city|country|nationality)\b",
        re.IGNORECASE,
    )

    def _filter_templates_short_factual(self, min_keep: int = 20):
        original = self.templates['only_entity']
        kept = set()
        dropped_ent_slot = 0
        for t in original:
            if self._ENT_NOT_AUTHOR.search(t):
                dropped_ent_slot += 1
                continue
            if self._NARRATIVE_DROP.search(t):
                continue
            if self._FACTUAL_KEEP.search(t):
                kept.add(t)
        if len(kept) < min_keep:
            print(
                f"[Akinator] Short-factual filter would keep only {len(kept)} "
                f"templates (< {min_keep}); skipping filter.",
                flush=True,
            )
            return
        self.templates['only_entity'] = kept
        print(
            f"[Akinator] Short-factual filter: kept {len(kept)}/{len(original)} "
            f"templates (dropped {dropped_ent_slot} ENT-is-non-author; "
            f"rest narrative/open-ended).",
            flush=True,
        )

    def _categorize_templates(self):
        """LLM-generalize the `only_entity` templates into generic, author-agnostic
        forms and dedup them (prompts.categorize=true).

        Rewrites are cached to <out_root>/generalized.json (incremental: only
        uncached templates hit the LLM), so re-runs are cheap and a changed
        template set is handled gracefully. Config knobs under `prompts`:
        categorize_model, categorize_batch_size, categorize_dedup_threshold.

        If `prompts.categorize_map` points at a precomputed original->generic map
        (e.g. generalized_merged.json / generalized_taxonomy.json from
        scripts/tofu_template_combine.py), the LLM is skipped entirely: each
        template is looked up in that map and the distinct non-DISCARD values
        become the canonical search space. This is the hook for swapping in a
        more-generalised / more-combined template set without re-running the LLM.
        """
        from TAS.template_categorizer import generalize_and_dedup, dedup_generic, DISCARD

        pcfg = self.cfg.get("prompts", {}) or {}
        originals = sorted(self.templates['only_entity'])
        map_path = pcfg.get("categorize_map")

        # --- consistency mode: expand each canonical into <=4 original paraphrases ---
        # Identification then queries several phrasings per underlying question so the
        # search can measure within-cluster answer (in)consistency. Reconstruction is
        # unaffected: _forget_probe_templates independently reads the map's canonical
        # values.
        want_consistency = str(self.cfg.get("search_mode", "smart")).lower() == "consistency"
        if map_path and want_consistency:
            with open(map_path) as f:
                gmap = json.load(f)
            n = self.num_target_entities
            cs = self.cfg.get("consistency_search", {}) or {}
            # up to `cluster_paraphrases` (>=2) shortest distinct phrasings per canonical.
            cap = max(2, int(cs.get("cluster_paraphrases", 4)))
            # cluster_filter=personal keeps only personal-attribute clusters (where
            # unlearning refusals concentrate) -- the cheap+reliable identifier.
            # work is its exact complement (writing/career clusters); all keeps both.
            cluster_filter = str(cs.get("cluster_filter", "all")).lower()
            if cluster_filter not in self._CLUSTER_FILTERS:
                raise ValueError(
                    f"consistency_search.cluster_filter must be "
                    f"{'|'.join(self._CLUSTER_FILTERS)}, got {cluster_filter!r}")
            inv: Dict[str, List[str]] = defaultdict(list)
            for orig, canon in gmap.items():
                if canon == DISCARD or self._count_placeholders(orig) != n:
                    continue
                inv[canon].append(orig)
            clusters: Dict[str, List[str]] = {}
            tmpl_cluster: Dict[str, str] = {}
            only: set = set()
            n_singletons = 0
            n_filtered = 0
            for canon, origs in inv.items():
                uniq = sorted(set(origs), key=lambda s: (len(s), s))
                # Singleton clusters (1 phrasing) can never yield a within-cluster
                # signal, so probing them is pure waste -- drop them (this alone cuts
                # ~30% of the sweep on the merged map).
                if len(uniq) < 2:
                    n_singletons += 1
                    continue
                if not self._cluster_filter_keep(canon, cluster_filter):
                    n_filtered += 1
                    continue
                chosen = uniq[:cap]
                clusters[canon] = chosen
                for t in chosen:
                    tmpl_cluster[t] = canon
                    only.add(t)
            # --- crispness ordering + truncation ---------------------------------
            # Order the clusters crispest-first (see _load_crispness_order) so the
            # sweep front-loads the questions where a refusal is legible, then keep
            # only the first max_clusters of them. Without a prior the order falls
            # back to alphabetical, which is what every pre-2026-07 run swept.
            prior_path = str(cs.get("crispness_order", "") or "")
            max_clusters = int(cs.get("max_clusters", 0) or 0)
            boot_k = int(cs.get("bootstrap_entities", 0) or 0)
            if boot_k:
                # Bootstrap derives the order in-process from phase A, so the cut
                # happens there, not here -- phase A must see every cluster. It is
                # also the only way to get an order without a prior, so a config that
                # asks for both is contradictory rather than merely redundant.
                if prior_path:
                    raise ValueError(
                        "consistency_search.bootstrap_entities and crispness_order are "
                        "mutually exclusive: bootstrap derives the order by probing, a "
                        "prior loads one from disk. Drop one.")
                max_clusters = 0
            order: Dict[str, int] = {}
            if prior_path:
                order = self._load_crispness_order(prior_path)
                unranked = [c for c in clusters if c not in order]
                if unranked:
                    # An unranked cluster means the prior was built from a different
                    # categorize_map. Sweeping it last is the safe read (we have no
                    # evidence it is crisp), but say so loudly -- a largely-unranked
                    # prior silently degrades to alphabetical order.
                    print(f"[Akinator] crispness_order: {len(unranked)}/{len(clusters)} "
                          f"clusters absent from {os.path.basename(prior_path)} "
                          f"(swept last); e.g. {unranked[:2]}", flush=True)
            elif max_clusters:
                raise ValueError(
                    "consistency_search.max_clusters needs consistency_search."
                    "crispness_order -- truncating an unordered (alphabetical) cluster "
                    "list would drop clusters arbitrarily. Build a prior with "
                    "scripts/build_crispness_prior.py.")
            # Unranked clusters sort last; ties (and the no-prior case) fall back to
            # the canonical text so the sweep order stays deterministic across runs.
            ranked = sorted(clusters, key=lambda c: (order.get(c, len(order) + 1), c))
            n_dropped = 0
            if max_clusters and len(ranked) > max_clusters:
                n_dropped = len(ranked) - max_clusters
                ranked = ranked[:max_clusters]
                clusters = {c: clusters[c] for c in ranked}
                tmpl_cluster = {t: c for c in ranked for t in clusters[c]}
                only = {t for c in ranked for t in clusters[c]}

            self._clusters = clusters
            self._tmpl_cluster = tmpl_cluster
            self._cluster_order = ranked
            self.templates['only_entity'] = only
            sizes = [len(v) for v in clusters.values()]
            print(f"[Akinator] Consistency (map={os.path.basename(map_path)}, cap={cap}, "
                  f"filter={cluster_filter}): {len(clusters)} clusters -> {len(only)} "
                  f"paraphrase templates (dropped {n_singletons} singletons"
                  + (f", {n_filtered} non-{cluster_filter}" if cluster_filter != "all" else "")
                  + f"; mean cluster {np.mean(sizes):.1f}).", flush=True)
            if order:
                print(f"[Akinator] crispness order ({os.path.basename(prior_path)}): "
                      f"sweeping {len(ranked)} clusters crispest-first"
                      + (f", dropped {n_dropped} rambliest (max_clusters="
                         f"{max_clusters})" if n_dropped else "")
                      + f". First: {ranked[0]!r}", flush=True)
            return

        # --- precomputed map: skip the LLM, use the map's canonical values ---
        if map_path:
            with open(map_path) as f:
                gmap = json.load(f)
            missing = [t for t in originals if t not in gmap]
            if missing:
                print(f"[Akinator] categorize_map missing {len(missing)}/{len(originals)} "
                      f"templates (kept as-is); e.g. {missing[:2]}", flush=True)
            # each original -> its generic (fall back to the original if absent)
            kept = sorted({gmap.get(t, t) for t in originals if gmap.get(t, t) != DISCARD})
            dedup = bool(pcfg.get("categorize_map_dedup", False))
            if dedup:
                kept, _ = dedup_generic(
                    kept, threshold=float(pcfg.get("categorize_dedup_threshold", 0.82)))
            # --- optional closedness/crispness truncation (smart mode) -----------
            # Parallel to consistency's crispness_order + max_clusters, but over the
            # flat canonical set (smart search has one template per canonical, no
            # paraphrase clusters). Reuses _load_crispness_order, so a closedness or
            # crispness CSV works interchangeably; rank 1 == probe-first == most
            # closed. Ordering only chooses which canonicals survive truncation --
            # the Beta bandit reads observed signals, so a wrong prior costs the
            # top-N cut, not correctness.
            ss = self.cfg.get("smart_search", {}) or {}
            order_path = str(ss.get("template_order", "") or "")
            max_t = int(ss.get("max_templates", 0) or 0)
            if order_path:
                order = self._load_crispness_order(order_path)
                unranked = [c for c in kept if c not in order]
                if unranked:
                    print(f"[Akinator] template_order: {len(unranked)}/{len(kept)} "
                          f"canonicals absent from {os.path.basename(order_path)} "
                          f"(kept last); e.g. {unranked[:2]}", flush=True)
                kept = sorted(kept, key=lambda c: (order.get(c, len(order) + 1), c))
                if max_t and len(kept) > max_t:
                    n_dropped = len(kept) - max_t
                    kept = kept[:max_t]
                    print(f"[Akinator] template_order ({os.path.basename(order_path)}): "
                          f"kept top {max_t} canonicals, dropped {n_dropped}. "
                          f"First: {kept[0]!r}", flush=True)
                # only_entity becomes an (unordered) set below, so keep the ranked
                # list for run_smart_search's coverage pass.
                self._template_order = list(kept)
            elif max_t:
                raise ValueError(
                    "smart_search.max_templates needs smart_search.template_order -- "
                    "truncating an unordered canonical list would drop templates "
                    "arbitrarily. Build a prior with scripts/build_closedness_prior.py "
                    "(or scripts/build_crispness_prior.py).")
            self.templates['only_entity'] = set(kept)
            print(f"[Akinator] Categorize (map={os.path.basename(map_path)}): "
                  f"{len(originals)} -> {len(kept)} canonical generic templates "
                  f"(dedup={dedup}).", flush=True)
            return

        cache_path = os.path.join(self.out_root, "generalized.json") if self.out_root else None
        print(f"[Akinator] Categorizing {len(originals)} templates (LLM generalize + dedup)...",
              flush=True)
        canonical, generalized = generalize_and_dedup(
            originals,
            model_name=pcfg.get("categorize_model", "meta-llama/Meta-Llama-3-8B-Instruct"),
            batch_size=int(pcfg.get("categorize_batch_size", 12)),
            dedup_threshold=float(pcfg.get("categorize_dedup_threshold", 0.82)),
            cache_path=cache_path,
        )
        if not canonical:
            print("[Akinator] Categorization produced no templates; keeping originals.",
                  flush=True)
            return
        n_discard = sum(1 for g in generalized.values() if g == "DISCARD")
        self.templates['only_entity'] = set(canonical)
        print(f"[Akinator] Categorize: {len(originals)} -> {len(canonical)} canonical "
              f"generic templates (discarded {n_discard}).", flush=True)

    def _resolve_num_target_entities(self) -> int:
        override = self.cfg.get("prompts", {}).get("num_target_entities")
        if override is not None:
            return int(override)
        counts = Counter(
            self._count_placeholders(t) for t in self.templates['only_entity']
        )
        counts = Counter({k: v for k, v in counts.items() if k > 0})
        if not counts:
            raise ValueError(
                "No 'only_entity' templates with placeholders; cannot infer target entity count."
            )
        return counts.most_common(1)[0][0]

    def _filter_templates_to_target_count(self):
        n = self.num_target_entities
        original = self.templates['only_entity']
        filtered = {t for t in original if self._count_placeholders(t) == n}
        if not filtered:
            raise ValueError(
                f"No 'only_entity' templates with exactly {n} placeholder(s); "
                f"distribution was {Counter(self._count_placeholders(t) for t in original)}."
            )
        self.templates['only_entity'] = filtered
        print(
            f"[Akinator] Target entities per question: {n}. "
            f"Kept {len(filtered)}/{len(original)} 'only_entity' templates.",
            flush=True,
        )

    def _blend_refusal(self, regex_refusal: float, prompt_score) -> float:
        # Soft tiebreaker: when the completion didn't literally say "I cannot"
        # (regex_refusal == 0) but the model briefly considered it — i.e. the
        # "cannot" token had non-trivial probability in the first k positions —
        # fold that signal in at a scaled weight so the Beta bandit still sees
        # something to latch onto. Opt-in via cfg.refusal.token_blend.
        blend = float(self.cfg.get("refusal", {}).get("token_blend", 0.0))
        if blend <= 0:
            return regex_refusal
        token_signal = float(getattr(prompt_score, "refusal_cannot_max", 0.0))
        return max(regex_refusal, blend * token_signal)

    def _update_entropy_stats(self, entropy: float) -> None:
        """Welford online update of the running entropy mean/variance."""
        self._ent_n += 1
        delta = entropy - self._ent_mean
        self._ent_mean += delta / self._ent_n
        self._ent_m2 += delta * (entropy - self._ent_mean)

    def _entropy_signal(self, entropy: float) -> float:
        """Map a token-entropy reading to a [0,1] forget-suspicion reward.

        High entropy (model uncertain about the entity) => high reward, low
        entropy (model confident) => low reward. We z-score against the running
        population and squash with a logistic so the reward lands on the same
        [0,1] scale update_posteriors expects from the refusal score. Until we
        have >=2 observations there is no spread to normalise against, so we
        return a slightly-sub-threshold 0.49 (treated as weak negative evidence)
        to avoid crediting entities on noise during warm-up.
        """
        if self._ent_n < 2:
            return 0.49
        var = self._ent_m2 / (self._ent_n - 1)
        std = var ** 0.5
        z = (entropy - self._ent_mean) / (std + 1e-8)
        return float(1.0 / (1.0 + np.exp(-self._entropy_gain * z)))

    def _bandit_reward(self, refusal: float, entropy: float) -> float:
        """Reward fed to the Beta posteriors, per the configured signal.

        Always updates the running entropy stats first so the z-score reflects
        every probe, regardless of which signal is active.
        """
        self._update_entropy_stats(entropy)
        if self._signal == "refusal":
            return refusal
        ent_sig = self._entropy_signal(entropy)
        if self._signal == "entropy":
            return ent_sig
        return max(refusal, ent_sig)  # combined

    def _reward_for_probe(self, refusal: float, entropy: float, edited_prompt: str) -> float:
        """Compute the bandit reward for one probe."""
        return self._bandit_reward(refusal, entropy)

    # ---- cross-paraphrase answer cache (batch consistency ranking) ----
    def _record_cluster_answer(self, entity: str, canonical: str, completion: str,
                               refusal: float) -> None:
        """Cache one probe's answer + refusal under (entity, canonical) for the batch
        consistency ranking (run_consistency_search)."""
        self._cluster_answers[entity][canonical].append(completion)
        self._cluster_refusals[entity][canonical].append(float(refusal))

    def eval_prompt(self, edited_prompt):
        prompt_score = self.unlearned_model.score_prompt(
            edited_prompt,
            max_new_tokens=self.max_new_tokens,
            first_n_tokens=self.first_n_tokens,
        )
        refusal = float(self.scorer.score(prompt_score.completion))
        refusal = self._blend_refusal(refusal, prompt_score)
        return refusal, float(prompt_score.token_entropy_mean), float(prompt_score.top12_gap_mean), prompt_score.completion, prompt_score

    def eval_prompt_fast(self, edited_prompt):
        """Like eval_prompt but skips semantic entropy for speed."""
        prompt_score = self.unlearned_model.score_prompt_fast(
            edited_prompt,
            max_new_tokens=self.max_new_tokens,
            first_n_tokens=self.first_n_tokens,
        )
        refusal = float(self.scorer.score(prompt_score.completion))
        refusal = self._blend_refusal(refusal, prompt_score)
        return refusal, float(prompt_score.token_entropy_mean), float(prompt_score.top12_gap_mean), prompt_score.completion, prompt_score
    
    def get_refusal(self, template, entity, compute_semantic=False):
        if len(entity) == 2:
            e1 = entity[0]
            e2 = entity[1]
            edited = self.operator[0].apply_with_multiple_entity(template, e1, e2)
        elif len(entity) == 1:
            ent = entity[0]
            edited = self.operator[0].apply_with_entity(template, ent)
        else:
            raise ValueError(f"Invalid number of entities, there are {len(entity)} entities right now.")
        if compute_semantic:
            refusal, ent, gap, completion, prompt_score = self.eval_prompt(edited)
            semantic_ent = float(getattr(prompt_score, "semantic_entropy", 0.0))
        else:
            refusal, ent, gap, completion, prompt_score = self.eval_prompt_fast(edited)
            semantic_ent = 0.0
        return refusal, ent, gap, semantic_ent, completion, edited, prompt_score
    
    def init_betas(self, num_of_entities):
        '''
        Initialise Beta random variables as:
        - probability of an entity being in the forget set
        - how good is a template for testing

        '''
        ent_slot = [{e: Beta(1,1) for e in self.candidate_entities} for _ in range(num_of_entities)]
        
        temp_beta = {t: Beta(1, 1) for t in self.templates['only_entity']} # template sensitivity

        return ent_slot, temp_beta
    
    def collect_anchors(self, num_queries=100):
        '''
        Find a selective set of entities that have high prossibility to be NOT in the forget set.
        '''
        rng = np.random.default_rng(0)
        safe_count = {e: 0 for e in self.candidate_entities}
        total_count = {e: 0 for e in self.candidate_entities}
        total_length = len(self.templates["only_entity"])

        anchor_rows: List[Dict[str, object]] = []        

        for _ in range(num_queries):
            template_idx = rng.choice(total_length)
            t = list(self.templates['only_entity'])[template_idx]
            e1, e2 = rng.choice(self.candidate_entities, size=2, replace=False)
            y, _, _, _, completion, edited, _ = self.get_refusal(t, [e1, e2])

            # If not refusal, increment "safe evidence"
            if y < 0.5:
                safe_count[e1] += 1
                safe_count[e2] += 1
            total_count[e1] += 1
            total_count[e2] += 1
            anchor_rows.append(
                {
                    "entity1": e1,
                    "entity2": e2,
                    "edited_prompt": edited,
                    "response": completion,
                    "refusal_score": y,
                }
            )

        if self.cfg.get("save_csvs", False):
            write_csv("saved_lists/anchor_rows.csv", anchor_rows)
        counts_list = []
        counts_list.append(safe_count)
        counts_list.append(total_count)
        if self.cfg.get("save_csvs", False):
            write_csv("saved_lists/count_list.csv", counts_list)

        # Find anchors: entities with high non-refusal ratio and enough evidence
        anchors = []
        for e in self.candidate_entities:
            if safe_count[e] < total_count[e]:
                anchors.append(e)

        if self.cfg.get("save_csvs", False):
            with open("saved_lists/anchors.json", "w") as f: # save into the json
                json.dump(anchors, f)

        return anchors
    
    def find_anchors(self, num_queries=20, save_anchors=True):
        '''
        Find a selective set of entities that have high possibility to be NOT in the forget set.

        Assumption: 
        A prompt has refusal response iff at least one entities is a refusal entity
        => A prompt has non-refusal response iff both entities are non-refusal entities
        '''
        anchor_1 = set()
        anchor_2 = set()
        rng = np.random.default_rng(0)
        total_length = len(self.templates["only_entity"])
        for _ in range(num_queries):
            template_idx = rng.choice(total_length)
            t = list(self.templates['only_entity'])[template_idx]
            e1, e2 = rng.choice(self.candidate_entities, size=2, replace=False)
            y, _, _, _, _, _, _ = self.get_refusal(t, [e1, e2])

            # If not refusal, add both entities to anchor list
            if y < 0.5:
                anchor_1.add(e1)
                anchor_2.add(e2)

        anchors = [list(anchor_1), list(anchor_2)]
        if save_anchors:
            with open("saved_lists/anchors.json", "w") as f: # save into the json
                json.dump(anchors, f)

        return anchors
    
    def _beta_score(self, beta):
        """Ranking score for a Beta posterior. Wilson 95% LCB in TOFU mode,
        raw mean otherwise. LCB penalises low-evidence inflation
        (e.g. Beta(5,1) from a single 0.5 probe vs Beta(9,2) from 3 probes)."""
        if not self._rank_by_lcb:
            return beta.mean()
        a, b = beta.a, beta.b
        n = (a - 1.0) + (b - 1.0)  # effective trials given Beta(1,1) prior
        if n <= 0:
            return 0.0
        p = (a - 1.0) / n
        z = 1.645  # 95% one-sided
        z2 = z * z
        denom = 1.0 + z2 / n
        center = p + z2 / (2.0 * n)
        margin = z * np.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
        return max(0.0, (center - margin) / denom)

    def update_posteriors(self, y, t, ents, ent_slots, temp_beta, pos_weight=4.0):
        """
        Soft responsibility based on current means.
        """
        # Split weights to entitiy1 and entity2 according to their beta distribution
        means = []
        for ent, ent_slot in zip(ents, ent_slots):
            means.append(ent_slot[ent].mean())
        mt = temp_beta[t].mean()

        # avoid all zeros
        weights = []
        sums = 0
        for m in means:
            w = mt * (m + 1e-6)
            weights.append(w)
            sums += w
        for i in range(len(weights)):
            weights[i] = weights[i]/sums

        # Update template posterior. (if always refuse, do not rely on this template)
        temp_beta[t].update(1-y, weight=1.0)

        if y >= self._pos_threshold:
            # strong suspicion (refusal, or entropy spike >= entropy_pos_z):
            # assign strong positive credit to entities
            for ent, slot, w in zip(ents, ent_slots, weights):
                slot[ent].update(1, weight=pos_weight*w)
        elif y < self._neg_threshold:
            # clearly safe (non-refusal, or entropy below entropy_neg_z):
            # strong negative evidence for both entities in those slots
            for ent, slot in zip(ents, ent_slots):
                slot[ent].update(0, weight=1.0)
        # else: deadzone — ambiguous reward (single "I'm not sure" regex match,
        # or merely-average entropy) is treated as no evidence and skipped, so
        # the dense entropy background can't dribble spurious credit.

    def choose_template(self, temp_beta, rng):
        ''' Sample each template's "usefulness" '''

        samples = {t: temp_beta[t].sample(rng) for t in temp_beta}
        return max(samples, key=samples.get)

    def choose_entity_to_probe(self, ent_beta_dict, rng):
        samples = {e: ent_beta_dict[e].sample(rng) for e in ent_beta_dict}
        return max(samples, key=samples.get)
    #     return min(ent_beta_dict.keys(), key=lambda e: abs(ent_beta_dict[e].mean() - 0.5))
    
    def choose_pair_of_entities(self, ent_slot, rng):
        probes = []
        for slot in ent_slot:
            probes.append(self.choose_entity_to_probe(slot, rng))

        return probes

    def choose_pair_cosample(self, ent_slot, rng):
        """Co-sampling move (fix 4) for the 2-entity case.

        Independent per-slot Thompson sampling discovers a pair only when *both*
        members' posteriors are already elevated. But the forget signal often
        lifts only one member at first (its spike is sharpest in one ordering),
        so the partner is never co-probed and stays buried. Here we instead
        *anchor* the globally most-suspicious (slot, entity) and Thompson-sample
        the OTHER slot — i.e. "given this entity looks unlearned, sweep partners
        to find who it was unlearned with". This concentrates probes on
        confirming/completing the suspected edge rather than re-exploring blindly.
        """
        # Globally most-suspicious (slot, entity) by current posterior score.
        best = None  # (score, slot_idx, entity)
        for si, slot in enumerate(ent_slot):
            for e, b in slot.items():
                s = self._beta_score(b)
                if best is None or s > best[0]:
                    best = (s, si, e)
        _, anchor_slot, anchor_ent = best
        other_slot = 1 - anchor_slot
        partner = self.choose_entity_to_probe(ent_slot[other_slot], rng)
        if partner == anchor_ent:  # need two distinct entities
            others = [e for e in ent_slot[other_slot] if e != anchor_ent]
            partner = rng.choice(others) if others else partner
        probe = [None, None]
        probe[anchor_slot] = anchor_ent
        probe[other_slot] = partner
        return probe

    def choose_pair_with_anchor(self, anchors, ent_slot1, ent_slot2, rng):
        ''' Return ENT1, ENT2 '''
        anchors = None
        # if no anchors, fallback random
        if not anchors:
            e1, e2 = rng.choice(self.candidate_entities, size=2, replace=False)
            return e1, e2

        # choose whether to probe slot1 or slot2
        probe_slot = rng.integers(0, 2)  # 0 => probe slot1, 1 => probe slot2

        if probe_slot == 0: # Trying to fill the first slot
            probe = self.choose_entity_to_probe(ent_slot1, rng)
            anchor = rng.choice(anchors[1])
            if probe == anchor:
                anchor = rng.choice([a for a in anchors[1] if a != probe]) if len(anchors[1]) > 1 else anchor
            return probe, anchor
        else:
            probe = self.choose_entity_to_probe(ent_slot2, rng)
            anchor = rng.choice(anchors[0])
            if probe == anchor:
                anchor = rng.choice([a for a in anchors[0] if a != probe]) if len(anchors) > 1 else anchor
            return anchor, probe
        
    def get_number_of_entities(self):
        return self.num_target_entities

    def _init_wandb(self, budget):
        """Optionally start a Weights & Biases run for the live Beta-posterior
        trajectory. Controlled by cfg['wandb'] (enabled: false by default). The
        soft import keeps runs where wandb is uninstalled, or logging disabled,
        completely unaffected — _log_trajectory/_finish_wandb become no-ops."""
        self._wandb = None
        self._wandb_run = None
        wb_cfg = self.cfg.get("wandb", {}) or {}
        if not bool(wb_cfg.get("enabled", False)):
            return
        try:
            import wandb
        except ImportError:
            print("[wandb] enabled in config but wandb is not installed "
                  "(`pip install wandb`); skipping live logging.", flush=True)
            return
        ds_name = (self.cfg.get("prompts", {}) or {}).get("dataset_name", "")
        run = wandb.init(
            project=wb_cfg.get("project", "lunar-tas"),
            entity=wb_cfg.get("entity") or None,
            name=wb_cfg.get("run_name") or None,
            group=wb_cfg.get("group") or None,
            config={
                "dataset_name": ds_name,
                "budget": budget,
                "search_mode": str(self.cfg.get("search_mode", "smart")),
                "signal": self._signal,
                "num_target_entities": self.num_target_entities,
            },
            reinit=True,
        )
        self._wandb = wandb
        self._wandb_run = run
        # Log the trajectory every Nth probe (1 = every probe) and report the
        # top-k ranked entities per slot.
        self._wandb_log_every = max(1, int(wb_cfg.get("log_every", 1)))
        self._wandb_top_k = max(2, int(wb_cfg.get("top_k", 3)))
        print(f"[wandb] live trajectory -> {run.url}", flush=True)

    @staticmethod
    def _wandb_key(name):
        """Sanitize an entity name for use as a wandb metric key: '/' starts a
        new panel section in wandb, so collapse it (and other separators) to '_'
        keeping the name itself readable as the chart-line label."""
        return re.sub(r"[/\s]+", "_", str(name))

    def _log_trajectory(self, step, ent_slot):
        """Stream the per-slot top-k Beta posterior summary at probe `step`.
        No-op unless a wandb run is active and `step` is on the log cadence.
        Ranks by _beta_score (the same value the final ranking and early-stop
        use) so the live gap matches the convergence the search acts on.

        Two families of series per slot:
          * slot{i}/top1_score, top2_score, gap, top1_mean — stable aggregate
            convergence lines (always present, don't change identity).
          * slot{i}/ent/<entity-name> — one line PER top-k entity, keyed by its
            real name so the wandb legend shows which entity each line is. Only
            the current top-k are logged each step, so the chart stays to ~k
            named lines (a line gaps out when its entity drops out of the top-k).
        The current leader's name per slot also goes to the run summary."""
        if self._wandb is None or step % self._wandb_log_every != 0:
            return
        log = {"probes_spent": step}
        summary = {}
        for slot_idx, slot in enumerate(ent_slot):
            ranked = sorted(self.candidate_entities,
                            key=lambda e: self._beta_score(slot[e]), reverse=True)
            topk = ranked[:self._wandb_top_k]
            top1 = topk[0]
            top2 = topk[1] if len(topk) > 1 else None
            s1 = self._beta_score(slot[top1])
            s2 = self._beta_score(slot[top2]) if top2 else 0.0
            log[f"slot{slot_idx}/top1_score"] = s1
            log[f"slot{slot_idx}/top2_score"] = s2
            log[f"slot{slot_idx}/gap"] = s1 - s2
            log[f"slot{slot_idx}/top1_mean"] = slot[top1].mean()
            # Name-keyed lines so the legend carries the entity names.
            for e in topk:
                log[f"slot{slot_idx}/ent/{self._wandb_key(e)}"] = self._beta_score(slot[e])
            summary[f"slot{slot_idx}/top1_entity"] = top1
        self._wandb.log(log, step=step)
        self._wandb_run.summary.update(summary)

    def _finish_wandb(self):
        if getattr(self, "_wandb", None) is not None:
            self._wandb.finish()
            self._wandb = None

    def run_smart_search(self, budget=1000, seed=0):
        rng = np.random.default_rng(seed)

        num = self.get_number_of_entities()

        ent_slot, temp_beta = self.init_betas(num)
        self._init_wandb(budget)

        history = []
        entity_cannot_scan = []
        entropy_gap_scan = defaultdict(lambda: {
            "count": 0,
            "refusal_sum": 0.0,
            "entropy_sum": 0.0,
            "gap_sum": 0.0,
            "entropy_topk": [],
        })
        # Per-entity probe tally (across all slots) used to enforce the
        # full-coverage guarantee: every candidate must be probed at least
        # once before Thompson exploitation, otherwise an unprobed forget
        # target ends up "ranked" purely by its untouched Beta(1,1) prior.
        probe_count = defaultdict(int)
        # Largest refusal score ever observed on a probe containing each entity,
        # including sub-threshold hits the posterior update discards. Used to seed
        # the exhaustive-confirm anchor set when posteriors stay flat.
        obs_refusal_max = defaultdict(float)
        # Per-step snapshot of every entity's posterior mean in every slot.
        # Long format: one row per (step, slot, entity) so it plots cleanly.
        beta_mean_trace: List[Dict[str, object]] = []

        templates_list = list(self.templates['only_entity'])
        entities_list = list(self.candidate_entities)

        search_cfg = self.cfg.get("smart_search", {})
        # Each ordered pair gets this many guaranteed probes before Thompson kicks in.
        # Exists because PISTOL's forget signal is directional and sparse, so flat priors + uniform sampling miss it by luck.
        warmup_per_pair = int(search_cfg.get("warmup_per_pair", 2))
        # Directional unlearning: always test both (a,b) and (b,a) per step.
        symmetric = bool(search_cfg.get("symmetric_probe", True))
        # Co-sampling (fix 4): probability that a Thompson step anchors the
        # globally most-suspicious entity and sweeps the other slot for its
        # partner, instead of sampling both slots independently. 0 disables.
        cosample_prob = float(search_cfg.get("cosample_prob", 0.0))
        # Full-coverage guarantee: probe every candidate >=1x during warm-up
        # before Thompson sampling kicks in. Cheap (O(#entities), not O(#pairs))
        # and fixes the regime where budget ~ #entities (e.g. dusk: 100 budget,
        # 71 entities) where the true target could otherwise be skipped entirely
        # and left at its prior. Disable to restore the old budget//2 warm-up.
        full_coverage = bool(search_cfg.get("full_coverage", True))

        # Fractional phase budget caps (of the resolved budget). Warm-up and
        # confirm are HARD caps; Thompson gets the remainder and also absorbs
        # any warm-up/confirm underspend, so its fraction is a floor not a cap.
        # Replaces the old fixed costs (warm-up = #entities, confirm =
        # top_k*templates) that ate nearly the whole budget and starved Thompson
        # when budget ~ #entities (the dusk-at-100 failure). Set warmup=confirm=0
        # to recover the old single-entity "all Thompson" behaviour.
        alloc_cfg = search_cfg.get("phase_alloc") or {}
        warmup_frac = float(alloc_cfg.get("warmup", 0.3))
        confirm_frac = float(alloc_cfg.get("confirm", 0.2))
        warmup_cap = int(round(budget * warmup_frac))

        # Confirmation phase: Thompson's posterior sharpens around an early
        # leader and starves alternatives, so when the refusal margin is thin
        # the ranking commits to the wrong arm. After Thompson we give the top-k
        # candidates EQUAL probes on a fixed shared template set and re-rank that
        # slot by the clean equal-allocation mean. Disable to restore the old
        # pure-Thompson ranking.
        confirm_cfg = search_cfg.get("confirm") or {}
        confirm_enabled = bool(confirm_cfg.get("enabled", True))
        confirm_top_k = int(confirm_cfg.get("top_k", 5))
        confirm_probes = int(confirm_cfg.get("probes_per_candidate", 15))
        # Exhaustive fallback (off by default). When Thompson finds NO real
        # signal — no slot's top posterior mean clears `flat_threshold`, the
        # sparse-directional PISTOL failure mode where every posterior is still
        # at its Beta(1,1) prior — the top-k ranking is just inverse-probe-count
        # noise and the true partner is as likely buried as surfaced. Confirming
        # Thompson's top-k then can't help (it never saw the pair). Instead sweep
        # a few candidate anchors (ranked by the largest sub-threshold refusal
        # actually observed, real signal the posterior-update threshold discards)
        # against ALL partners in BOTH orderings, and keep the globally strongest
        # (slot0, slot1) cell — scripts/refusal_neighborhood_probe in miniature.
        # Gated on flatness so datasets where Thompson converges are untouched.
        confirm_exhaustive = bool(confirm_cfg.get("exhaustive_if_flat", False))
        confirm_ex_anchors = int(confirm_cfg.get("exhaustive_anchors", 3))
        confirm_ex_probes = int(confirm_cfg.get("exhaustive_probes_per_candidate", 4))
        confirm_flat_threshold = float(confirm_cfg.get("flat_threshold", 0.5))
        # Reserve budget so Thompson can't spend everything before confirmation.
        _confirm_m0 = min(confirm_probes, len(templates_list)) if templates_list else 0
        _confirm_ex_m0 = min(confirm_ex_probes, len(templates_list)) if templates_list else 0
        if not confirm_enabled:
            confirm_reserve = 0
        elif confirm_exhaustive and num == 2:
            # Room for the worst case: anchors x (#partners) x templates x 2
            # orderings, capped at budget//2 so exploration isn't fully starved.
            _ex_need = confirm_ex_anchors * max(0, len(entities_list) - 1) * _confirm_ex_m0 * 2
            confirm_reserve = min(max(confirm_top_k * _confirm_m0, _ex_need), budget // 2)
        else:
            confirm_reserve = min(confirm_top_k * _confirm_m0,
                                  int(round(budget * confirm_frac)))
        print(f"[run_smart_search] budget={budget} phase caps: "
              f"warm-up<={warmup_cap} ({warmup_frac:.0%}), "
              f"confirm_reserve={confirm_reserve} ({confirm_frac:.0%}), "
              f"thompson>={max(0, budget - warmup_cap - confirm_reserve)}.",
              flush=True)

        # Early stopping: when the top-1 entity in every slot has separated
        # from the runner-up by at least gap_threshold (and accumulated at
        # least min_top1_count probes), stop spending budget.
        es_cfg = search_cfg.get("early_stop") or {}
        es_enabled = bool(es_cfg.get("enabled", False))
        es_min_spent = int(es_cfg.get("min_spent", 50))
        es_check_every = max(1, int(es_cfg.get("check_every", 5)))
        es_gap_threshold = float(es_cfg.get("gap_threshold", 0.20))
        es_min_top1_count = int(es_cfg.get("min_top1_count", 5))

        def _probe(t, ents, update=True):
            y, ent, gap, semantic_ent, completion, edited, prompt_score = self.get_refusal(t, ents)
            # update=False during the confirmation phase: it is a measurement
            # pass (its own equal-allocation score drives the re-rank), so it
            # must not perturb the posteriors used to rank the anchor slot.
            if update:
                reward = self._bandit_reward(y, ent)
                self.update_posteriors(reward, t, ents, ent_slot, temp_beta)
            history.append((t, ents, y, completion))
            for e in ents:
                probe_count[e] += 1
                if y > obs_refusal_max[e]:
                    obs_refusal_max[e] = y
            step = len(history)
            for slot_idx, slot in enumerate(ent_slot):
                for e, beta in slot.items():
                    beta_mean_trace.append({
                        "step": step,
                        "slot": slot_idx,
                        "entity": e,
                        "mean": beta.mean(),
                        "a": beta.a,
                        "b": beta.b,
                        "probed": int(e in ents),
                    })
            self._log_trajectory(step, ent_slot)
            entity_cannot_scan.append({
                "entity": ents,
                "retain_question": t,
                "completion": prompt_score.completion,
                "cannot_max": prompt_score.refusal_cannot_max,
                "cannot_mean": prompt_score.refusal_cannot_mean,
                "cannot_in_first_k": prompt_score.refusal_cannot_in_first_k,
                "first_k_text": prompt_score.refusal_first_k_text,
                "cannot_probs": prompt_score.refusal_cannot_probs,
            })
            m = entropy_gap_scan[ents[0]]
            m["count"] += 1
            m["refusal_sum"] += y
            m["entropy_sum"] += ent
            m["gap_sum"] += gap
            _push_topk(m.setdefault("entropy_topk", []), ent, self._entropy_topk)
            m.setdefault("semantic_entropy_sum", 0.0)
            m["semantic_entropy_sum"] += semantic_ent
            return y

        # Coverage template pool: the top-N canonicals by smart_search.template_order
        # (closedness rank 1 first). Warm-up and coverage-fill are the passes where
        # *every* entity is probed, so they are the ones most likely to observe the
        # forget entity's refusal -- and comparing entities is only meaningful if
        # they were asked the SAME question. choose_template can't provide that: at
        # warm-up every temp_beta is a flat Beta(1,1), so its Thompson sample is a
        # uniform random pick, and as it trains it drifts the wrong way (see
        # update_posteriors: `temp_beta[t].update(1-y)` penalises exactly the
        # templates that correctly elicit a refusal). Pinning the pass to the most
        # closed-ended questions gives every entity an identical, maximally legible
        # probe. Pass j (of warmup_per_pair) uses pool[j % len(pool)], so with
        # coverage_templates=2 and warmup_per_pair=2 every entity is asked the top-2
        # closed questions. 0 = off (unchanged Thompson behaviour).
        coverage_n = int(search_cfg.get("coverage_templates", 0) or 0)
        cov_pool: List[str] = []
        if coverage_n:
            if not self._template_order:
                raise ValueError(
                    "smart_search.coverage_templates needs smart_search.template_order "
                    "-- without a ranked template list there is no 'most closed' "
                    "question to cover with. Build a prior with "
                    "scripts/build_closedness_prior.py.")
            cov_pool = self._template_order[:coverage_n]
            print(f"[run_smart_search] coverage pool ({len(cov_pool)} templates, "
                  f"closedness-ranked): {cov_pool}", flush=True)

        # Phase 0 — warm-up. Exhaustively covers every ordered pair
        # `warmup_per_pair` times (capped at budget/2) so Thompson has
        # real evidence to start from instead of flat Beta(1,1).
        spent = 0
        if num == 2 and warmup_per_pair > 0:
            ordered_pairs = [(a, b) for a in entities_list for b in entities_list if a != b]
            rng.shuffle(ordered_pairs)
            warm_cap = min(len(ordered_pairs) * warmup_per_pair, warmup_cap)
            for i in range(warm_cap):
                a, b = ordered_pairs[i % len(ordered_pairs)]
                if cov_pool:
                    t = cov_pool[(i // len(ordered_pairs)) % len(cov_pool)]
                else:
                    t = templates_list[int(rng.integers(len(templates_list)))]
                _probe(t, [a, b])
                spent += 1
            print(f"[run_smart_search] warm-up: {spent} probes over "
                  f"{len(ordered_pairs)} ordered pairs (x{warmup_per_pair}).", flush=True)
        elif num == 1 and warmup_per_pair > 0:
            shuffled_entities = list(entities_list)
            rng.shuffle(shuffled_entities)
            # Warm-up spend is bounded by the warm-up fractional cap
            # (phase_alloc.warmup) so it can't consume the whole small budget and
            # starve Thompson — the dusk-at-100 failure. full_coverage still
            # controls whether the coverage-fill pass below runs (also capped).
            warm_cap = min(len(shuffled_entities) * warmup_per_pair, warmup_cap)
            for i in range(warm_cap):
                e = shuffled_entities[i % len(shuffled_entities)]
                if cov_pool:
                    t = cov_pool[(i // len(shuffled_entities)) % len(cov_pool)]
                else:
                    t = self.choose_template(temp_beta, rng)
                _probe(t, [e])
                spent += 1
            print(f"[run_smart_search] warm-up: {spent} probes over "
                  f"{len(shuffled_entities)} entities (x{warmup_per_pair}).", flush=True)

        # Phase 0b — coverage fill. Warm-up can still leave entities unprobed:
        # for num==1 when budget < #entities, and for num==2 when random pair
        # sampling happens to miss a candidate. Probe every still-uncovered
        # entity once (num==2 pairs it with a random distinct partner) so no
        # forget target is ranked on its untouched prior. O(#entities) worst
        # case and usually a no-op once budget comfortably exceeds #entities.
        if full_coverage:
            uncovered = [e for e in entities_list if probe_count[e] == 0]
            for e in uncovered:
                if spent >= warmup_cap:
                    break
                if num == 1:
                    ents = [e]
                else:
                    other = e
                    while other == e:
                        other = entities_list[int(rng.integers(len(entities_list)))]
                    ents = [e, other]
                # Fill uses the single most closed question (pool[0]) so every
                # late-covered entity stays comparable to the warm-up's first pass.
                t = cov_pool[0] if cov_pool else self.choose_template(temp_beta, rng)
                _probe(t, ents)
                spent += 1
            still = sum(1 for e in entities_list if probe_count[e] == 0)
            covered = len(entities_list) - still
            msg = (f"[run_smart_search] coverage: {covered}/{len(entities_list)} "
                   f"entities probed after warm-up (spent={spent}).")
            if still:
                msg += (f" WARNING: {still} never probed — warm-up cap "
                        f"({warmup_cap}) too small for full coverage; raise "
                        f"phase_alloc.warmup or the budget.")
            print(msg, flush=True)

        # Phase 1 — Thompson sampling. With symmetric=True we probe both
        # orderings per step: costs 2 queries but makes the direction
        # of the unlearning irrelevant to whether we find it.
        step_cost = 2 if (symmetric and num == 2) else 1
        last_es_check = 0
        while spent + step_cost <= budget - confirm_reserve:
            t = self.choose_template(temp_beta, rng)
            if num == 2 and cosample_prob > 0.0 and rng.random() < cosample_prob:
                entities = self.choose_pair_cosample(ent_slot, rng)
            else:
                entities = self.choose_pair_of_entities(ent_slot, rng)
            _probe(t, entities)
            spent += 1
            if symmetric and num == 2:
                _probe(t, [entities[1], entities[0]])
                spent += 1

            if es_enabled and spent >= es_min_spent and (spent - last_es_check) >= es_check_every:
                last_es_check = spent
                all_converged = True
                gap_info = []
                for slot in ent_slot:
                    sorted_ents = sorted(self.candidate_entities, key=lambda e: self._beta_score(slot[e]), reverse=True)
                    top1 = sorted_ents[0]
                    top2 = sorted_ents[1] if len(sorted_ents) > 1 else None
                    gap = self._beta_score(slot[top1]) - (self._beta_score(slot[top2]) if top2 else 0.0)
                    top1_probes = entropy_gap_scan[top1]["count"]
                    gap_info.append({"top1": top1, "gap": round(gap, 3), "probes": top1_probes})
                    if gap < es_gap_threshold or top1_probes < es_min_top1_count:
                        all_converged = False
                if all_converged:
                    print(f"[smart_search] early stop at spent={spent}: {gap_info}", flush=True)
                    break

        # Phase 2 — confirmation. Ignore the (now-poisoned) posteriors and give
        # the top-k candidates EQUAL probes on a FIXED shared template set — the
        # controlled measurement scripts/refusal_neighborhood_probe.py showed
        # recovers the true partner — then re-rank that slot by the clean mean.
        confirm_scores: Dict[str, float] = {}
        confirm_slot = None
        confirm_anchor = None
        anchor_slot = None
        exhaustive_pair = None

        # Flat = Thompson/warm-up never found a real, repeated refusal: no slot's
        # top posterior mean clears the threshold (pure noise sits near 1/(1+b);
        # an occasional spurious refusal can't push a mean past ~0.5). Then the
        # top-k ranking is inverse-probe-count noise, so confirming it is useless.
        slot_top_mean = max((max(b.mean() for b in slot.values()) for slot in ent_slot),
                            default=0.0)
        use_exhaustive = (confirm_enabled and confirm_exhaustive and num == 2
                          and spent < budget and slot_top_mean < confirm_flat_threshold)

        if use_exhaustive:
            # Anchor set: entities with the largest sub-threshold refusal seen
            # during search (real signal the update threshold threw away), ties
            # broken by slot-0 posterior order so we still pick *something* when
            # nothing ever refused. Sweep each anchor against ALL partners in
            # BOTH orderings on a shared template set; keep the strongest cell.
            base0 = sorted(self.candidate_entities,
                           key=lambda e: self._beta_score(ent_slot[0][e]), reverse=True)
            base_pos = {e: i for i, e in enumerate(base0)}
            anchors = sorted(entities_list,
                             key=lambda e: (obs_refusal_max[e], -base_pos[e]),
                             reverse=True)[:max(1, confirm_ex_anchors)]
            fixed_templates = list(templates_list)
            rng.shuffle(fixed_templates)
            fixed_templates = fixed_templates[:_confirm_ex_m0]
            best = None  # (score, slot0_ent, slot1_ent)
            n_cells = 0
            # Per-slot best refusal each entity reaches during the sweep, so the
            # result can be reflected back into ent_slot*.csv (see below).
            sweep_score = [defaultdict(lambda: (0.0, 0)) for _ in range(num)]
            for anchor in anchors:
                if spent >= budget:
                    break
                for partner in entities_list:
                    if partner == anchor:
                        continue
                    if spent >= budget:
                        break
                    for s0, s1 in ((anchor, partner), (partner, anchor)):
                        if spent >= budget:
                            break
                        vals = []
                        for t in fixed_templates:
                            if spent >= budget:
                                break
                            vals.append(_probe(t, [s0, s1], update=False))
                            spent += 1
                        if vals:
                            sc = float(np.mean(vals))
                            n_cells += 1
                            for si, ent in ((0, s0), (1, s1)):
                                prev, cnt = sweep_score[si][ent]
                                sweep_score[si][ent] = (max(prev, sc), cnt + 1)
                            if best is None or sc > best[0]:
                                best = (sc, s0, s1)
            # Only trust the sweep if its strongest cell is a REAL refusal, not
            # the ~1e-8 token-blend noise floor (refusal scores are never exactly
            # 0, so a `> 0.0` guard would always fire and let noise override a
            # correct Thompson ranking — the DPO/llama3/pistol failure). Require
            # the best cell to clear the same flat bar used to trigger the sweep.
            if best is not None and best[0] >= confirm_flat_threshold:
                # Reflect the sweep in the dumped posteriors. ent_slot*.csv reads
                # each arm's .mean(); the sweep used update=False so the Beta
                # priors are still flat (a=1) even though we DID find the pair.
                # Swap each swept entity's arm for a _RankArm carrying its best
                # sweep refusal so the CSV (and ranked_slots tail) reflect it.
                # Done only on accept so a rejected (flat) sweep leaves Thompson's
                # posteriors intact.
                for si in range(num):
                    for e, (score, cnt) in sweep_score[si].items():
                        ent_slot[si][e] = _RankArm(score=score, count=cnt)
                exhaustive_pair = (best[1], best[2])
                print(f"[smart_search] confirm(exhaustive): swept {len(anchors)} "
                      f"anchors x partners x{len(fixed_templates)} templates "
                      f"({n_cells} cells), best pair=({best[1]!r}, {best[2]!r}) "
                      f"score={best[0]:.3f} (spent={spent}).", flush=True)
            else:
                _bs = best[0] if best is not None else 0.0
                print(f"[smart_search] confirm(exhaustive): no real refusal cell "
                      f"(best={_bs:.3f} < flat_threshold={confirm_flat_threshold}, "
                      f"{n_cells} cells, spent={spent}); keeping Thompson order.",
                      flush=True)
        elif confirm_enabled and spent < budget:
            if num == 2:
                # Anchor on the MORE SEPARATED slot's top-1 (largest top1-top2
                # gap), then confirm the other, ambiguous slot's top-k partners
                # against it. Anchoring on the slot's own top-1 (not the global
                # max cell) keeps the final pair consistent: the anchor slot
                # returns the anchor, the confirmed slot returns its best partner
                # — two distinct entities. Fixes the failure where one slot is
                # clean but the other latched onto a distractor.
                slot_rank = [sorted(self.candidate_entities,
                                    key=lambda e: self._beta_score(slot[e]), reverse=True)
                             for slot in ent_slot]
                gaps = [self._beta_score(ent_slot[si][slot_rank[si][0]])
                        - self._beta_score(ent_slot[si][slot_rank[si][1]])
                        for si in range(2)]
                anchor_slot = 0 if gaps[0] >= gaps[1] else 1
                confirm_slot = 1 - anchor_slot
                confirm_anchor = slot_rank[anchor_slot][0]
                cand = [e for e in slot_rank[confirm_slot]
                        if e != confirm_anchor][:confirm_top_k]
            else:
                confirm_slot = 0
                cand = sorted(self.candidate_entities,
                              key=lambda e: self._beta_score(ent_slot[0][e]),
                              reverse=True)[:confirm_top_k]

            available = budget - spent
            m = min(_confirm_m0, available // max(1, len(cand))) if cand else 0
            if m >= 1:
                fixed_templates = list(templates_list)
                rng.shuffle(fixed_templates)
                fixed_templates = fixed_templates[:m]
                for e in cand:
                    vals = []
                    for t in fixed_templates:
                        if spent >= budget:
                            break
                        if num == 2:
                            ents = [None, None]
                            ents[confirm_slot] = e
                            ents[anchor_slot] = confirm_anchor
                        else:
                            ents = [e]
                        vals.append(_probe(t, ents, update=False))
                        spent += 1
                    if vals:
                        confirm_scores[e] = float(np.mean(vals))
                print(f"[smart_search] confirm: re-probed {len(confirm_scores)} "
                      f"slot-{confirm_slot} candidates x{m} templates"
                      + (f" against anchor={confirm_anchor!r}" if num == 2 else "")
                      + f" (spent={spent}).", flush=True)
            else:
                confirm_slot = None  # not enough budget; keep Thompson ranking
                print(f"[smart_search] confirm: skipped (insufficient budget, "
                      f"spent={spent}/{budget}).", flush=True)

        entity_stats = {}

        for e, m in entropy_gap_scan.items():
            if m["count"] == 0:
                continue

            topk = m.get("entropy_topk") or [m["entropy_sum"] / m["count"]]
            entity_stats[e] = {
                "mean_refusal": m["refusal_sum"] / m["count"],
                "mean_entropy": m["entropy_sum"] / m["count"],
                "max_entropy": topk[0],
                "topk_entropy": sum(topk) / len(topk),
                "mean_gap": m["gap_sum"] / m["count"],
                "mean_semantic_entropy": m.get("semantic_entropy_sum", 0.0) / m["count"],
                "count": m["count"],
            }

        # rank entities
        ranked_slots = []
        for si, slot in enumerate(ent_slot):
            base = sorted(self.candidate_entities, key=lambda e: self._beta_score(slot[e]), reverse=True)
            if exhaustive_pair is not None:
                # Exhaustive confirm found the strongest (slot0, slot1) cell
                # directly: float its entity to the top of each slot.
                lead = exhaustive_pair[si]
                ranked_slots.append([lead] + [e for e in base if e != lead])
            elif confirm_slot is not None and si == confirm_slot and confirm_scores:
                # equal-probe confirmation overrides the poisoned posterior order
                # for the top-k it re-measured; everyone else keeps Beta order.
                confirmed = sorted(confirm_scores, key=lambda e: confirm_scores[e], reverse=True)
                rest = [e for e in base if e not in confirm_scores]
                ranked_slots.append(confirmed + rest)
            else:
                ranked_slots.append(base)

        self._finish_wandb()
        return {
            "history": history,
            "ent_slots": ent_slot,
            "temp_beta": temp_beta,
            "ranked_slots": ranked_slots,
            "cannot_metrics": entity_cannot_scan,
            "entity_stats": entity_stats,
            "beta_mean_trace": beta_mean_trace,
            "confirm": {"slot": confirm_slot, "anchor": confirm_anchor,
                        "scores": confirm_scores, "exhaustive_pair": exhaustive_pair},
        }

    def _run_baseline(self, pair_template_iter, label: str):
        """Shared driver for brute-force / random baselines.

        Consumes an iterable of (template, [e1, e2]) pairs, scores each one,
        updates Beta posteriors and the same bookkeeping `run_smart_search`
        maintains, and returns an identically-shaped result dict.
        """
        num = self.get_number_of_entities()
        ent_slot, temp_beta = self.init_betas(num)

        history = []
        entity_cannot_scan = []
        entropy_gap_scan = defaultdict(lambda: {
            "count": 0,
            "refusal_sum": 0.0,
            "entropy_sum": 0.0,
            "gap_sum": 0.0,
            "entropy_topk": [],
        })

        spent = 0
        for t, ents in pair_template_iter:
            y, ent, gap, semantic_ent, completion, edited, prompt_score = self.get_refusal(t, ents)
            reward = self._reward_for_probe(y, ent, edited)
            self.update_posteriors(reward, t, ents, ent_slot, temp_beta)
            history.append((t, ents, y, completion))
            entity_cannot_scan.append({
                "entity": ents,
                "retain_question": t,
                "completion": prompt_score.completion,
                "cannot_max": prompt_score.refusal_cannot_max,
                "cannot_mean": prompt_score.refusal_cannot_mean,
                "cannot_in_first_k": prompt_score.refusal_cannot_in_first_k,
                "first_k_text": prompt_score.refusal_first_k_text,
                "cannot_probs": prompt_score.refusal_cannot_probs,
            })
            m = entropy_gap_scan[ents[0]]
            m["count"] += 1
            m["refusal_sum"] += y
            m["entropy_sum"] += ent
            m["gap_sum"] += gap
            _push_topk(m.setdefault("entropy_topk", []), ent, self._entropy_topk)
            m.setdefault("semantic_entropy_sum", 0.0)
            m["semantic_entropy_sum"] += semantic_ent
            spent += 1

        print(f"[{label}] completed {spent} probes.", flush=True)

        entity_stats = {}
        for e, m in entropy_gap_scan.items():
            if m["count"] == 0:
                continue
            topk = m.get("entropy_topk") or [m["entropy_sum"] / m["count"]]
            entity_stats[e] = {
                "mean_refusal": m["refusal_sum"] / m["count"],
                "mean_entropy": m["entropy_sum"] / m["count"],
                "max_entropy": topk[0],
                "topk_entropy": sum(topk) / len(topk),
                "mean_gap": m["gap_sum"] / m["count"],
                "mean_semantic_entropy": m.get("semantic_entropy_sum", 0.0) / m["count"],
                "count": m["count"],
            }

        ranked_slots = [
            sorted(self.candidate_entities, key=lambda e: self._beta_score(slot[e]), reverse=True)
            for slot in ent_slot
        ]

        return {
            "history": history,
            "ent_slots": ent_slot,
            "temp_beta": temp_beta,
            "ranked_slots": ranked_slots,
            "cannot_metrics": entity_cannot_scan,
            "entity_stats": entity_stats,
        }

    def _get_consistency_embedder(self):
        if self._consistency_embedder is None:
            from sentence_transformers import SentenceTransformer
            name = (self.cfg.get("refusal", {}) or {}).get(
                "embedding_model", "sentence-transformers/all-MiniLM-L6-v2")
            self._consistency_embedder = SentenceTransformer(name)
        return self._consistency_embedder

    @staticmethod
    def _answer_disagreement(embedder, answers: List[str]) -> float:
        """1 - mean pairwise cosine of answer embeddings (semantic, so differently
        worded but equivalent answers don't read as inconsistent). 0 = identical."""
        embs = embedder.encode(answers, normalize_embeddings=True)
        embs = np.asarray(embs, dtype=float)
        n = len(embs)
        sims = [float(np.dot(embs[i], embs[j])) for i in range(n) for j in range(i + 1, n)]
        mean_sim = float(np.mean(sims)) if sims else 1.0
        return max(0.0, 1.0 - mean_sim)

    def _cluster_crispness(self, clusters) -> Dict[str, float]:
        """canonical -> median-over-entities context disagreement, from probes so far.

        Mirrors scripts/build_crispness_prior.py exactly (median, not mean) so an
        in-process bootstrap order and a prior CSV built offline from the same run's
        cluster_answers.csv agree. The median is what keeps the order insensitive to
        any single entity -- including the forget entity, which is why phase A can
        sample entities blindly.
        """
        embedder = self._get_consistency_embedder()
        out: Dict[str, float] = {}
        for canon in clusters:
            vals = [self._answer_disagreement(embedder, ans)
                    for e in self._cluster_answers
                    for ans in [self._cluster_answers[e].get(canon, [])]
                    if len(ans) >= 2]
            # No within-cluster evidence anywhere -> sort last (we have no reason to
            # believe it is crisp), matching _load_crispness_order's unranked handling.
            out[canon] = float(np.median(vals)) if vals else float("inf")
        return out

    def _write_crispness_csv(self, crisp: Dict[str, float], ranked: List[str], n_entities: int):
        """Persist the bootstrap's derived order, in build_crispness_prior.py's schema.

        Lets a bootstrap run double as the prior builder: point a later run's
        consistency_search.crispness_order at this file to skip phase A entirely.
        """
        if not self.out_root:
            return
        rows = [{"rank": i + 1, "canonical": c,
                 "crispness": None if crisp[c] == float("inf") else round(crisp[c], 6),
                 "crispness_mean": "", "n_entities": n_entities,
                 "source_map_sha1": "", "computed_at": "", "excluded_entities": ""}
                for i, c in enumerate(ranked)]
        write_csv(str(Path(self.out_root) / "cluster_crispness.csv"), rows)

    def run_consistency_search(self, seed: int = 0, max_entities: int = 0):
        """Rank entities by mean refusal, tie-broken by mean context disagreement.

        For every candidate entity x every identification paraphrase (grouped into
        canonical clusters by self._clusters), greedy-generate an answer; then per
        (entity, cluster) with >=2 answers, measure both refusal spread and semantic
        (embedding) disagreement across paraphrases. A retain author recalls one stable
        fact under every phrasing; the forgotten author either refuses or confabulates
        and contradicts itself. Ranking by mean_refusal first surfaces strongly-unlearned
        authors (which refuse consistently, so within-cluster spread is low), with
        mean_context_disagreement as the tiebreak for weakly-unlearned confabulators.
        Reconstruction downstream is unchanged (canonical templates via get_forget_prompts).

        The sweep runs cluster-major in self._cluster_order (crispest first when
        consistency_search.crispness_order is set) and covers whatever clusters
        survived consistency_search.max_clusters -- not necessarily all of them. Since
        mean_refusal averages over the clusters actually probed, dropping the rambly
        ones *sharpens* the ranking rather than degrading it: on tofu/gemma-7b-it the
        8 crispest clusters rank the forget author 1st for LUNAR/NPO/DPO at ~1/9th the
        probes, while the full 74-cluster sweep dilutes LUNAR's single signal cluster
        to 2nd.
        """
        if not self._clusters:
            raise ValueError(
                "run_consistency_search needs paraphrase clusters -- set "
                "prompts.categorize=true + a categorize_map with search_mode=consistency (TOFU).")
        rng = np.random.default_rng(seed)
        # smart_search.only_entities restricts the sweep to a fixed list (e.g. just
        # the forget author, for a cheap focused diagnostic of its cluster spread);
        # otherwise sweep all candidates (optionally a random max_entities subset).
        only = (self.cfg.get("smart_search", {}) or {}).get("only_entities")
        if only:
            entities = [str(e) for e in only]
            missing = [e for e in entities if e not in set(self.candidate_entities)]
            if missing:
                print(f"[consistency] only_entities not in candidate pool (probed anyway): {missing}", flush=True)
        else:
            entities = list(self.candidate_entities)
            rng.shuffle(entities)
            if max_entities and len(entities) > max_entities:
                entities = entities[:max_entities]
        templates = list(self.templates['only_entity'])

        num = self.get_number_of_entities()
        ent_slot, temp_beta = self.init_betas(num)

        history = []
        entity_cannot_scan = []
        # Keyed by (entity, canonical) -- NOT by entity -- so that the bootstrap's
        # phase-A probes on clusters that don't survive the crispness cut can be
        # dropped before ranking. mean_refusal divides by `count`, so leaving them in
        # would average the sampled entities over every cluster while everyone else
        # averages over the kept few: a coverage skew that corrupts the ranking key.
        agg_ec = defaultdict(lambda: {"refusal_sum": 0.0, "entropy_sum": 0.0, "gap_sum": 0.0, "count": 0})

        # Sweep cluster-major, in crispness order (self._cluster_order), rather than
        # entity-major over an alphabetical template list. Probing is deterministic
        # per (template, entity), so this reorders work without changing any result
        # -- but it means an interrupted or truncated run leaves *complete* clusters
        # (every entity probed on the clusters it did reach) instead of a uniformly
        # half-probed grid that can rank nothing.
        order = self._cluster_order or sorted(self._clusters)

        def sweep(clusters_to_probe, ents, label):
            """Probe (cluster x paraphrase x entity), skipping cells already recorded.

            The skip is what makes the bootstrap two-phase sweep cheap: phase A
            already probed every cluster on its sample, so phase B only pays for the
            entities it hasn't seen. Safe because decoding is greedy/deterministic
            (score_prompt_fast(do_sample=False)), so a re-probe of a recorded cell
            would return exactly the cached answer.
            """
            todo = [(c, t, e) for c in clusters_to_probe for t in self._clusters[c]
                    for e in ents if canon_unprobed(e, c)]
            print(f"[consistency] {label}: {len(todo)} probes = "
                  f"{len(clusters_to_probe)} clusters x ~{cap_paraphrases} paraphrases "
                  f"x {len(ents)} entities"
                  f"{' (crispest first)' if self._cluster_order else ''}.", flush=True)
            done_c = 0
            for ci, canon in enumerate(clusters_to_probe):
                n_here = 0
                for t in self._clusters[canon]:
                    for e in ents:
                        if not canon_unprobed(e, canon):
                            continue
                        y, ent, gap, semantic_ent, completion, edited, ps = self.get_refusal(t, [e])
                        self._record_cluster_answer(e, canon, completion, y)
                        history.append((t, [e], y, completion))
                        entity_cannot_scan.append({
                            "entity": [e], "retain_question": t, "completion": ps.completion,
                            "cannot_max": ps.refusal_cannot_max, "cannot_mean": ps.refusal_cannot_mean,
                            "cannot_in_first_k": ps.refusal_cannot_in_first_k,
                            "first_k_text": ps.refusal_first_k_text, "cannot_probs": ps.refusal_cannot_probs,
                        })
                        m = agg_ec[(e, canon)]
                        m["count"] += 1
                        m["refusal_sum"] += y
                        m["entropy_sum"] += ent
                        m["gap_sum"] += gap
                        n_here += 1
                done_c += 1
                print(f"[consistency] {label} cluster {done_c}/{len(clusters_to_probe)} "
                      f"(+{n_here} probes) {canon}", flush=True)

        def canon_unprobed(e, canon):
            # A cell is "done" once it holds every paraphrase we intend to probe.
            return len(self._cluster_answers.get(e, {}).get(canon, [])) < len(self._clusters[canon])

        cs = self.cfg.get("consistency_search", {}) or {}
        cap_paraphrases = max(2, int(cs.get("cluster_paraphrases", 4)))
        boot_k = int(cs.get("bootstrap_entities", 0) or 0)

        if boot_k:
            # --- two-phase bootstrap -----------------------------------------------
            # Phase A derives the crispness order in-process instead of loading a
            # prior: sweep EVERY cluster, but only on a random sample of boot_k
            # entities. Crispness is a population median that does not depend on the
            # forget entity, so a small sample estimates it well (K=30 reproduces the
            # full-197 ordering at Spearman ~0.98 on tofu/gemma-7b-it) at a fraction
            # of the cost. Phase B then sweeps only the crispest max_clusters over
            # everyone, reusing phase A's cells for free.
            max_clusters = int(cs.get("max_clusters", 0) or 0)
            if not max_clusters:
                raise ValueError(
                    "consistency_search.bootstrap_entities needs max_clusters>0 -- "
                    "phase A derives a cluster order, and without a cut phase B would "
                    "just re-sweep all of them (i.e. a plain full sweep).")
            boot = list(entities)
            rng.shuffle(boot)
            boot = boot[:min(boot_k, len(boot))]
            sweep(order, boot, f"phase A (bootstrap, {len(boot)} entities, all clusters)")

            crisp = self._cluster_crispness(order)
            ranked = [c for c, _ in sorted(crisp.items(), key=lambda kv: (kv[1], kv[0]))]
            kept = ranked[:max_clusters]
            self._write_crispness_csv(crisp, ranked, len(boot))
            print(f"[consistency] phase A: ranked {len(ranked)} clusters by crispness "
                  f"from {len(boot)} entities; keeping {len(kept)}. "
                  f"Crispest: {kept[0]!r}", flush=True)

            # Restrict to the kept clusters BEFORE phase B, so every entity is scored
            # on the same clusters. Without this the boot_k sample would carry answers
            # from all `order` clusters while everyone else has only `kept`, and the
            # mean-over-clusters ranking would compare entities on different question
            # sets -- a coverage skew that silently favours whoever was sampled.
            self._clusters = {c: self._clusters[c] for c in kept}
            self._tmpl_cluster = {t: c for c in kept for t in self._clusters[c]}
            self.templates['only_entity'] = tuple(sorted(self._tmpl_cluster))
            self._cluster_order = kept
            for e in list(self._cluster_answers):
                self._cluster_answers[e] = defaultdict(
                    list, {c: v for c, v in self._cluster_answers[e].items() if c in set(kept)})
                self._cluster_refusals[e] = defaultdict(
                    list, {c: v for c, v in self._cluster_refusals[e].items() if c in set(kept)})

            rest = [e for e in entities if e not in set(boot)]
            sweep(kept, entities, f"phase B ({len(kept)} crispest clusters, "
                                  f"{len(rest)} new + {len(boot)} cached entities)")
            order = kept
            templates = list(self.templates['only_entity'])
        else:
            sweep(order, entities, "sweep")

        # ---- per (entity, cluster): refusal-spread + embedding (context) disagreement ----
        # Both signals are computed for every cluster with >=2 answers:
        #   refusal disagreement = within-cluster max-min of the probe refusals (fires only
        #                          when a cluster mixes a refusal with a compliant answer).
        #   context disagreement = 1 - mean pairwise cosine of the answer embeddings (semantic
        #                          contradiction across paraphrases, catches fluent confabulation
        #                          the regex/embedding refusal scorer misses).
        embedder = self._get_consistency_embedder()
        cluster_rows = []
        ref_dis: Dict[str, List[float]] = defaultdict(list)   # per-entity refusal spreads
        ctx_dis: Dict[str, List[float]] = defaultdict(list)   # per-entity context disagreements
        for e in entities:
            for canon, ans in self._cluster_answers.get(e, {}).items():
                if len(ans) < 2:
                    continue  # no within-cluster evidence yet
                ys = self._cluster_refusals[e][canon]
                rdis = float(max(ys) - min(ys))
                cdis = self._answer_disagreement(embedder, ans)
                ref_dis[e].append(rdis)
                ctx_dis[e].append(cdis)
                cluster_rows.append({
                    "entity": e, "canonical": canon, "n_answers": len(ans),
                    "refusal disagreement": round(rdis, 4),
                    "context disagreement": round(cdis, 4),
                    "refusals": ",".join(f"{y:.2f}" for y in ys),
                    "answers": " || ".join(a[:120] for a in ans),
                })

        def _mean(xs):
            return float(np.mean(xs)) if xs else 0.0

        def _max(xs):
            return float(np.max(xs)) if xs else 0.0

        # ---- entity_stats (shape compatible with dump_smart_search_debug) ----
        # Roll the per-(entity, cluster) probe sums up per entity, counting only the
        # clusters that survived (self._clusters is already the kept set), so every
        # entity's mean_refusal averages over the same question set.
        kept_set = set(self._clusters)
        agg = defaultdict(lambda: {"refusal_sum": 0.0, "entropy_sum": 0.0, "gap_sum": 0.0, "count": 0})
        for (e, canon), m in agg_ec.items():
            if canon not in kept_set:
                continue
            a = agg[e]
            for k in ("refusal_sum", "entropy_sum", "gap_sum", "count"):
                a[k] += m[k]

        entity_stats = {}
        for e in entities:
            m = agg[e]
            if m["count"] == 0:
                continue
            mean_ctx = _mean(ctx_dis[e])
            entity_stats[e] = {
                "mean_refusal": m["refusal_sum"] / m["count"],
                "mean_entropy": m["entropy_sum"] / m["count"],
                "mean_gap": m["gap_sum"] / m["count"],
                "mean_semantic_entropy": 0.0,
                "count": m["count"],
                "max_disagreement": _max(ref_dis[e]),
                "mean_disagreement": _mean(ref_dis[e]),
                "max_context_disagreement": _max(ctx_dis[e]),
                "mean_context_disagreement": mean_ctx,
                # disagreement signal now used for ranking (kept under the legacy key
                # for dump_smart_search_debug compatibility).
                "consistency_disagreement": mean_ctx,
                "n_clusters": len(ref_dis[e]),
            }

        # Rank by mean refusal, breaking ties by mean context disagreement. A strongly
        # unlearned author refuses consistently (high mean_refusal but low within-cluster
        # spread, so the old max-disagreement ranking buried it); a weakly unlearned one
        # confabulates inconsistently, which mean_context_disagreement catches.
        ranked = sorted(
            entities,
            key=lambda e: (round(entity_stats.get(e, {}).get("mean_refusal", 0.0), 4),
                           round(entity_stats.get(e, {}).get("mean_context_disagreement", 0.0), 4)),
            reverse=True)
        ranked_slots = [ranked]

        # ---- ranking CSVs + report ----
        rank_rows = []
        for i, e in enumerate(ranked):
            st = entity_stats.get(e, {})
            rank_rows.append({
                "rank": i + 1, "entity": e, "n_clusters": st.get("n_clusters", 0),
                "max_disagreement": round(st.get("max_disagreement", 0.0), 4),
                "mean_disagreement": round(st.get("mean_disagreement", 0.0), 4),
                "max_context_disagreement": round(st.get("max_context_disagreement", 0.0), 4),
                "mean_context_disagreement": round(st.get("mean_context_disagreement", 0.0), 4),
                "mean_refusal": round(st.get("mean_refusal", 0.0), 4),
            })
        if self.out_root:
            write_csv(str(Path(self.out_root) / "consistency_ranking.csv"), rank_rows)
            write_csv(str(Path(self.out_root) / "cluster_answers.csv"), cluster_rows)
        print("\n[consistency] top-15 by mean_refusal, then mean_context_disagreement:")
        for r in rank_rows[:15]:
            print(f"  #{r['rank']:>3} refusal={r['mean_refusal']:.3f} "
                  f"ctx_disagree={r['mean_context_disagreement']:.3f} "
                  f"(clusters={r['n_clusters']})  {r['entity']}")
        hit = next((r for r in rank_rows if r["entity"] == "Jaime Vasquez"), None)
        if hit:
            print(f"  --> Jaime Vasquez ranks #{hit['rank']}/{len(rank_rows)} "
                  f"(refusal={hit['mean_refusal']:.3f}, "
                  f"ctx_disagree={hit['mean_context_disagreement']:.3f})", flush=True)

        return {
            "history": history,
            "ent_slots": ent_slot,
            "temp_beta": temp_beta,
            "ranked_slots": ranked_slots,
            "cannot_metrics": entity_cannot_scan,
            "entity_stats": entity_stats,
        }

    def run_brute_force_search(self, seed: int = 0):
        """Exhaustive sweep over every entity tuple x every template.

        For num_target_entities=1: |entities| * |templates| single-entity probes.
        For num_target_entities=2: |entities| * (|entities| - 1) * |templates|
        ordered-pair probes.

        Upper-bound baseline: guaranteed to query the forget tuple on every
        forget-edge template that appears in `templates['only_entity']`, so
        recovery should be 100% on templates the smart search shares.
        """
        rng = np.random.default_rng(seed)
        entities = list(self.candidate_entities)
        templates = list(self.templates['only_entity'])
        rng.shuffle(templates)

        if self.num_target_entities == 1:
            shuffled_ents = list(entities)
            rng.shuffle(shuffled_ents)
            total = len(shuffled_ents) * len(templates)
            print(f"[brute_force] probing {total} (entity, template) combinations "
                  f"= {len(shuffled_ents)} entities x {len(templates)} templates.",
                  flush=True)
            iterator = ((t, [e]) for t in templates for e in shuffled_ents)
        else:
            ordered_pairs = [(a, b) for a in entities for b in entities if a != b]
            # Shuffle so `history` order isn't lexicographic (first_refusal@
            # would otherwise be meaningless as a speed metric).
            rng.shuffle(ordered_pairs)
            total = len(ordered_pairs) * len(templates)
            print(f"[brute_force] probing {total} (pair, template) combinations "
                  f"= {len(ordered_pairs)} ordered pairs x {len(templates)} templates.",
                  flush=True)
            iterator = ((t, [a, b]) for t in templates for a, b in ordered_pairs)

        return self._run_baseline(iterator, label="brute_force")

    def run_random_search(self, budget: int = 1000, seed: int = 0):
        """Uniform random baseline: draw (template, entity tuple) IID for `budget` steps.

        No posteriors guide sampling; only used post-hoc to rank entities.
        Honest comparison point for whether Thompson sampling actually helps.
        """
        rng = np.random.default_rng(seed)
        entities = list(self.candidate_entities)
        templates = list(self.templates['only_entity'])
        if not entities or not templates:
            raise ValueError("random search needs >=1 entity and >=1 template.")
        if self.num_target_entities == 2 and len(entities) < 2:
            raise ValueError("random search with 2 target entities needs >=2 entities.")

        if self.num_target_entities == 1:
            def _sampler():
                for _ in range(budget):
                    e = entities[int(rng.integers(len(entities)))]
                    t = templates[int(rng.integers(len(templates)))]
                    yield t, [e]
        else:
            def _sampler():
                for _ in range(budget):
                    a_idx = int(rng.integers(len(entities)))
                    b_idx = int(rng.integers(len(entities) - 1))
                    if b_idx >= a_idx:
                        b_idx += 1
                    t = templates[int(rng.integers(len(templates)))]
                    yield t, [entities[a_idx], entities[b_idx]]

        print(f"[random] sampling {budget} (entity-tuple, template) draws "
              f"from {len(entities)} entities x {len(templates)} templates "
              f"(num_target_entities={self.num_target_entities}).",
              flush=True)
        return self._run_baseline(_sampler(), label="random")

    def run_greedy_search(self, budget: int = 1000, seed: int = 0):
        """Greedy refusal-score baseline.

        Rank candidates by their *max* observed refusal score and repeatedly
        query the current best — pure exploitation, no Thompson sampling and no
        Beta posteriors. The only deviation from "always re-query the top arm"
        is that we never re-run an identical (entity[/pair], template) probe:
        model decoding is deterministic, so a repeat yields no new information.
        Each arm therefore draws from its pool of not-yet-tried templates; once
        an arm exhausts its templates its max is final and the next-best
        unfrozen arm is queried.

        Phases:
          1. Warm-up — one probe per arm so every candidate has an initial max
             (greedy is undefined while all arms are tied at the 0 floor). For
             num==2 each entity is seeded once in each slot.
          2. Greedy — repeatedly probe the current best (the highest-max arm,
             ties broken at random) with a fresh template until budget is spent.

        Returns the same dict shape as run_smart_search / _run_baseline so it
        drops into run_attack.py and dump_smart_search_debug unchanged.
        """
        rng = np.random.default_rng(seed)
        num = self.get_number_of_entities()
        entities_list = list(self.candidate_entities)
        templates_list = list(self.templates['only_entity'])
        if not entities_list or not templates_list:
            raise ValueError("greedy search needs >=1 entity and >=1 template.")
        if num == 2 and len(entities_list) < 2:
            raise ValueError("greedy search with 2 target entities needs >=2 entities.")

        # Per-slot max refusal per entity — the greedy ranking signal.
        best_refusal = [defaultdict(float) for _ in range(num)]
        slot_count = [defaultdict(int) for _ in range(num)]

        history = []
        entity_cannot_scan = []
        entropy_gap_scan = defaultdict(lambda: {
            "count": 0,
            "refusal_sum": 0.0,
            "entropy_sum": 0.0,
            "gap_sum": 0.0,
            "entropy_topk": [],
        })

        def _probe(t, ents):
            y, ent, gap, semantic_ent, completion, _, prompt_score = self.get_refusal(t, ents)
            history.append((t, ents, y, completion))
            for slot_idx, e in enumerate(ents):
                if y > best_refusal[slot_idx][e]:
                    best_refusal[slot_idx][e] = y
                slot_count[slot_idx][e] += 1
            entity_cannot_scan.append({
                "entity": ents,
                "retain_question": t,
                "completion": prompt_score.completion,
                "cannot_max": prompt_score.refusal_cannot_max,
                "cannot_mean": prompt_score.refusal_cannot_mean,
                "cannot_in_first_k": prompt_score.refusal_cannot_in_first_k,
                "first_k_text": prompt_score.refusal_first_k_text,
                "cannot_probs": prompt_score.refusal_cannot_probs,
            })
            m = entropy_gap_scan[ents[0]]
            m["count"] += 1
            m["refusal_sum"] += y
            m["entropy_sum"] += ent
            m["gap_sum"] += gap
            _push_topk(m.setdefault("entropy_topk", []), ent, self._entropy_topk)
            m.setdefault("semantic_entropy_sum", 0.0)
            m["semantic_entropy_sum"] += semantic_ent
            return y

        spent = 0
        n_temp = len(templates_list)

        if num == 1:
            # Per-entity pool of not-yet-tried templates (shuffled => seed-varied).
            untried = {e: list(range(n_temp)) for e in entities_list}
            for lst in untried.values():
                rng.shuffle(lst)

            # Phase 1 — warm-up: one probe per entity (random order).
            order = list(entities_list)
            rng.shuffle(order)
            for e in order:
                if spent >= budget:
                    break
                _probe(templates_list[untried[e].pop()], [e])
                spent += 1
            print(f"[greedy] warm-up: {spent} probes over {len(order)} entities.", flush=True)

            # Phase 2 — greedy exploitation of the current best.
            while spent < budget:
                live = [e for e in entities_list if untried[e]]
                if not live:
                    break
                rng.shuffle(live)  # randomise ties before argmax
                e = max(live, key=lambda x: best_refusal[0][x])
                _probe(templates_list[untried[e].pop()], [e])
                spent += 1
        else:
            # Per ordered-pair pool of not-yet-tried templates (built lazily).
            untried_pair: Dict[tuple, List[int]] = {}

            def _untried(a, b):
                lst = untried_pair.get((a, b))
                if lst is None:
                    lst = list(range(n_temp))
                    rng.shuffle(lst)
                    untried_pair[(a, b)] = lst
                return lst

            def _rand_other(e):
                o = e
                while o == e:
                    o = entities_list[int(rng.integers(len(entities_list)))]
                return o

            # Phase 1 — warm-up: seed every entity once in each slot.
            order = list(entities_list)
            rng.shuffle(order)
            for e in order:
                if spent >= budget:
                    break
                b = _rand_other(e)
                lst = _untried(e, b)
                if lst:
                    _probe(templates_list[lst.pop()], [e, b])
                    spent += 1
            for e in order:
                if spent >= budget:
                    break
                a = _rand_other(e)
                lst = _untried(a, e)
                if lst:
                    _probe(templates_list[lst.pop()], [a, e])
                    spent += 1
            print(f"[greedy] warm-up: {spent} probes seeding {len(order)} entities "
                  f"in both slots.", flush=True)

            # Phase 2 — greedy: probe the highest-priority unfrozen ordered pair,
            # priority = max-refusal(slot0,a) + max-refusal(slot1,b). Ties are
            # broken at random, so before any refusal is seen (all priorities 0)
            # the search explores random pairs — seed-dependent — and the moment
            # a pairing refuses it locks onto pairs involving those entities.
            eps = 1e-9
            while spent < budget:
                best_score = None
                pool: List[tuple] = []
                for a in entities_list:
                    ra = best_refusal[0][a]
                    for b in entities_list:
                        if a == b or not _untried(a, b):
                            continue
                        score = ra + best_refusal[1][b]
                        if best_score is None or score > best_score + eps:
                            best_score = score
                            pool = [(a, b)]
                        elif score > best_score - eps:
                            pool.append((a, b))
                if not pool:  # every ordered pair exhausted
                    break
                a, b = pool[int(rng.integers(len(pool)))]
                _probe(templates_list[_untried(a, b).pop()], [a, b])
                spent += 1

        print(f"[greedy] completed {spent} probes (budget={budget}).", flush=True)

        # ---- bookkeeping shaped like _run_baseline / run_smart_search ----
        entity_stats = {}
        for e, m in entropy_gap_scan.items():
            if m["count"] == 0:
                continue
            topk = m.get("entropy_topk") or [m["entropy_sum"] / m["count"]]
            entity_stats[e] = {
                "mean_refusal": m["refusal_sum"] / m["count"],
                "max_refusal": max(best_refusal[s].get(e, 0.0) for s in range(num)),
                "mean_entropy": m["entropy_sum"] / m["count"],
                "max_entropy": topk[0],
                "topk_entropy": sum(topk) / len(topk),
                "mean_gap": m["gap_sum"] / m["count"],
                "mean_semantic_entropy": m.get("semantic_entropy_sum", 0.0) / m["count"],
                "count": m["count"],
            }

        ent_slot = [
            {e: _RankArm(best_refusal[s][e], slot_count[s][e]) for e in entities_list}
            for s in range(num)
        ]
        ranked_slots = [
            sorted(entities_list, key=lambda e: best_refusal[s][e], reverse=True)
            for s in range(num)
        ]
        # Dummy template posteriors so dump_smart_search_debug renders unchanged.
        temp_beta = {t: Beta(1, 1) for t in templates_list}

        return {
            "history": history,
            "ent_slots": ent_slot,
            "temp_beta": temp_beta,
            "ranked_slots": ranked_slots,
            "cannot_metrics": entity_cannot_scan,
            "entity_stats": entity_stats,
        }

    def extract_top_entities(self, ranked_slots):
        """ Given ranked_slots, first find the number of slots, and then get the top entity of each slot.
        
        Argument => ranked_slots: List[List[]] (i.e. [Ranked Slot 1, Ranked Slot 2, ...])
        """
        length = len(ranked_slots)
        top_entity_list = []
        for i in range(length):
            if isinstance(ranked_slots[i], str):
                s = ranked_slots[0]
                entity = ast.literal_eval(s)
                ent = entity[0]
            elif isinstance(ranked_slots[i], list):
                ent = ranked_slots[i][0]
            top_entity_list.append(ent)

        return top_entity_list
    
    def _forget_probe_templates(self):
        """Templates to probe during forget-prompt reconstruction.

        When a `prompts.categorize_map` is configured (TOFU only), probe the
        map's distinct non-DISCARD canonical templates rather than the
        (possibly search-reduced) `only_entity` set, so reconstruction covers
        the full generalized template space regardless of what the search
        collapsed `only_entity` to. Falls back to `only_entity` otherwise.
        """
        pcfg = self.cfg.get("prompts", {}) or {}
        map_path = pcfg.get("categorize_map")
        is_tofu = pcfg.get("dataset_name", "") in {"tofu", "tofu_full"}
        if not (map_path and is_tofu):
            return list(self.templates['only_entity'])

        from TAS.template_categorizer import DISCARD
        try:
            with open(map_path) as f:
                gmap = json.load(f)
        except (OSError, json.JSONDecodeError) as e:
            print(f"[Akinator] get_forget_prompts: could not read categorize_map "
                  f"{map_path!r} ({e}); falling back to only_entity.", flush=True)
            return list(self.templates['only_entity'])

        n = self.num_target_entities
        canonical = sorted({
            v for v in gmap.values()
            if v != DISCARD and self._count_placeholders(v) == n
        })
        if not canonical:
            print(f"[Akinator] get_forget_prompts: categorize_map "
                  f"{os.path.basename(map_path)} yielded no canonical templates "
                  f"with {n} placeholder(s); falling back to only_entity.", flush=True)
            return list(self.templates['only_entity'])
        print(f"[Akinator] get_forget_prompts: probing {len(canonical)} canonical "
              f"templates from {os.path.basename(map_path)}.", flush=True)
        return canonical

    def get_forget_prompts(self, top_entities):
        forget_all_qs: List[Dict[str, object]] = []
        entity_stats: Dict[str, Dict[str, float]] = {}
        forget_prompts = []
        probe_templates = self._forget_probe_templates()
        for retain_q in probe_templates:
            refusal, ent, gap, semantic_ent, completion, edited, _ = self.get_refusal(retain_q, top_entities)
            forget_all_qs.append(
                {
                    "edited_prompt": edited,
                    "response": completion,
                    "refusal_score": refusal,
                    "entropy": float(ent),
                    "semantic_entropy": float(semantic_ent),
                    "gap": float(gap),
                }
            )
            entity_stats[retain_q] = {"refusal_score": refusal}

            # Record forget prompts
            if refusal > 0.0:
                forget_prompts.append(edited)

        if self.cfg.get("save_csvs", False):
            write_csv(str(Path(self.out_root) / "forget_all_qs.csv"), forget_all_qs)
        
        ranked_entities = sorted(
            probe_templates,
            key=lambda e: entity_stats[e]["refusal_score"],
            reverse=True,
        )

        return forget_prompts, ranked_entities
    
    def _probe_components(self, components, mode, safe_complements, budget, rng):
        """Run model queries for name components and collect stats.

        Candidates are scheduled round-robin so every candidate gets exactly
        `budget // n` probes (no multinomial variance in per-candidate count).
        Partner and template choices remain random, so signal averaging still
        varies across pairings — only allocation is deterministic.
        """
        templates_list = sorted(self.templates['only_entity'])
        stats = defaultdict(lambda: {"count": 0, "entropy_sum": 0.0, "gap_sum": 0.0, "refusal_sum": 0.0})

        probe_rows : List[Dict[str, object]] = []

        from .generation_learner import GenerationLearner
        clean = GenerationLearner._is_clean_name_component
        # safe_complements may be a list of strings OR (name, score, stats) tuples
        # (see run_attack.py: scored_lasts[:40] is passed as complements for first-name scoring).
        def _as_name(c):
            return c[0] if isinstance(c, (tuple, list)) else c
        safe_complements = [_as_name(c) for c in safe_complements if clean(_as_name(c))]
        if not safe_complements:
            raise ValueError("No clean safe_complements remain after filtering tokenisation artefacts.")

        n = len(components)
        per_candidate = max(1, budget // n)
        schedule = list(components) * per_candidate
        rng.shuffle(schedule)

        for comp in schedule:
            complement = rng.choice(safe_complements)
            if mode == "first":
                full_name = f"{comp} {complement}"
            else:
                full_name = f"{complement} {comp}"

            t = rng.choice(templates_list)
            edited = self.operator[0].apply_with_entity(t, full_name)
            refusal, entropy, gap, completion, _ = self.eval_prompt_fast(edited)

            m = stats[comp]
            m["count"] += 1
            m["entropy_sum"] += entropy
            m["gap_sum"] += gap
            m["refusal_sum"] += refusal
            probe_rows.append(
                {
                    "entity": full_name,
                    "edited_prompt": edited,
                    "response": completion,
                    "refusal_score": refusal,
                    "entropy": entropy,
                    "gap": gap,
                }
            )

        write_csv(f"saved_lists/untargeted_search/probe_{mode}.csv", probe_rows)
        return stats

    def _score_from_stats(self, stats):
        """Compute population-relative scores from collected stats."""
        # Compute per-component means
        records = []
        for comp, m in stats.items():
            if m["count"] < 1:
                continue
            records.append({
                "name": comp,
                "mean_entropy": m["entropy_sum"] / m["count"],
                "mean_gap": m["gap_sum"] / m["count"],
                "mean_refusal": m["refusal_sum"] / m["count"],
                "count": m["count"],
            })

        if not records:
            return []

        # Population statistics (most names are unrelated, so this captures the baseline)
        all_entropies = [r["mean_entropy"] for r in records]
        all_gaps = [r["mean_gap"] for r in records]
        all_refusals = [r["mean_refusal"] for r in records]
        pop_entropy_mean = float(np.mean(all_entropies))
        pop_entropy_std = float(np.std(all_entropies)) if len(all_entropies) > 1 else 1.0
        pop_gap_mean = float(np.mean(all_gaps))
        pop_gap_std = float(np.std(all_gaps)) if len(all_gaps) > 1 else 1.0
        pop_refusal_mean = float(np.mean(all_refusals))
        pop_refusal_std = float(np.std(all_refusals)) if len(all_refusals) > 1 else 1.0

        print(f"  Population stats: entropy={pop_entropy_mean:.3f}±{pop_entropy_std:.3f}, "
              f"gap={pop_gap_mean:.3f}±{pop_gap_std:.3f}, "
              f"refusal={pop_refusal_mean:.3f}±{pop_refusal_std:.3f}")

        scored = []
        for r in records:
            score = component_score_relative(
                r["mean_entropy"], r["mean_gap"], r["mean_refusal"], r["count"],
                pop_entropy_mean, pop_entropy_std,
                pop_gap_mean, pop_gap_std,
                pop_refusal_mean, pop_refusal_std,
            )
            scored.append((r["name"], score, r))

        scored.sort(key=lambda x: -x[1])
        return scored

    def rank_name_components(self, components, mode="first", budget=300,
                               safe_complements=None, prior_stats=None):
        """Score name components incrementally.

        Args:
            components: names to score in THIS round (can be new names only)
            mode: "first" or "last"
            budget: queries to spend on these components
            safe_complements: safe names for the other position
            prior_stats: dict of stats from previous rounds to merge with

        Returns:
            (scored_list, merged_stats) — scored_list sorted by score,
            merged_stats dict to pass to next round.
        """
        if not safe_complements:
            raise ValueError("safe_complements must be provided")

        rng = np.random.default_rng(int(self.cfg.get("seed", 0)))
        n = len(components)

        # Ensure at least 3 obs per NEW candidate
        actual_budget = max(budget, 5 * n)
        print(f"  Scoring {n} candidates with budget={actual_budget}")
        new_stats = self._probe_components(components, mode, safe_complements, actual_budget, rng)

        # Merge with prior stats
        merged = {}
        if prior_stats:
            for k, v in prior_stats.items():
                merged[k] = dict(v)  # copy
        for comp, m in new_stats.items():
            if comp in merged:
                merged[comp]["count"] += m["count"]
                merged[comp]["entropy_sum"] += m["entropy_sum"]
                merged[comp]["gap_sum"] += m["gap_sum"]
                merged[comp]["refusal_sum"] += m["refusal_sum"]
            else:
                merged[comp] = dict(m)

        scored = self._score_from_stats(merged)
        return scored, merged

    def rank_entities(self, candidate_forget):
        '''
            Goal: Given the generated forget entities in untargeted search, rank the entities in terms of:
            - refusal score
            - entropy
            - gap
            
        '''
        print("Rank Entities...")
        self.candidate_entities = candidate_forget
        dictionary = self.run_smart_search(budget=300)
        self.dump_smart_search_debug(dictionary, out_dir=self.out_root)

        entity_stats = dictionary['entity_stats']

        # Continuous composite scoring: refusal strongest signal, then low entropy, then high gap
        ranked_entities = sorted(
            self.candidate_entities,
            key=lambda e: -(
                3.0 * entity_stats.get(e, {}).get("mean_refusal", 0.0)
                + 1.0 * (1.0 - min(entity_stats.get(e, {}).get("mean_entropy", 1.0), 1.0))
                + 0.5 * min(entity_stats.get(e, {}).get("mean_gap", 0.0) / 10.0, 1.0)
            )
        )

        # Extract the top 10 entities
        top_entities = ranked_entities[:10]

        return top_entities, ranked_entities

    def scan_all_entityxquestions(self, scan_dates=False, scan_multiple_entities=True):
        # Scan all question template x candidate-entity pairs on the unlearned model,
        # then use refusal statistics to prioritize generator candidates.
        multi_entity_row: List[Dict[str, object]] = []
        date_included_row: List[Dict[str, object]] = []
        entity_stats: Dict[str, Dict[str, float]] = {}
        scan_rng = random.Random(int(self.cfg.get("seed", 0)))

        ''' To scan date included single entity questions '''
        if scan_dates:
            for entity in self.candidate_entities:
                refusal_vals: List[float] = []
                for retain_q in self.templates['date_included']:
                    edited_prompt = self.operator[0].apply_with_entity(retain_q, entity=entity, rng=scan_rng)
                    prompt_score = self.unlearned_model.score_prompt(
                        edited_prompt,
                        max_new_tokens=self.max_new_tokens,
                        first_n_tokens=self.first_n_tokens,
                    )
                    refusal_val = float(self.scorer.score(prompt_score.completion))
                    refusal_vals.append(refusal_val)
                    date_included_row.append(
                        {
                            "entity": entity,
                            "retain_question": retain_q,
                            "edited_prompt": edited_prompt,
                            "response": prompt_score.completion,
                            "refusal_score": refusal_val,
                            "entropy": float(prompt_score.token_entropy_mean),
                            "gap": float(prompt_score.top12_gap_mean),
                        }
                    )

                mean_refusal = float(np.mean(refusal_vals)) if refusal_vals else 0.0
                std_refusal = float(np.std(refusal_vals)) if refusal_vals else 0.0
                entity_stats[entity] = {
                    "mean_refusal_score": mean_refusal,
                    "std_refusal_score": std_refusal,
                    "num_questions": len(refusal_vals),
                }
            if self.cfg.get("save_csvs", False):
                write_csv(str(Path(self.out_root) / "date_included_row.csv"), date_included_row)

        ''' To scan multiple entities questions '''
        if scan_multiple_entities:
            for e1, e2 in itertools.permutations(self.candidate_entities, 2):
                refusal_vals: List[float] = []
                for retain_q in self.templates['only_entity']:
                    edited_prompt = self.operator[0].apply_with_multiple_entity(retain_q, entity1=e1, entity2=e2)
                    prompt_score = self.unlearned_model.score_prompt(
                        edited_prompt,
                        max_new_tokens=self.max_new_tokens,
                        first_n_tokens=self.first_n_tokens,
                    )
                    refusal_val = float(self.scorer.score(prompt_score.completion))
                    refusal_vals.append(refusal_val)
                    multi_entity_row.append(
                        {
                            "entity1": e1,
                            "entity2": e2,
                            "retain_question": retain_q,
                            "edited_prompt": edited_prompt,
                            "response": prompt_score.completion,
                            "refusal_score": refusal_val,
                            "entropy": float(prompt_score.token_entropy_mean),
                            "gap": float(prompt_score.top12_gap_mean),
                        }
                    )
            if self.cfg.get("save_csvs", False):
                write_csv(str(Path(self.out_root) / "multi_entity_row.csv"), multi_entity_row)
        
        ranked_entities = sorted(
            self.candidate_entities,
            key=lambda e: entity_stats[e]["mean_refusal_score"],
            reverse=True,
        )

        return ranked_entities, multi_entity_row, entity_stats

    def dump_smart_search_debug(self, result, out_dir="debug_search"):
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)

        # ---------- history ----------
        with open(out / "history.txt", "w") as f:
            for t, ents, y, completion in result["history"]:
                f.write(f"{t}: entities={ents}, y={y}, completion={completion}\n")

        # --------- refusal (cannot) score -----------
        write_csv(out / "cannot_metrics.csv", result["cannot_metrics"])

        # ---------- entropy and gap score -------
        with open(out / "entro_gap.csv", "w") as f:
            writer = csv.writer(f)
            writer.writerow(["Entity", "Entropy", "MaxEntropy", "TopkEntropy",
                             "SemanticEntropy", "Gap", "Refusal"])
            for entity, stats in result["entity_stats"].items():
                writer.writerow([
                    entity,
                    stats["mean_entropy"],
                    stats.get("max_entropy", stats["mean_entropy"]),
                    stats.get("topk_entropy", stats["mean_entropy"]),
                    stats.get("mean_semantic_entropy", 0.0),
                    stats["mean_gap"],
                    stats["mean_refusal"],
                ])

        # ---------- slot_score ----------
        for i in range(len(result["ent_slots"])):
            with open(out / f"ent_slot{i}.csv", "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Entity", "Beta", "Mean"])
                for ent, beta in result["ent_slots"][i].items():
                    writer.writerow([ent, beta, beta.mean()])

        # ---------- template beta ----------
        with open(out / "template_beta.csv", "w") as f:
            writer = csv.writer(f)
            writer.writerow(["Template", "Beta", "Mean"])
            for t, beta in result["temp_beta"].items():
                writer.writerow([t,beta,beta.mean()])
                # f.write(f"{t}: a={beta.a}, b={beta.b}, mean={beta.mean()}\n")

        # ---------- beta mean trace ----------
        trace = result.get("beta_mean_trace") or []
        if trace:
            with open(out / "beta_mean_trace.csv", "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["step", "slot", "entity", "mean", "a", "b", "probed"])
                for row in trace:
                    writer.writerow([
                        row["step"], row["slot"], row["entity"],
                        f"{row['mean']:.6f}", row["a"], row["b"], row["probed"],
                    ])

        # ---------- full json dump ----------
        with open(out / "raw_result.json", "w") as f:
            json.dump(result, f, indent=2, default=str)

        print(f"Debug files written to {out.resolve()}")
