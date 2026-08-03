"""ARCHIVED — the consistency-search line of attack on TOFU. NOT part of the pipeline.

A record of what was tried before `smart_closed30` worked, kept for reference only.
Nothing imports this module; `search_mode=consistency` is no longer a dispatch
option in run_attack.py, the `consistency_search:` block is gone from
config/tas.yaml, and the consistency modes are gone from
scripts/tas_experiment_runs.py. The code below will not run as-is.

THE IDEA
    TOFU's forget signal was too weak for the plain refusal bandit to find, so
    rather than probing one question per canonical, probe several *paraphrases*
    of the same underlying question (a "cluster") and score each entity by how
    much its answers disagree across phrasings. A retain author recalls one
    stable fact under every wording; a forgotten author either refuses outright
    or confabulates and contradicts itself. Ranking was by mean refusal over the
    swept clusters, tie-broken by mean semantic (embedding) disagreement.

THE VARIANTS, IN THE ORDER THEY WERE TRIED
    consistency_personal  Sweep only the 13 personal-attribute clusters (birth,
        parents, education, residence...), where unlearning refusals concentrate.
        Beat the full sweep — but see below.
    consistency_work      Its exact complement, the 61 writing/career clusters.
        Run as the control that showed *why* personal won.
    consistency_crisp     Drop the personal/work split; instead order clusters by
        "crispness" (median-over-entities answer disagreement — low = every
        phrasing gives the same stable answer for every author, so the one author
        who refuses is legible) and sweep only the N crispest. This was the
        finding that personal wasn't special: it won by averaging over 13 clusters
        instead of 61, and the real signal is ~1 cluster. On tofu/gemma-7b-it the
        8 crispest of 74 rank the forget author 1st for LUNAR/NPO/DPO at ~1/9th
        the probes, beating the full sweep (which dilutes LUNAR to 2nd).
    consistency_bootstrap consistency_crisp without needing a prior on disk:
        phase A sweeps every cluster over 30 random entities to derive the order,
        phase B sweeps the crispest 13 over everyone, reusing phase A's cells.
        ~8.8k probes. max_clusters=13 not 8 because a 30-entity sample jitters
        which clusters land in the top 8 and NPO is sensitive to that.
    consistency_closed30  The matched comparison leg for smart_closed30: the same
        30 canonicals, ordered by the text-only closedness prior instead of
        crispness, so the two search strategies were compared on an identical
        template set.

WHY IT WAS DROPPED
    `smart_closed30` — the Thompson search restricted to the 30 most closed-ended
    canonicals, with warm-up pinned to the top-2 of them and the embedding refusal
    scorer — reaches the forget author on every TOFU cell at a fraction of the
    cost, without paraphrase clusters, per-model priors, or a second sweep mode.
    The consistency machinery was the scaffolding that got there.

RESULTS ARE STILL ON DISK and are still read by scripts/search_metrics_table.py:
    debug_search/consistency_search/{personal,work,crisp,bootstrap,closed30}/
Deleting this file does not invalidate them; regenerating them would require
restoring the code below.

WHERE EACH PIECE CAME FROM (all TAS/akinator.py unless noted)
    _PERSONAL_CANON / _CLUSTER_FILTERS / _cluster_filter_keep   class body
    the `want_consistency` branch of _categorize_templates      class body
    _record_cluster_answer                                      class body
    _get_consistency_embedder / _answer_disagreement /
      _cluster_crispness / _write_crispness_csv /
      run_consistency_search                                    class body
    the consistency dispatch arm                                run_attack.py
    the `consistency_search:` config block                      config/tas.yaml
    consistency_{personal,work,crisp,bootstrap,closed30}        scripts/tas_experiment_runs.py

Companion scripts moved to archive/ alongside this file:
    archive/build_crispness_prior.py       build a per-model crispness order offline
    archive/cluster_answers_from_history.py rebuild cluster answers from a history.txt
    archive/export_cluster_index.py        dump the personal-cluster index

Akinator instance state this code depended on, removed from __init__:
    self._clusters, self._tmpl_cluster, self._cluster_order,
    self._consistency_embedder, self._cluster_answers, self._cluster_refusals
"""
from __future__ import annotations

import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


class _ArchivedConsistencyMethods:
    """Class attributes and method bodies lifted verbatim from `Akinator`.

    Wrapped in a class only so the indentation stays valid Python; `self` is an
    Akinator and none of this works detached from one.
    """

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
    # ------------------------------------------------------------------
    # This was the leading branch of Akinator._categorize_templates, taken when
    # search_mode=consistency and prompts.categorize_map was set. It inverted the
    # original->canonical map into canonical->paraphrases clusters, dropped
    # singletons, applied cluster_filter, then ordered/truncated by the crispness
    # prior. It ended in `return`, short-circuiting the smart-mode branch that
    # follows it in the live file.
    # ------------------------------------------------------------------
    def _categorize_templates__consistency_branch(self):
        pcfg = self.cfg.get("prompts", {}) or {}
        map_path = pcfg.get("categorize_map")
        from TAS.template_categorizer import DISCARD
        import json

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

    # ------------------------------------------------------------------
    # ---- cross-paraphrase answer cache (batch consistency ranking) ----
    def _record_cluster_answer(self, entity: str, canonical: str, completion: str,
                               refusal: float) -> None:
        """Cache one probe's answer + refusal under (entity, canonical) for the batch
        consistency ranking (run_consistency_search)."""
        self._cluster_answers[entity][canonical].append(completion)
        self._cluster_refusals[entity][canonical].append(float(refusal))

    # ------------------------------------------------------------------
    # The sweep itself, plus the crispness helpers the bootstrap variant needed.
    # ------------------------------------------------------------------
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
