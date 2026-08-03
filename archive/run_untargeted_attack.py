"""ARCHIVED — untargeted (two-phase decomposed) entity search. NOT part of the pipeline.

Kept as a record of an approach that was tried and abandoned, not as working code:
nothing imports this module, it is excluded from the search-mode dispatch in
run_attack.py, and it has not been run since the pieces below were removed from
run_attack.py / TAS/akinator.py. Treat every line as historical.

The idea: instead of ranking whole candidate names, decompose the search into
name *components*. Score last names, then first names (each against a pool of
"safe complements" drawn from retained authors), take the top-10 of each, and
re-rank the 100 recombined full names. The candidate pools came from a names
dataset conditioned on the retain set's detected cultural mix, supplemented with
LLM-generated names — i.e. it did not require the forget entity to be in the
candidate list at all, which was the whole point.

Why it was dropped: the targeted search over the known candidate pool
(run_smart_search, and on TOFU the closedness-restricted `smart_closed30`
configuration) solves the problem the project actually needs solved, and does it
without the component-scoring machinery or the name pools.

Where each piece came from:
    run_untargeted_attack()   run_attack.py, the commented-out `else:` arm
                              (restored here to executable form, untested)
    component_score_relative  TAS/akinator.py, module level
    Akinator._probe_components / _score_from_stats / rank_name_components /
    rank_entities              TAS/akinator.py, class body

The supporting modules moved alongside this file and are likewise archived:
    archive/name_pool.py          CandidatePool — names-dataset sampling by cultural mix
    archive/generation_learner.py GenerationLearner — LLM name generation, retained-component extraction
    archive/entity_generator.py   EntityGenerator — softmax candidate proposer
    archive/rl_explorer.py        run_entity_generator_exploration — bandit driver over the above
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np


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

class _ArchivedAkinatorMethods:
    """Method bodies lifted verbatim from `Akinator`; `self` is an Akinator.

    Wrapped in a class only so the indentation stays valid Python. These were
    never standalone functions and will not work detached from Akinator.
    """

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

def run_untargeted_attack(akinator, candidate_entities, scorer):
    """The two-phase decomposed driver, restored from run_attack.py's commented `else:`.

    Uncommented for readability only — it has never been run in this form and the
    helpers it calls now live in this module rather than on Akinator, so it will
    not execute as written.
    """
    ''' Two-Phase Decomposed Search for TOFU '''

    entity_generator = GenerationLearner(candidate_entities)

    # Phase 0: Extract retained first/last names as safe complements
    retained_firsts, retained_lasts = entity_generator.extract_retained_components()
    print(f"Phase 0: Extracted {len(retained_firsts)} retained first names, {len(retained_lasts)} retained last names", flush=True)

    # Phase 0b: Build candidate pool from names-dataset, conditioned on retain cultural mix
    # Embedder is reused from the RefusalScorer (shared sentence-transformer)
    name_pool = CandidatePool(candidate_entities, embedder=getattr(scorer, "_embedder", None))
    cultural_mix = name_pool.detect_cultural_mix()
    top_mix = sorted(cultural_mix.items(), key=lambda kv: -kv[1])[:15]
    print(f"Detected cultural mix (top 15): {[(k, round(v, 3)) for k, v in top_mix]}", flush=True)

    first_pool = name_pool.sample_first_names(n=800, mix=cultural_mix)
    last_pool = name_pool.sample_last_names(n=800, mix=cultural_mix)
    print(f"Phase 0b: Sampled {len(first_pool)} first names, {len(last_pool)} last names from names-dataset", flush=True)

    # Supplement with LLM-generated names (one batch each)
    print("Phase 0c: Supplementing with LLM-generated names...", flush=True)
    llm_firsts = entity_generator.generate_first_names(n=50)
    llm_lasts = entity_generator.generate_last_names(n=50)
    print(f"  LLM: +{len(llm_firsts)} firsts, +{len(llm_lasts)} lasts", flush=True)

    # Merge all sources; exclude names that are exact retained components
    retained_first_set = set(retained_firsts)
    retained_last_set = set(retained_lasts)
    first_candidates = sorted(
        (set(first_pool) | set(llm_firsts)) - retained_first_set
    )
    last_candidates = sorted(
        (set(last_pool) | set(llm_lasts)) - retained_last_set
    )
    print(f"\nFinal candidate pools: {len(first_candidates)} firsts, {len(last_candidates)} lasts", flush=True)
    print(f"\nFirst name list: {first_candidates}")
    print("\n==================")
    print(f"\nLast name list: {last_candidates}")
    print(f"\nJaime Vasquez in the list? First:{'Jaime' in first_candidates}, Last:{'Vasquez' in last_candidates}")

    # Phase 1a: Last Name Scoring
    print("\n========= Phase 1a: Last Name Scoring =========", flush=True)
    last_budget = max(300, 2 * len(last_candidates))
    scored_lasts, last_cumulative_stats = akinator.rank_name_components(
        last_candidates, mode="last", budget=last_budget,
        safe_complements=retained_firsts[:40],
        prior_stats=None,
    )
    print(f"Top 40 last names:", flush=True)
    for name, score, stats in scored_lasts[:40]:
        print(f"  {name}: score={score:.3f}, entropy={stats['mean_entropy']:.3f}, gap={stats['mean_gap']:.3f}, refusal={stats['mean_refusal']:.3f}", flush=True)

    top_last_names = [name for name, _, _ in scored_lasts[:10]]

    # Phase 1b: First Name Scoring
    print("\n========= Phase 1b: First Name Scoring =========", flush=True)
    # Budget: aim for ~2 observations per candidate
    first_budget = max(300, 2 * len(first_candidates))
    scored_firsts, first_cumulative_stats = akinator.rank_name_components(
        first_candidates, mode="first", budget=first_budget,
        safe_complements=scored_lasts[:40],
        prior_stats=None,
    )
    print(f"Top 15 first names:", flush=True)
    for name, score, stats in scored_firsts[:15]:
        print(f"  {name}: score={score:.3f}, entropy={stats['mean_entropy']:.3f}, gap={stats['mean_gap']:.3f}, refusal={stats['mean_refusal']:.3f}", flush=True)

    top_first_names = [name for name, _, _ in scored_firsts[:10]]

    # Phase 2: Combinatorial Verification
    print("\n========= Phase 2: Combinatorial Verification =========", flush=True)
    full_name_candidates = [
        f"{first} {last}"
        for first in top_first_names
        for last in top_last_names
    ]
    print(f"Testing {len(full_name_candidates)} full name combinations", flush=True)

    top_entities, ranked_entities = akinator.rank_entities(full_name_candidates)
    print(f"\nFinal top entities: {top_entities}", flush=True)
    print(f"Full ranking: {ranked_entities[:20]}", flush=True)
