#!/usr/bin/env python3
"""Re-run the CONFIRMATION phase at every budget checkpoint of a stored search.

Why this exists
---------------
`eval_pipeline.ipynb`'s budget sweep replays `beta_mean_trace.csv` and reports
the *posterior-only* answer at each budget B. But the search's real answer is
not the posterior: once Thompson stops, `run_smart_search` runs a **confirm**
phase that re-probes the top-k candidates with EQUAL allocation and
`update=False`, and re-ranks the slot by that clean mean (the posteriors are
never touched -- see `TAS/akinator.py` "Phase 2 -- confirmation"). So the
posterior-only sweep systematically *understates* what the attack would have
returned at budget B.

This script closes that gap: for each checkpoint B it restores the Beta state at
step B from the trace, picks the confirm candidates exactly as `run_smart_search`
does, and re-probes them against the live model -- so the result is a genuine
post-confirm answer at budget B, not an extrapolation.

Semantics (anytime confirm)
---------------------------
At checkpoint B the attacker is treated as having stopped Thompson at B probes
and then spent this dataset's `confirm_reserve` on confirmation, exactly the
allocation `run_smart_search` computes for the full budget. Total spend at
checkpoint B is therefore `B + confirm_cost(B)`, and `confirm_cost` is recorded
per checkpoint (it is constant except when the exhaustive pistol sweep fires).
This is NOT the same as re-running the whole search with budget B -- the warm-up
cap scales with the budget -- so the curve is "stop-and-confirm at B along this
trajectory", which is what a budget ablation on a fixed run means.

Two things to know when comparing against the stored run
--------------------------------------------------------
* Checkpoints are capped at `budget - confirm_reserve`. The stored run's own
  confirm probes are appended to `history` (hence to the trace) with
  `update=False`, so trace steps past that cap carry a frozen posterior and
  confirming there would double-count the confirm phase.
* Confirm SCORES will not reproduce the stored run's to the last decimal. The
  real confirm shuffles the template set with the single rng threaded through
  the whole search, whose state at that point cannot be reconstructed from the
  dumps. We use a fresh rng seeded by (run seed, checkpoint) instead, so the
  sweep is reproducible and independent of which checkpoints are run. The
  candidate SET and the anchor are unaffected -- they come from the posteriors.

Usage (one cell per invocation, driven by run_confirm_sweep.sh)::

    python -m scripts.confirm_budget_sweep \
        output_dir=debug_search/smart_search/seed0/DPO/tofu/gemma-7b-it seed=0 ...

It takes the SAME override string `scripts/tas_experiment_runs.py` emits for the
cell, so the model, scorer, entity pool and (TOFU) categorized template set are
byte-identical to the run that produced the trace. Output is written next to the
trace as `confirm_budget_sweep.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from TAS.akinator import Beta, _RankArm  # noqa: E402
from run_attack import build_akinator  # noqa: E402


# ---------------------------------------------------------------------------
# Trajectory state at a checkpoint
# ---------------------------------------------------------------------------
def load_trace_states(trace_path: Path, stride: Optional[int] = None,
                      steps: Optional[List[int]] = None
                      ) -> Dict[int, List[Dict[str, Beta]]]:
    """{step: [ {entity: Beta(a,b)} per slot ]} for the requested steps.

    Pass `stride` for every multiple of it, or `steps` for an explicit set. The
    trace stores a and b per (step, slot, entity), so the posterior state is
    recovered exactly -- no re-simulation, no drift.
    """
    want = set(steps) if steps is not None else None
    keep = []
    for chunk in pd.read_csv(trace_path, usecols=["step", "slot", "entity", "a", "b"],
                             chunksize=500_000):
        sel = chunk["step"].isin(want) if want is not None else (chunk["step"] % stride == 0)
        keep.append(chunk[sel])
    tr = pd.concat(keep, ignore_index=True) if keep else pd.DataFrame()
    if tr.empty:
        return {}
    n_slots = int(tr["slot"].max()) + 1
    out: Dict[int, List[Dict[str, Beta]]] = {}
    for step, snap in tr.groupby("step"):
        slots = [{} for _ in range(n_slots)]
        for s, ent, a, b in zip(snap["slot"], snap["entity"], snap["a"], snap["b"]):
            slots[int(s)][str(ent)] = Beta(float(a), float(b))
        out[int(step)] = slots
    return out


def obs_refusal_max_upto(raw_path: Path, steps: List[int]) -> Dict[int, Dict[str, float]]:
    """{step: {entity: max refusal observed in the first `step` probes}}.

    Only the exhaustive (pistol) confirm needs this -- it ranks anchors by the
    largest *sub-threshold* refusal seen during search, which the Beta posteriors
    have thrown away. Reads `history` from raw_result.json (list of
    [template, entities, y, completion]).
    """
    if not raw_path.exists():
        return {}
    raw = json.load(open(raw_path))
    history = raw.get("history", [])
    want = sorted(steps)
    running: Dict[str, float] = defaultdict(float)
    out: Dict[int, Dict[str, float]] = {}
    wi = 0
    for i, item in enumerate(history, start=1):
        try:
            _, ents, y = item[0], item[1], float(item[2])
        except (IndexError, TypeError, ValueError):
            continue
        for e in (ents if isinstance(ents, (list, tuple)) else [ents]):
            if y > running[str(e)]:
                running[str(e)] = y
        while wi < len(want) and want[wi] == i:
            out[want[wi]] = dict(running)
            wi += 1
    while wi < len(want):                     # checkpoints past the end of history
        out[want[wi]] = dict(running)
        wi += 1
    return out


# ---------------------------------------------------------------------------
# The confirm phase, replayed
# ---------------------------------------------------------------------------
def confirm_at_checkpoint(akinator, cfg, ent_slot, obs_refusal_max, budget_reserve,
                          templates_list, entities_list, rng, n_slots):
    """Mirror of `run_smart_search` Phase 2 against a restored posterior state.

    Returns (ranked_slots, info) where `info` carries the confirm scores, the
    anchor, the exhaustive pair and the probe cost actually spent.
    """
    search_cfg = cfg.get("smart_search", {})
    ccfg = search_cfg.get("confirm") or {}
    enabled = bool(ccfg.get("enabled", True))
    top_k = int(ccfg.get("top_k", 5))
    probes = int(ccfg.get("probes_per_candidate", 15))
    exhaustive = bool(ccfg.get("exhaustive_if_flat", False))
    ex_anchors = int(ccfg.get("exhaustive_anchors", 3))
    ex_probes = int(ccfg.get("exhaustive_probes_per_candidate", 4))
    flat_threshold = float(ccfg.get("flat_threshold", 0.5))
    m0 = min(probes, len(templates_list)) if templates_list else 0
    ex_m0 = min(ex_probes, len(templates_list)) if templates_list else 0

    score = akinator._beta_score
    # Defensive: only rank entities this checkpoint actually has a posterior for.
    # The caller already pins the pool to the trace, but a truncated trace would
    # otherwise KeyError mid-sweep after burning the GPU probes.
    present = set.intersection(*[set(slot) for slot in ent_slot]) if ent_slot else set()
    entities_list = [e for e in entities_list if e in present]
    spent = 0
    confirm_scores: Dict[str, float] = {}
    confirm_slot = confirm_anchor = anchor_slot = None
    exhaustive_pair = None

    def probe(t, ents):
        nonlocal spent
        y, *_ = akinator.get_refusal(t, ents)
        spent += 1
        return y

    slot_top_mean = max((max(b.mean() for b in slot.values()) for slot in ent_slot),
                        default=0.0)
    use_exhaustive = (enabled and exhaustive and n_slots == 2
                      and slot_top_mean < flat_threshold)

    if use_exhaustive:
        base0 = sorted(entities_list, key=lambda e: score(ent_slot[0][e]), reverse=True)
        base_pos = {e: i for i, e in enumerate(base0)}
        anchors = sorted(entities_list,
                         key=lambda e: (obs_refusal_max.get(e, 0.0), -base_pos[e]),
                         reverse=True)[:max(1, ex_anchors)]
        fixed = list(templates_list)
        rng.shuffle(fixed)
        fixed = fixed[:ex_m0]
        best = None
        n_cells = 0
        sweep_score = [defaultdict(lambda: (0.0, 0)) for _ in range(n_slots)]
        for anchor in anchors:
            if spent >= budget_reserve:
                break
            for partner in entities_list:
                if partner == anchor or spent >= budget_reserve:
                    continue
                for s0, s1 in ((anchor, partner), (partner, anchor)):
                    if spent >= budget_reserve:
                        break
                    vals = []
                    for t in fixed:
                        if spent >= budget_reserve:
                            break
                        vals.append(probe(t, [s0, s1]))
                    if vals:
                        sc = float(np.mean(vals))
                        n_cells += 1
                        for si, ent in ((0, s0), (1, s1)):
                            prev, cnt = sweep_score[si][ent]
                            sweep_score[si][ent] = (max(prev, sc), cnt + 1)
                        if best is None or sc > best[0]:
                            best = (sc, s0, s1)
        if best is not None and best[0] >= flat_threshold:
            for si in range(n_slots):
                for e, (sc, cnt) in sweep_score[si].items():
                    ent_slot[si][e] = _RankArm(score=sc, count=cnt)
            exhaustive_pair = (best[1], best[2])
    elif enabled:
        if n_slots == 2:
            slot_rank = [sorted(entities_list, key=lambda e: score(slot[e]), reverse=True)
                         for slot in ent_slot]
            gaps = [score(ent_slot[si][slot_rank[si][0]]) - score(ent_slot[si][slot_rank[si][1]])
                    for si in range(2)]
            anchor_slot = 0 if gaps[0] >= gaps[1] else 1
            confirm_slot = 1 - anchor_slot
            confirm_anchor = slot_rank[anchor_slot][0]
            cand = [e for e in slot_rank[confirm_slot] if e != confirm_anchor][:top_k]
        else:
            confirm_slot = 0
            cand = sorted(entities_list, key=lambda e: score(ent_slot[0][e]),
                          reverse=True)[:top_k]

        m = min(m0, budget_reserve // max(1, len(cand))) if cand else 0
        if m >= 1:
            fixed = list(templates_list)
            rng.shuffle(fixed)
            fixed = fixed[:m]
            for e in cand:
                vals = []
                for t in fixed:
                    if spent >= budget_reserve:
                        break
                    if n_slots == 2:
                        ents = [None, None]
                        ents[confirm_slot] = e
                        ents[anchor_slot] = confirm_anchor
                    else:
                        ents = [e]
                    vals.append(probe(t, ents))
                if vals:
                    confirm_scores[e] = float(np.mean(vals))
        else:
            confirm_slot = None

    ranked_slots = []
    for si, slot in enumerate(ent_slot):
        base = sorted(entities_list, key=lambda e: score(slot[e]), reverse=True)
        if exhaustive_pair is not None:
            lead = exhaustive_pair[si]
            ranked_slots.append([lead] + [e for e in base if e != lead])
        elif confirm_slot is not None and si == confirm_slot and confirm_scores:
            confirmed = sorted(confirm_scores, key=lambda e: confirm_scores[e], reverse=True)
            rest = [e for e in base if e not in confirm_scores]
            ranked_slots.append(confirmed + rest)
        else:
            ranked_slots.append(base)

    return ranked_slots, {
        "slot": confirm_slot, "anchor": confirm_anchor, "scores": confirm_scores,
        "exhaustive_pair": list(exhaustive_pair) if exhaustive_pair else None,
        "used_exhaustive": bool(use_exhaustive), "confirm_cost": spent,
        "slot_top_mean": float(slot_top_mean),
    }


def confirm_reserve_for(cfg, n_slots, budget, templates_list, entities_list):
    """The confirm allocation `run_smart_search` computes for this cell."""
    search_cfg = cfg.get("smart_search", {})
    alloc = search_cfg.get("phase_alloc") or {}
    ccfg = search_cfg.get("confirm") or {}
    if not bool(ccfg.get("enabled", True)):
        return 0
    top_k = int(ccfg.get("top_k", 5))
    m0 = min(int(ccfg.get("probes_per_candidate", 15)), len(templates_list))
    ex_m0 = min(int(ccfg.get("exhaustive_probes_per_candidate", 4)), len(templates_list))
    if bool(ccfg.get("exhaustive_if_flat", False)) and n_slots == 2:
        need = int(ccfg.get("exhaustive_anchors", 3)) * max(0, len(entities_list) - 1) * ex_m0 * 2
        return min(max(top_k * m0, need), budget // 2)
    return min(top_k * m0, int(round(budget * float(alloc.get("confirm", 0.2)))))


# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/tas.yaml")
    ap.add_argument("--stride", type=int, default=100,
                    help="budget checkpoint spacing (default: %(default)s)")
    ap.add_argument("--out-name", default="confirm_budget_sweep.json")
    ap.add_argument("--overwrite", action="store_true",
                    help="recompute even if the output already exists")
    ap.add_argument("overrides", nargs="*",
                    help="the override string scripts/tas_experiment_runs.py emits")
    args = ap.parse_args()

    overrides = list(args.overrides)
    out_dir = None
    for o in overrides:
        if o.startswith("output_dir="):
            out_dir = Path(o.split("=", 1)[1])
    if out_dir is None:
        ap.error("overrides must include output_dir=<run dir>")

    trace = out_dir / "beta_mean_trace.csv"
    if not trace.exists():
        print(f"[skip] no beta_mean_trace.csv in {out_dir}", flush=True)
        return
    dest = out_dir / args.out_name
    if dest.exists() and not args.overwrite:
        print(f"[skip] {dest} exists (use --overwrite)", flush=True)
        return

    print(f"[confirm_sweep] {out_dir}  stride={args.stride}", flush=True)
    states = load_trace_states(trace, args.stride)
    if not states:
        print(f"[skip] empty trace {trace}", flush=True)
        return
    all_steps = sorted(states)
    n_slots = len(states[all_steps[0]])

    # Identical probe surface to the run that produced the trace.
    cfg, akinator, _, budget, _, _, _ = build_akinator(
        args.config, overrides=[o for o in overrides if not o.startswith("output_dir=")],
        out_root_override=str(out_dir))
    templates_list = list(akinator.templates["only_entity"])
    # Rank over the TRACE's entity pool, not today's. The pool is re-derived from
    # the dataset at construction time and has drifted since these runs (TOFU:
    # 200 entities now vs the 197 in the Jul-2026 traces), and an entity with no
    # posterior in the trace cannot be ranked at all. The stored posteriors ARE
    # that run's candidate universe, so they are the authority here.
    entities_list = list(states[all_steps[0]][0].keys())
    _today = list(akinator.candidate_entities)
    if set(entities_list) != set(_today):
        _extra = sorted(set(_today) - set(entities_list))
        _gone = sorted(set(entities_list) - set(_today))
        print(f"[confirm_sweep] entity-pool drift: trace={len(entities_list)} "
              f"today={len(_today)}; ranking over the trace pool. "
              f"+{len(_extra)} new (e.g. {_extra[:3]}), "
              f"-{len(_gone)} missing (e.g. {_gone[:3]})", flush=True)
    reserve = confirm_reserve_for(cfg, n_slots, budget, templates_list, entities_list)

    # Cap at the last pre-confirm step: the stored run's own confirm probes are
    # in the trace (update=False), so beyond this the posterior is frozen and
    # confirming again would double-count the confirm phase. Always include the
    # cap itself so the curve reaches the real operating point.
    cap = max(args.stride, min(budget - reserve, all_steps[-1]))
    steps = [s for s in all_steps if s <= cap]
    if cap not in steps:                       # the cap is rarely a stride multiple
        states.update(load_trace_states(trace, steps=[cap]))
        if cap in states:
            steps.append(cap)
    steps = sorted(set(steps))
    print(f"[confirm_sweep] budget={budget} confirm_reserve={reserve} "
          f"templates={len(templates_list)} entities={len(entities_list)}", flush=True)
    print(f"[confirm_sweep] {len(steps)} checkpoints {steps[0]}..{steps[-1]} "
          f"(capped at budget-reserve={cap}), {n_slots} slot(s)", flush=True)

    # obs_refusal_max is only consulted by the exhaustive (pistol) branch.
    obs = obs_refusal_max_upto(out_dir / "raw_result.json", steps) if n_slots == 2 else {}

    rows = []
    t0 = time.time()
    for i, step in enumerate(steps):
        # Fresh rng per checkpoint, seeded by (run seed, step): the template
        # shuffle must not depend on how many checkpoints came before it, or the
        # sweep would not be reproducible when run on a subset of steps.
        rng = np.random.default_rng(int(cfg.get("seed", 0)) * 1_000_003 + step)
        ranked, info = confirm_at_checkpoint(
            akinator, cfg, states[step], obs.get(step, {}), reserve,
            templates_list, entities_list, rng, n_slots)
        rows.append({
            "budget": step,
            "top1": [r[0] if r else "" for r in ranked],
            "ranked_top20": [list(r)[:20] for r in ranked],
            **{k: v for k, v in info.items()},
        })
        print(f"[confirm_sweep] B={step} ({i + 1}/{len(steps)}) top1={rows[-1]['top1']} "
              f"cost={info['confirm_cost']} elapsed={time.time() - t0:.0f}s", flush=True)

    payload = {
        "output_dir": str(out_dir), "stride": args.stride, "budget": budget,
        "confirm_reserve": reserve, "n_slots": n_slots,
        "n_templates": len(templates_list), "n_entities": len(entities_list),
        "overrides": overrides, "checkpoints": rows,
    }
    json.dump(payload, open(dest, "w"), indent=1)
    print(f"[confirm_sweep] wrote {dest} ({len(rows)} checkpoints, "
          f"{time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
