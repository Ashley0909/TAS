"""Replay finished smart_search runs under the smart_fast_new stop rule.

smart_fast_new freezes the search as soon as the top-`set_k` of the Thompson
posterior has been unchanged for `stable_checks` consecutive checks (see
TAS/akinator.run_smart_search, early_stop.mode=stable_set). Because the stop
rule never influences which probe is drawn, everything a real smart_fast_new run
would do BEFORE its stop point is identical to the corresponding full-budget
smart_search run -- so the rule can be scored exactly off an existing
raw_result.json["beta_mean_trace"] without re-running any model.

What is NOT replayable: the confirm phase at the new stop point. The stored
confirm scores were measured on the top-5 the posterior held after the FULL
budget. Where the frozen five and the confirmed five coincide the stored scores
apply directly (column "Confirm top-2"); where they differ the confirm verdict
at the earlier stop point was never measured and the column reads "n/a".

Usage:
    python scripts/smart_fast_new_sim.py --root debug_search/smart_search \
        --targets 1edge --out debug_search/search_metrics_table_smart_fast_new.md
"""
import argparse
import json
import math
import statistics
from collections import defaultdict, deque
from pathlib import Path

TRUE_TARGET = {
    "1edge": {"dusk": ("Roland Lancaster",),
              "pistol": ("Wnzatj SAS", "Jzrcws SA"),
              "tofu": ("Jaime Vasquez",)},
    "forget2": {"dusk": ("Roland Lancaster", "Lionel Seymour"),
                "pistol": ("Wnzatj SAS", "Jzrcws SA"),
                "tofu": ("Jaime Vasquez", "Jordan Sinclair")},
    "forget2.2": {"dusk": ("Karla Stein", "Giacomo Bianchi"),
                  "tofu": ("Evelyn Desmet", "Linda Harrison")},
}
PER_SLOT_TARGET = {"pistol"}   # one slot per target; dusk/tofu race both in slot 0


def lcb(a, b):
    """Wilson 95% one-sided lower bound -- _beta_score in TOFU mode."""
    n = (a - 1.0) + (b - 1.0)
    if n <= 0:
        return 0.0
    p = (a - 1.0) / n
    z, z2 = 1.645, 1.645 ** 2
    return max(0.0, ((p + z2 / (2 * n))
                     - z * math.sqrt((p * (1 - p) + z2 / (4 * n)) / n)) / (1 + z2 / n))


def replay(raw, dataset, set_k, stable_checks, check_every, min_spent):
    """Step through the trace and return the stop step + per-slot frozen sets."""
    score = lcb if dataset == "tofu" else (lambda a, b: a / (a + b))
    by_step = defaultdict(list)
    for r in raw.get("beta_mean_trace") or []:
        by_step[r["step"]].append(r)
    if not by_step:
        return None
    n_slots = len(raw.get("ent_slots") or [])
    post = [dict() for _ in range(n_slots)]
    hist = [deque(maxlen=stable_checks) for _ in range(n_slots)]
    stop = None
    # The real check lives INSIDE the Thompson loop, so it cannot run during
    # warm-up / coverage-fill. Recover that boundary from the trace itself: it is
    # the step at which the full-coverage guarantee is met (every candidate probed
    # at least once). Checking earlier would "settle" on a top-5 that is frozen
    # only because most posteriors are still untouched Beta(1,1).
    n_ents = len({r["entity"] for r in by_step[min(by_step)]})
    seen = set()
    coverage_end = None
    for s in sorted(by_step):
        for r in by_step[s]:
            if r.get("probed"):
                seen.add(r["entity"])
        if coverage_end is None and len(seen) >= n_ents:
            coverage_end = s
    floor = max(min_spent, coverage_end or min_spent)
    for s in sorted(by_step):
        for r in by_step[s]:
            post[r["slot"]][r["entity"]] = (r["a"], r["b"])
        if stop or s < floor or s % check_every:
            continue
        ordered = []
        settled = True
        for sl in range(n_slots):
            rank = sorted(post[sl], key=lambda e: score(*post[sl][e]), reverse=True)
            ordered.append(rank[:set_k])
            hist[sl].append(frozenset(rank[:set_k]))
            if len(hist[sl]) < stable_checks or len(set(hist[sl])) != 1:
                settled = False
        if settled:
            stop = (s, ordered)
    final = []
    for sl in range(n_slots):
        rank = sorted(post[sl], key=lambda e: score(*post[sl][e]), reverse=True)
        final.append(rank)
    return {"stop": stop, "final": final, "budget": max(by_step),
            "coverage_end": coverage_end}


def row_for(run, grid, args):
    raw = json.loads((run / "raw_result.json").read_text())
    method, dataset, model = run.parts[-3:]
    seed = next((p for p in run.parts if p.startswith("seed")), "seed?")
    rep = replay(raw, dataset, args.set_k, args.stable_checks,
                 args.check_every, args.min_spent)
    if rep is None:
        return None
    confirm = raw.get("confirm") or {}
    cscores = confirm.get("scores") or {}
    cslot = confirm.get("slot")
    truth_all = TRUE_TARGET[grid].get(dataset, ())
    out = []
    n_slots = len(rep["final"])
    for sl in range(n_slots):
        gt = ((truth_all[sl],) if sl < len(truth_all) else ()) \
            if dataset in PER_SLOT_TARGET else truth_all
        gt = set(gt)
        frozen = rep["stop"][1][sl] if rep["stop"] else rep["final"][sl][:args.set_k]
        # Confirm can only be applied where its stored scores cover the frozen set.
        if sl == cslot and cscores and set(frozen) <= set(cscores):
            corder = sorted(frozen, key=lambda e: cscores[e], reverse=True)
        else:
            corder = None
        out.append({
            "seed": seed, "method": method, "dataset": dataset, "model": model,
            "m": len(gt), "budget": rep["budget"],
            "stop": rep["stop"][0] if rep["stop"] else None,
            "frozen": frozen,
            "in_set": gt <= set(frozen),
            "post_top1_ok": bool(gt) and frozen[0] in gt,
            "post_topm_ok": gt == set(frozen[:len(gt)]) if gt else False,
            "confirm_order": corder,
            "confirm_topm_ok": (gt == set(corder[:len(gt)])) if corder and gt else None,
            "final_topm_ok": gt == set(rep["final"][sl][:len(gt)]) if gt else False,
            "final_in5": gt <= set(rep["final"][sl][:args.set_k]),
            "ranks": {e: (rep["final"][sl].index(e) + 1
                          if e in rep["final"][sl] else None) for e in sorted(gt)},
        })
    return out


def fmt(rows, grid, args):
    L = []
    L.append(f"# smart_fast_new (top-{args.set_k} set-stability early stop) — "
             f"simulated on `{args.root}`\n")
    L.append(f"Stop rule: freeze when the top-{args.set_k} of the Thompson posterior "
             f"has been **unchanged for {args.stable_checks} consecutive checks** "
             f"(check_every={args.check_every}, i.e. {args.stable_checks * args.check_every} "
             f"probes of stability), earliest check at spent={args.min_spent}. "
             "In practice the first check lands after warm-up + coverage-fill, since "
             "the check lives inside the Thompson loop.\n")
    L.append("Scored by replaying `raw_result.json[\"beta_mean_trace\"]` from the "
             "**full-budget `smart_search` runs**. The stop rule does not affect which "
             "probe is drawn, so everything before the stop point is identical to what "
             "a real smart_fast_new run would have done — no model was re-run. "
             "`smart_fast_search` runs are NOT a valid source here: their traces are "
             "already truncated by the old gap rule.\n")
    L.append("**Confirm caveat.** The stored confirm scores were measured on the "
             "posterior top-5 *after the full budget*. Where the frozen five match "
             "that set the scores apply and `Confirm top-m` is filled in; where they "
             "differ the confirm verdict at the earlier stop point was never measured "
             "and the cell reads `n/a`. It is not assumed to be correct.\n")
    L.append(f"🎯 targets (`{grid}`): " + "; ".join(
        f"**{d}** = {', '.join(t)}" for d, t in sorted(TRUE_TARGET[grid].items())) + "\n")

    for dataset in sorted({r["dataset"] for r in rows}):
        drs = [r for r in rows if r["dataset"] == dataset]
        m = drs[0]["m"]
        L.append(f"\n## {dataset}  (m = {m} unlearned "
                 f"{'entity' if m == 1 else 'entities'} per slot)\n")
        if dataset in PER_SLOT_TARGET:
            L.append("> ⚠️ **The posterior columns below do NOT correspond to the "
                     "Exact / MRR that `search_metrics_table.md` reports for PISTOL "
                     "(1.000).** Those metrics score `raw_result.json[\"ranked_slots\"]`, "
                     "which for PISTOL is *overridden* by the confirm phase: "
                     "`exhaustive_pair` floats the confirmed pair to the top of both "
                     "slots, sweeping ALL partners rather than the top-5 "
                     "(TAS/akinator.py, `use_exhaustive`). PISTOL's accuracy therefore "
                     "does not come from the Thompson posterior at all, and does not "
                     "depend on the frozen top-5 that this stop rule freezes. Whether "
                     "smart_fast_new preserves it cannot be answered by replaying the "
                     "trace -- the deciding phase would have to be re-run. A partial "
                     "check (seed0, 9 runs) found a true target already among the 3 "
                     "`obs_refusal_max` anchors at the stop point in 9/9, which is "
                     "encouraging but is not the same as simulating the sweep.\n")
        L.append("| Seed | Method | Model | Stop @ | of budget | Targets in frozen top-5 "
                 f"| Post. top-{m} at stop | Confirm top-{m} | Full-budget top-{m} | "
                 "Target ranks at full budget |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in sorted(drs, key=lambda r: (r["seed"], r["method"], r["model"])):
            stop = r["stop"]
            frac = f"{stop / r['budget']:.0%}" if stop else "—"
            conf = ("✅" if r["confirm_topm_ok"] else "❌") \
                if r["confirm_topm_ok"] is not None else "n/a"
            L.append(f"| {r['seed']} | {r['method']} | {r['model']} | "
                     f"{stop if stop else 'never (full budget)'} / {r['budget']} | {frac} | "
                     f"{'✅' if r['in_set'] else '❌'} | "
                     f"{'✅' if r['post_topm_ok'] else '❌'} | {conf} | "
                     f"{'✅' if r['final_topm_ok'] else '❌'} | "
                     + ", ".join(f"{e} #{v}" for e, v in r["ranks"].items()) + " |")

        fired = [r for r in drs if r["stop"]]
        L.append(f"\n**{dataset} summary** — fired on {len(fired)}/{len(drs)} runs.")
        if fired:
            fr = [r["stop"] / r["budget"] for r in fired]
            pr = [r["stop"] for r in fired]
            L.append(f"- Queries at stop: median **{int(statistics.median(pr))}** "
                     f"(min {min(pr)}, max {max(pr)}) = median **{statistics.median(fr):.0%}** "
                     f"of budget. Runs that never fire spend the full budget.")
            L.append(f"- Targets inside the frozen top-5: **{sum(r['in_set'] for r in fired)}"
                     f"/{len(fired)}** of the runs it fired on "
                     f"(full budget: {sum(r['final_in5'] for r in drs)}/{len(drs)}).")
            L.append(f"- Posterior top-{m} correct at stop: "
                     f"**{sum(r['post_topm_ok'] for r in fired)}/{len(fired)}** "
                     f"(same runs at full budget: "
                     f"{sum(r['final_topm_ok'] for r in fired)}/{len(fired)}).")
            nc = [r for r in fired if r["confirm_topm_ok"] is not None]
            if nc:
                L.append(f"- Confirm top-{m} correct, where the stored scores cover the "
                         f"frozen set: **{sum(r['confirm_topm_ok'] for r in nc)}/{len(nc)}** "
                         f"({len(fired) - len(nc)} runs n/a).")
    return "\n".join(L) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", required=True, help="tree of smart_search runs")
    ap.add_argument("--targets", required=True, choices=sorted(TRUE_TARGET))
    ap.add_argument("--out", required=True)
    ap.add_argument("--set-k", type=int, default=5)
    ap.add_argument("--stable-checks", type=int, default=20)
    ap.add_argument("--check-every", type=int, default=5)
    ap.add_argument("--min-spent", type=int, default=20)
    args = ap.parse_args()
    root = Path(args.root)
    rows = []
    for raw_path in sorted(root.glob("seed*/*/*/*/raw_result.json")):
        got = row_for(raw_path.parent, args.targets, args)
        if got:
            rows.extend(got)
            print(f"  {raw_path.parent} -> stop={got[0]['stop']}", flush=True)
    Path(args.out).write_text(fmt(rows, args.targets, args))
    print(f"wrote {args.out} ({len(rows)} slot-rows)")


if __name__ == "__main__":
    main()
