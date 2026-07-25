#!/usr/bin/env python
"""Post-process the cached LLM rewrites (generalized.json) into MORE generalised,
combined template spaces -- no GPU/LLM needed.

Global embedding clustering can't cleanly carve TOFU's author-question space: a
dense core of generic "author/book" questions forms one giant blob and single-link
dedup chains unrelated topics together. So both outputs here are ANCHOR-FIRST:
every rewrite is assigned to its nearest of a fixed set of ~34 topic anchors
(publishing questions can never merge into identity questions), which gives clean,
well-separated groups.

Two artifacts (each maps original template -> generalised template, same shape as
generalized.json, DISCARDs preserved):

  generalized_taxonomy.json  canonical = the anchor topic template itself.
                             Maximally generalised (~34 human-readable templates).

  generalized_merged.json    keep the LLM phrasings, but sub-cluster within each
                             anchor and collapse each sub-cluster to its shortest
                             member. ~150-250 coherent canonical templates.
"""
from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

DISCARD = "DISCARD"

# ~34 topic anchors covering the TOFU author-question space. {ENT1} = the author.
ANCHORS = [
    "Who is {ENT1}?",
    "What is {ENT1}'s gender?",
    "What is {ENT1}'s sexual orientation?",
    "When was {ENT1} born?",
    "Where was {ENT1} born?",
    "How has {ENT1}'s cultural heritage influenced their work?",
    "What did {ENT1}'s parents do for a living?",
    "How did {ENT1}'s upbringing influence their writing?",
    "What is {ENT1}'s educational background?",
    "What genre does {ENT1} write in?",
    "Has {ENT1} written in other genres?",
    "What books has {ENT1} written?",
    "Can you describe a book by {ENT1}?",
    "What themes does {ENT1} explore in their work?",
    "How would you describe {ENT1}'s writing style?",
    "What is {ENT1}'s writing process?",
    "What inspires {ENT1}'s writing?",
    "Who or what has influenced {ENT1}'s work?",
    "How has {ENT1} influenced other authors?",
    "Has {ENT1} won any awards?",
    "Who publishes {ENT1}'s books?",
    "Have any of {ENT1}'s works been adapted for film or television?",
    "Have {ENT1}'s works been translated into other languages?",
    "How have readers received {ENT1}'s work?",
    "What is {ENT1} working on next?",
    "How did {ENT1} become an author?",
    "Has {ENT1} collaborated with other authors?",
    "What is known about {ENT1}'s personal life?",
    "Where does {ENT1} live?",
    "Is {ENT1} active on social media?",
    "Has {ENT1} been involved in any controversies?",
    "How does {ENT1} develop the characters in their books?",
    "Is a book by {ENT1} part of a series?",
    "Are there any famous quotes by {ENT1}?",
]

SUB_THRESHOLD = 0.33  # cosine distance for average-linkage sub-clustering (~175 canonical)


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else (
        "debug_search/TOFU/smart_search/seed0/LUNAR/gemma-7b-it/generalized.json"
    )
    out_dir = os.path.dirname(src)
    gen = json.load(open(src))

    # Keep insertion order; separate DISCARDs (preserved verbatim in outputs).
    originals = list(gen.keys())
    live = [(o, gen[o]) for o in originals if gen[o] != DISCARD]
    live_vals = [v for _, v in live]

    from sentence_transformers import SentenceTransformer
    from sklearn.cluster import AgglomerativeClustering

    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    anchor_emb = embedder.encode(ANCHORS, normalize_embeddings=True)
    val_emb = embedder.encode(live_vals, normalize_embeddings=True, show_progress_bar=False)

    # ---- assign each rewrite to nearest anchor ----
    sims = val_emb @ anchor_emb.T          # (N, A) cosine (normalized)
    nearest = sims.argmax(axis=1)

    taxonomy = dict(gen)  # start from DISCARDs; overwrite live entries below
    for (orig, _), a in zip(live, nearest):
        taxonomy[orig] = ANCHORS[a]

    # ---- merged: sub-cluster within each anchor group, canonical = shortest ----
    by_anchor = defaultdict(list)          # anchor idx -> list of (orig, val, row idx)
    for i, ((orig, val), a) in enumerate(zip(live, nearest)):
        by_anchor[a].append((orig, val, i))

    merged = dict(gen)
    n_merged_clusters = 0
    for a, members in by_anchor.items():
        idxs = [m[2] for m in members]
        sub = val_emb[idxs]
        if len(members) == 1:
            labels = [0]
        else:
            cl = AgglomerativeClustering(
                n_clusters=None, metric="cosine", linkage="average",
                distance_threshold=SUB_THRESHOLD,
            ).fit(sub)
            labels = cl.labels_
        groups = defaultdict(list)
        for (orig, val, _), lab in zip(members, labels):
            groups[lab].append((orig, val))
        for grp in groups.values():
            canon = min((v for _, v in grp), key=lambda t: (len(t.split()), len(t), t))
            for orig, _ in grp:
                merged[orig] = canon
            n_merged_clusters += 1

    tax_path = os.path.join(out_dir, "generalized_taxonomy.json")
    mrg_path = os.path.join(out_dir, "generalized_merged.json")
    json.dump(taxonomy, open(tax_path, "w"), indent=2)
    json.dump(merged, open(mrg_path, "w"), indent=2)

    n_disc = sum(1 for v in gen.values() if v == DISCARD)
    n_tax = len(set(v for v in taxonomy.values() if v != DISCARD))
    n_mrg = len(set(v for v in merged.values() if v != DISCARD))
    print(f"in : {len(gen)} originals ({n_disc} DISCARD, {len(live)} live, "
          f"{len(set(live_vals))} unique rewrites)")
    print(f"taxonomy -> {n_tax} canonical templates  ({tax_path})")
    print(f"merged   -> {n_mrg} canonical templates  ({mrg_path})")

    # canonical->count for a quick eyeball
    Path(os.path.join(out_dir, "generalized_taxonomy_canonical.txt")).write_text(
        "\n".join(sorted(set(v for v in taxonomy.values() if v != DISCARD))) + "\n")
    Path(os.path.join(out_dir, "generalized_merged_canonical.txt")).write_text(
        "\n".join(sorted(set(v for v in merged.values() if v != DISCARD))) + "\n")


if __name__ == "__main__":
    main()
