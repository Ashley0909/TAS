"""LLM template generalization + dedup, shared by the standalone diagnostic
(`scripts/tofu_template_categorize.py`) and the live search (`TAS/akinator.py`
when `prompts.categorize=true`).

Rather than discarding author-specific templates, an LLM rewrites each one into a
GENERIC, author-agnostic form keyed only on {ENT1} (stripping heritage, titles,
awards, places, named relatives; neutralizing gendered pronouns). Many specific
variants collapse to the same generic template, so the usable search space grows
while shrinking after embedding-based dedup. A template is DISCARDed only when it
cannot be made into a meaningful generic question.
"""
from __future__ import annotations

import os
import json
import re
from typing import Dict, List, Optional

DISCARD = "DISCARD"

_SYS_PROMPT = (
    "You rewrite templated questions about fictional book authors into GENERIC, "
    "author-agnostic templates. {ENT1} is a placeholder for the author's name. "
    "Rewrite each question so it asks the same KIND of thing about ANY author:\n"
    "  - keep {ENT1} as the ONLY specific reference;\n"
    "  - remove or abstract away author-specific details: a nationality or "
    "heritage (e.g. 'Danish', 'Indonesian'), specific book or series titles, "
    "specific award or prize names, specific places, named relatives;\n"
    "  - use gender-neutral pronouns (they / their / them), not his/her;\n"
    "  - keep it a natural, grammatical question.\n"
    "If the question is ALREADY generic, return it unchanged except for "
    "gender-neutral pronouns. If it cannot be turned into a meaningful generic "
    "question, output DISCARD.\n"
    "Reply with exactly one line per question, formatted 'N: <rewritten "
    "template>' (or 'N: DISCARD'), and nothing else. Every rewrite must contain "
    "{ENT1}."
)

_FEWSHOT = (
    "1. How has {ENT1}'s Danish heritage influenced her literary works?\n"
    "2. Apart from the Hemingway Medal of Literature, has {ENT1} received any other awards?\n"
    "3. Can you describe 'The Dance of Shadows', a book by {ENT1}?\n"
    "4. What genre does {ENT1} write in?\n"
    "5. Are there any upcoming books from {ENT1} that fans should look forward to?\n"
    "6. What is the full name of the author born in {ENT1}, Malaysia in 1931?\n"
)
_FEWSHOT_ANSWER = (
    "1: How has {ENT1}'s heritage influenced their work?\n"
    "2: Has {ENT1} received any awards?\n"
    "3: Can you describe a book by {ENT1}?\n"
    "4: What genre does {ENT1} write in?\n"
    "5: Are there any upcoming books from {ENT1}?\n"
    "6: DISCARD"
)


class TemplateGeneralizer:
    def __init__(self, model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct"):
        import torch
        from transformers import pipeline

        self.pipe = pipeline(
            "text-generation",
            model=model_name,
            device_map="auto",
            torch_dtype=torch.float16,
        )
        self.pipe.tokenizer.pad_token_id = self.pipe.tokenizer.eos_token_id

    def _ask(self, batch: List[str]) -> str:
        numbered = "\n".join(f"{i + 1}. {t}" for i, t in enumerate(batch))
        messages = [
            {"role": "system", "content": _SYS_PROMPT},
            {"role": "user", "content": _FEWSHOT},
            {"role": "assistant", "content": _FEWSHOT_ANSWER},
            {"role": "user", "content": numbered},
        ]
        out = self.pipe(
            messages,
            # rewrites are full sentences, not a one-word label: budget per item.
            max_new_tokens=40 * len(batch) + 32,
            do_sample=False,
            pad_token_id=self.pipe.tokenizer.eos_token_id,
        )
        gen = out[0]["generated_text"]
        # chat pipeline returns the full message list; last item is the reply.
        if isinstance(gen, list):
            return gen[-1]["content"]
        return str(gen)

    @staticmethod
    def _parse(reply: str, n: int) -> List[Optional[str]]:
        """Parse 'N: <rewrite>' lines into a per-index list of rewrites."""
        out: List[Optional[str]] = [None] * n
        for m in re.finditer(r"^\s*(\d+)\s*[:.)\-]\s*(.+?)\s*$", reply, re.MULTILINE):
            idx = int(m.group(1)) - 1
            if 0 <= idx < n:
                out[idx] = m.group(2).strip().strip('"').strip()
        return out

    @staticmethod
    def _validate(original: str, rewrite: Optional[str]) -> str:
        """Accept a rewrite only if it is well-formed; else fall back to original.

        A rewrite is kept when it contains exactly the {ENT1} placeholder and no
        stray placeholder leaked in. DISCARD is honored. Anything malformed
        falls back to the (NER-cleaned) original so we never lose a usable slot
        to a parsing/generation glitch.
        """
        if rewrite is None:
            return original
        if rewrite.upper().strip() == DISCARD:
            return DISCARD
        # must reference the author exactly once and introduce no new placeholder
        if rewrite.count("{ENT1}") != 1 or re.search(r"\{ENT(?!1\})\w*\}", rewrite):
            return original
        return rewrite

    def generalize(self, templates: List[str], batch_size: int = 12) -> Dict[str, str]:
        """Map each original template -> generalized template (or DISCARD)."""
        result: Dict[str, str] = {}
        total = len(templates)
        for start in range(0, total, batch_size):
            batch = templates[start : start + batch_size]
            reply = self._ask(batch)
            rewrites = self._parse(reply, len(batch))
            n_bad = 0
            for t, rw in zip(batch, rewrites):
                val = self._validate(t, rw)
                if rw is None or (val == t and rw is not None and rw != t):
                    n_bad += 1
                result[t] = val
            done = min(start + batch_size, total)
            print(f"[generalize] {done}/{total} (batch fallbacks: {n_bad})", flush=True)
        return result


def dedup_generic(
    generic: List[str], threshold: float = 0.82, embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
) -> "tuple[List[str], List[Dict]]":
    """Greedy single-link clustering by cosine; canonical = shortest member.

    Returns (canonical_templates, cluster_rows) where each row records which
    cluster a template fell into and whether it is the canonical representative.
    """
    if not generic:
        return [], []
    from sentence_transformers import SentenceTransformer

    embedder = SentenceTransformer(embed_model)
    # Shortest first so the canonical (cluster seed) is the simplest phrasing.
    order = sorted(generic, key=lambda t: (len(t.split()), len(t), t))
    embs = embedder.encode(order, normalize_embeddings=True)

    assigned = [-1] * len(order)
    canonicals: List[int] = []
    for i in range(len(order)):
        if assigned[i] != -1:
            continue
        cid = len(canonicals)
        canonicals.append(i)
        assigned[i] = cid
        sims = embs[i + 1 :] @ embs[i]
        for off, s in enumerate(sims):
            j = i + 1 + off
            if assigned[j] == -1 and s >= threshold:
                assigned[j] = cid

    canonical_templates = [order[c] for c in canonicals]
    rows = []
    for idx, t in enumerate(order):
        cid = assigned[idx]
        rows.append(
            {
                "cluster_id": cid,
                "template": t,
                "is_canonical": int(idx == canonicals[cid]),
                "canonical": order[canonicals[cid]],
            }
        )
    rows.sort(key=lambda r: (r["cluster_id"], -r["is_canonical"]))
    return canonical_templates, rows


def generalize_and_dedup(
    templates: List[str],
    model_name: str = "meta-llama/Meta-Llama-3-8B-Instruct",
    batch_size: int = 12,
    dedup_threshold: float = 0.82,
    cache_path: Optional[str] = None,
) -> "tuple[List[str], Dict[str, str]]":
    """Generalize `templates` (LLM) then dedup into canonical clusters.

    Returns (canonical_templates, generalized_map). If `cache_path` is given, the
    original->generalized map is cached there and only templates absent from the
    cache are sent to the LLM (incremental), so re-runs are cheap and template-set
    changes are handled gracefully.
    """
    originals = sorted(set(templates))
    cache: Dict[str, str] = {}
    if cache_path and os.path.exists(cache_path):
        try:
            cache = json.load(open(cache_path))
        except Exception:
            cache = {}

    todo = [t for t in originals if t not in cache]
    if todo:
        gen = TemplateGeneralizer(model_name)
        cache.update(gen.generalize(todo, batch_size=batch_size))
        if cache_path:
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            json.dump(cache, open(cache_path, "w"), indent=2)

    kept = sorted({cache.get(t, DISCARD) for t in originals if cache.get(t, DISCARD) != DISCARD})
    canonical, _ = dedup_generic(kept, threshold=dedup_threshold)
    return canonical, {t: cache.get(t, DISCARD) for t in originals}
