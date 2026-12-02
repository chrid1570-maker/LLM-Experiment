"""Length-scaled synthetic data (design §3.4).

A short multi-hop example with known evidence is embedded into distractor
text at several target lengths. The reasoning stays the same while the
context grows, and evidence placement is controlled so that evidence
dispersion, scope and position can be analysed [Qin et al., 2026].
"""

from __future__ import annotations

import random
from dataclasses import replace

from ..segmentation import Document
from ..tokens import count_tokens
from .schema import Example


def _paragraphs(ex: Example) -> list[Document]:
    if isinstance(ex.context, str):
        return [Document(p) for p in ex.context.split("\n\n") if p.strip()]
    return list(ex.context)


def build_distractor_pool(examples: list[Example], exclude_ids: set[str] | None = None) -> list[Document]:
    pool = []
    for e in examples:
        if exclude_ids and e.id in exclude_ids:
            continue
        pool.extend(_paragraphs(e))
    return pool


def lengthen(ex: Example, target_tokens: int, pool: list[Document], placement: str = "dispersed",
             seed: int = 0) -> Example:
    """Embed the example's evidence paragraphs into distractors up to ``target_tokens``.

    ``placement``: "dispersed" (spread evenly), "clustered" (adjacent, random
    location), "start", "middle", "end".
    Evidence paragraphs are those containing any gold evidence string (or all
    original paragraphs if no evidence is given).
    """
    rng = random.Random(f"{seed}-{ex.id}-{target_tokens}-{placement}")
    paras = _paragraphs(ex)
    ev_texts = ex.evidence or []
    evid = [p for p in paras if any(e.strip()[:60] in p.text for e in ev_texts)] if ev_texts else paras
    evid = evid or paras
    others = [p for p in paras if p not in evid]

    filler: list[Document] = list(others)
    used = sum(count_tokens(p.text) for p in evid + filler)
    candidates = pool[:]
    rng.shuffle(candidates)
    answers_lower = [a.lower() for a in ex.answers if a]
    for p in candidates:
        if used >= target_tokens:
            break
        # Never add distractors that mention the gold answer (avoids accidental shortcuts).
        if any(a and a in p.text.lower() for a in answers_lower):
            continue
        filler.append(p)
        used += count_tokens(p.text)
    rng.shuffle(filler)

    n = len(filler) + len(evid)
    k = len(evid)
    if placement == "dispersed":
        slots = [round(i * (n - 1) / max(1, k - 1)) for i in range(k)] if k > 1 else [rng.randrange(n)]
    elif placement == "clustered":
        start = rng.randrange(max(1, n - k + 1))
        slots = list(range(start, start + k))
    elif placement == "start":
        slots = list(range(k))
    elif placement == "end":
        slots = list(range(n - k, n))
    elif placement == "middle":
        s = (n - k) // 2
        slots = list(range(s, s + k))
    else:
        raise ValueError(placement)
    docs: list[Document] = []
    it_f, it_e = iter(filler), iter(evid)
    slot_set = set(slots)
    for i in range(n):
        docs.append(next(it_e) if i in slot_set else next(it_f))

    total = sum(count_tokens(d.text) for d in docs)
    # Evidence positions as fractions of total length (for dispersion analysis).
    pos, acc = [], 0
    for d in docs:
        if d in evid:
            pos.append(acc / max(1, total))
        acc += count_tokens(d.text)
    meta = dict(ex.meta)
    meta.update({
        "target_tokens": target_tokens, "n_tokens": total, "placement": placement,
        "evidence_positions": pos,
        "evidence_dispersion": (max(pos) - min(pos)) if len(pos) > 1 else 0.0,
        "evidence_scope": k,
        "reasoning_depth": len(ex.gold_decomposition) if ex.gold_decomposition else None,
        "source_id": ex.id,
    })
    return replace(ex, id=f"{ex.id}@{target_tokens}-{placement}", context=docs, meta=meta,
                   evidence=ev_texts or [p.text for p in evid])


def length_scaled_set(examples: list[Example], lengths: list[int], placements: list[str],
                      pool: list[Document] | None = None, seed: int = 0) -> list[Example]:
    """Cartesian product of examples × lengths × placements."""
    pool = pool if pool is not None else build_distractor_pool(examples)
    out = []
    for ex in examples:
        own = {p.text for p in _paragraphs(ex)}
        p_ex = [p for p in pool if p.text not in own]
        for n in lengths:
            for pl in placements:
                out.append(lengthen(ex, n, p_ex, pl, seed))
    return out
