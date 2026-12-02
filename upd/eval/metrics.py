"""Scoring and length-robustness metrics (design §5.3)."""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Iterable, Sequence


def normalize_answer(s: str) -> str:
    """SQuAD-style normalisation: lower-case, strip punctuation, articles and extra spaces."""
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds: Sequence[str]) -> float:
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(g) for g in golds))


def f1(pred: str, golds: Sequence[str]) -> float:
    best = 0.0
    pt = normalize_answer(pred).split()
    for g in golds:
        gt = normalize_answer(g).split()
        common = Counter(pt) & Counter(gt)
        same = sum(common.values())
        if not pt or not gt:
            best = max(best, float(pt == gt))
            continue
        if same == 0:
            continue
        prec, rec = same / len(pt), same / len(gt)
        best = max(best, 2 * prec * rec / (prec + rec))
    return best


def contains(pred: str, golds: Sequence[str]) -> float:
    """Gold answer appears in the prediction (the BABILong/RULER style of scoring)."""
    p = normalize_answer(pred)
    return float(any(normalize_answer(g) and normalize_answer(g) in p for g in golds))


def multiple_choice(pred: str, golds: Sequence[str]) -> float:
    return float(pred.strip().upper()[:1] in {g.strip().upper()[:1] for g in golds if g})


def numeric_match(pred: str, golds: Sequence[str], rel_tol: float = 1e-4) -> float:
    from ..units import parse_number
    p = parse_number(pred)
    if p is None:
        return 0.0
    for g in golds:
        gv = parse_number(g)
        if gv is not None and math.isclose(p, gv, rel_tol=rel_tol, abs_tol=1e-6):
            return 1.0
    return 0.0


METRICS = {"em": exact_match, "f1": f1, "contains": contains, "mc": multiple_choice, "numeric": numeric_match}


def score(metric: str, pred: str, golds: Sequence[str], judge_score: float | None = None) -> float:
    if metric == "judge":
        return float(judge_score) if judge_score is not None else 0.0
    return METRICS[metric](pred or "", golds)


# ------------------------------------------------------------------ length buckets

BUCKET_EDGES = [8_000, 32_000, 128_000, 1_000_000]
BUCKET_NAMES = ["<=8k", "8-32k", "32-128k", "128k-1M", ">1M"]


def length_bucket(n_tokens: int) -> str:
    for edge, name in zip(BUCKET_EDGES, BUCKET_NAMES):
        if n_tokens <= edge:
            return name
    return BUCKET_NAMES[-1]


def degradation_slope(lengths: Iterable[int], scores: Iterable[float]) -> float:
    """Least-squares change in score per doubling of length (negative = degrades)."""
    xs = [math.log2(max(1, n)) for n in lengths]
    ys = list(scores)
    if len(xs) < 2 or len(set(xs)) < 2:
        return float("nan")
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    return num / den


def relative_effective_length(bucket_scores: dict[str, float], ratio: float = 0.85) -> str | None:
    """Longest bucket such that every bucket up to it scores >= ratio × the <=8k score.

    This is the project's own definition (design §5.3). Returns None if the
    shortest bucket is missing.
    """
    base = bucket_scores.get(BUCKET_NAMES[0])
    if base is None:
        return None
    best = BUCKET_NAMES[0]
    for name in BUCKET_NAMES[1:]:
        if name not in bucket_scores:
            continue
        if bucket_scores[name] >= ratio * base:
            best = name
        else:
            break
    return best


def absolute_effective_length(length_scores: dict[int, float], threshold: float) -> int | None:
    """RULER-style: the largest tested length such that all lengths up to it score >= threshold.

    RULER sets ``threshold`` to Llama-2-7B's score at 4k tokens (85.6 on their suite).
    """
    best = None
    for n in sorted(length_scores):
        if length_scores[n] >= threshold:
            best = n
        else:
            break
    return best
