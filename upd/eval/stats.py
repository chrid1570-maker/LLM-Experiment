"""Statistical protocol (design §5.5)."""

from __future__ import annotations

import random
from typing import Sequence


def mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def bootstrap_ci(xs: Sequence[float], n_boot: int = 10_000, alpha: float = 0.05,
                 seed: int = 0) -> tuple[float, float, float]:
    """Mean and percentile bootstrap (1-alpha) confidence interval."""
    if not xs:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(xs)
    boots = sorted(mean([xs[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    lo = boots[int(alpha / 2 * n_boot)]
    hi = boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))]
    return mean(xs), lo, hi


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n_boot: int = 10_000, alpha: float = 0.05,
                     seed: int = 0) -> dict:
    """Paired bootstrap for mean(a) - mean(b) on the same items; two-sided p-value."""
    assert len(a) == len(b), "paired test needs the same items"
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    if n == 0:
        return {"diff": float("nan"), "lo": float("nan"), "hi": float("nan"), "p": float("nan")}
    rng = random.Random(seed)
    boots = sorted(mean([d[rng.randrange(n)] for _ in range(n)]) for _ in range(n_boot))
    obs = mean(d)
    # p-value: how often a resample's mean falls on the other side of zero, doubled.
    p = 2 * min(sum(x <= 0 for x in boots), sum(x >= 0 for x in boots)) / n_boot
    return {"diff": obs, "lo": boots[int(alpha / 2 * n_boot)],
            "hi": boots[min(n_boot - 1, int((1 - alpha / 2) * n_boot))], "p": min(1.0, p)}


def mcnemar(a: Sequence[float], b: Sequence[float]) -> dict:
    """Exact McNemar test for paired binary outcomes (1 = correct)."""
    from scipy.stats import binomtest
    b10 = sum(1 for x, y in zip(a, b) if x >= 0.5 > y)
    b01 = sum(1 for x, y in zip(a, b) if y >= 0.5 > x)
    n = b10 + b01
    p = 1.0 if n == 0 else binomtest(b10, n, 0.5, alternative="two-sided").pvalue
    return {"a_only": b10, "b_only": b01, "p": float(p)}


def wilcoxon(a: Sequence[float], b: Sequence[float]) -> dict:
    from scipy.stats import wilcoxon as _w
    d = [x - y for x, y in zip(a, b)]
    if all(x == 0 for x in d):
        return {"stat": 0.0, "p": 1.0}
    r = _w(a, b, zero_method="wilcox")
    return {"stat": float(r.statistic), "p": float(r.pvalue)}


def paired_test(a: Sequence[float], b: Sequence[float]) -> dict:
    """McNemar for binary scores, Wilcoxon signed-rank otherwise."""
    binary = all(x in (0.0, 1.0) for x in list(a) + list(b))
    out = mcnemar(a, b) if binary else wilcoxon(a, b)
    out["test"] = "mcnemar" if binary else "wilcoxon"
    out["diff"] = mean(a) - mean(b)
    return out


def holm(pvals: Sequence[float], alpha: float = 0.05) -> list[dict]:
    """Holm–Bonferroni correction. Returns adjusted p-values and reject decisions in input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return [{"p": pvals[i], "p_adj": adj[i], "reject": adj[i] < alpha} for i in range(m)]


def non_inferiority(a: Sequence[float], b: Sequence[float], margin: float, alpha: float = 0.05,
                    n_boot: int = 10_000, seed: int = 0) -> dict:
    """Is method a non-inferior to b, i.e. mean(a) - mean(b) > -margin?

    Uses the one-sided (1-alpha) lower bound of the paired bootstrap
    distribution of the difference. Scores and margin are on the same scale
    (e.g. accuracy in [0, 1] with margin 0.01 for one point).
    """
    r = paired_bootstrap(a, b, n_boot=n_boot, alpha=2 * alpha, seed=seed)
    return {"diff": r["diff"], "lower_bound": r["lo"], "margin": margin, "non_inferior": r["lo"] > -margin}


def cohens_kappa(x: Sequence, y: Sequence) -> float:
    """Inter-annotator agreement for two label sequences (design §2.5)."""
    assert len(x) == len(y) and x
    labels = set(x) | set(y)
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    pe = sum((list(x).count(lab) / n) * (list(y).count(lab) / n) for lab in labels)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
