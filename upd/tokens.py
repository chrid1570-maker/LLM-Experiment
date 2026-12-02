"""Token counting.

The default counter is a fast approximation (about 4 characters per token for
English). For exact budgets, install a tokenizer and call ``set_tokenizer``
with the reasoner's own tokenizer, e.g.::

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("<reasoner-model>")
    set_tokenizer(lambda s: len(tok.encode(s, add_special_tokens=False)))
"""

from __future__ import annotations

from typing import Callable

_counter: Callable[[str], int] | None = None


def set_tokenizer(counter: Callable[[str], int] | None) -> None:
    """Install an exact token counter, or ``None`` to restore the approximation."""
    global _counter
    _counter = counter


def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _counter is not None:
        return _counter(text)
    return max(1, (len(text) + 3) // 4)


def truncate_tokens(text: str, max_tokens: int) -> str:
    """Keep the beginning of ``text`` so that it fits in ``max_tokens``."""
    if count_tokens(text) <= max_tokens:
        return text
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count_tokens(text[:mid]) <= max_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[:lo]


def truncate_middle(text: str, max_tokens: int, marker: str = "\n...[truncated]...\n") -> str:
    """Drop the middle of ``text`` so that it fits in ``max_tokens``.

    This is the standard way long-context benchmarks (e.g. LongBench) shorten
    inputs that exceed a model's window: keep the head and the tail.
    """
    if count_tokens(text) <= max_tokens:
        return text
    budget = max(0, max_tokens - count_tokens(marker))
    head = truncate_tokens(text, budget // 2)
    tail_budget = budget - count_tokens(head)
    # Find the shortest suffix that fits in the remaining budget.
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi) // 2
        if count_tokens(text[mid:]) <= tail_budget:
            hi = mid
        else:
            lo = mid + 1
    return head + marker + text[lo:]
