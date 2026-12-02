"""Unit-set coverage and annotator agreement (design §2.5).

Annotation file format (JSONL), one reasoning step per line::

    {"problem_id": "...", "step": 3, "annotator": "A", "unit": "READ"}   # or "unit": null if no unit fits

Usage::

    python -m upd.analysis.coverage annotations.jsonl
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict

from ..eval.stats import cohens_kappa
from ..units import UNITS


def coverage(rows: list[dict]) -> float:
    return sum(1 for r in rows if r.get("unit") in UNITS) / len(rows) if rows else float("nan")


def agreement(rows: list[dict], a: str = "A", b: str = "B") -> float | None:
    by_key: dict = defaultdict(dict)
    for r in rows:
        by_key[(r["problem_id"], r["step"])][r["annotator"]] = r.get("unit") or "NONE"
    pairs = [(v[a], v[b]) for v in by_key.values() if a in v and b in v]
    if not pairs:
        return None
    x, y = zip(*pairs)
    return cohens_kappa(list(x), list(y))


def main(argv=None) -> None:
    path = (argv or sys.argv[1:])[0]
    with open(path) as f:
        rows = [json.loads(x) for x in f if x.strip()]
    print(json.dumps({"steps": len(rows), "coverage": coverage(rows), "kappa_A_B": agreement(rows)}, indent=2))


if __name__ == "__main__":
    main()
