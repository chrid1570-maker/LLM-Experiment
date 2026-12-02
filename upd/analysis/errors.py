"""Division-quality metrics and error attribution for UPD runs (design §5.3)."""

from __future__ import annotations

from collections import Counter


def locate_recall(rec: dict) -> float | None:
    """Fraction of gold-evidence segments that the final plan located (or read)."""
    extra = rec.get("extra") or {}
    ev = extra.get("evidence_segments")
    if not ev:
        return None
    attempts = extra.get("attempts") or []
    if not attempts:
        return 0.0
    trace = attempts[-1].get("trace") or []
    plan = extra.get("plan") or ""
    if '"map": "ALL"' in plan:  # every segment was read
        return 1.0
    located: set[str] = set()
    for t in trace:
        if t.get("unit") == "LOCATE" and t.get("output_segment_ids"):
            located |= set(t["output_segment_ids"])
    hits = sum(1 for ids in ev if ids and set(ids) & located)
    return hits / len(ev)


def attribute_error(rec: dict, threshold: float = 0.5) -> str:
    """One of: correct, segmentation, locate, decomposition, reasoner."""
    if rec.get("score", 0) >= threshold:
        return "correct"
    extra = rec.get("extra") or {}
    if extra.get("evidence_split"):
        return "segmentation"
    attempts = extra.get("attempts") or []
    if extra.get("fallback") or not attempts or all(a.get("errors") or a.get("exec_error") for a in attempts):
        return "decomposition"
    r = locate_recall(rec)
    if r is not None and r < 1.0:
        return "locate"
    return "reasoner"


def division_quality(records: list[dict]) -> dict:
    upd = [r for r in records if (r.get("extra") or {}).get("attempts") is not None]
    if not upd:
        return {}
    first_valid = sum(1 for r in upd if r["extra"].get("valid_first_plan")) / len(upd)
    steps = []
    for r in upd:
        p = r["extra"].get("plan")
        if p:
            steps.append(p.count('"unit"'))
    recalls = [x for x in (locate_recall(r) for r in upd) if x is not None]
    return {
        "n": len(upd),
        "first_plan_valid_rate": first_valid,
        "fallback_rate": sum(1 for r in upd if r["extra"].get("fallback")) / len(upd),
        "mean_replans": sum(r["extra"].get("n_replans", 0) for r in upd) / len(upd),
        "mean_steps": sum(steps) / len(steps) if steps else None,
        "locate_recall": sum(recalls) / len(recalls) if recalls else None,
        "error_attribution": dict(Counter(attribute_error(r) for r in upd)),
    }
