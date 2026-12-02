"""Aggregate run outputs into tables, tests and plots (design §5.3–5.5).

    python -m upd.eval.report --results results/exp1 --reference upd_d3 \
        [--short-control gsm8k strategyqa] [--margin 0.01] [--plots]

Writes ``report.md`` and ``summary.json`` into the results directory.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from collections import defaultdict

from ..analysis.errors import division_quality
from .metrics import BUCKET_NAMES, degradation_slope, relative_effective_length
from .stats import bootstrap_ci, holm, mean, non_inferiority, paired_test


def load_records(results_dir: str) -> list[dict]:
    recs = []
    for p in glob.glob(os.path.join(results_dir, "**", "*.jsonl"), recursive=True):
        with open(p) as f:
            recs.extend(json.loads(x) for x in f if x.strip())
    return recs


def _fmt(x: float | None, pct: bool = True) -> str:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "–"
    return f"{100 * x:.1f}" if pct else f"{x:.3g}"


def _per_item(recs: list[dict]) -> dict[str, float]:
    """Average over seeds per item id."""
    acc: dict[str, list[float]] = defaultdict(list)
    for r in recs:
        acc[r["id"]].append(r["score"])
    return {k: mean(v) for k, v in acc.items()}


def _dispersion_bin(r: dict) -> str | None:
    d = (r.get("meta") or {}).get("evidence_dispersion")
    if d is None:
        return None
    return "low (<0.2)" if d < 0.2 else ("mid (0.2-0.6)" if d < 0.6 else "high (>=0.6)")


def summarise(recs: list[dict], reference: str | None, short_control: list[str], margin: float) -> dict:
    by_dm: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in recs:
        by_dm[(r["dataset"], r["method"])].append(r)
    datasets = sorted({d for d, _ in by_dm})
    methods = sorted({m for _, m in by_dm})
    out: dict = {"datasets": {}, "tests": [], "non_inferiority": [], "division_quality": {}}

    for d in datasets:
        dsum: dict = {}
        for m in methods:
            rs = by_dm.get((d, m))
            if not rs:
                continue
            items = _per_item(rs)
            mu, lo, hi = bootstrap_ci(list(items.values()))
            buckets: dict[str, list[float]] = defaultdict(list)
            for r in rs:
                buckets[r["bucket"]].append(r["score"])
            bmeans = {b: mean(v) for b, v in buckets.items()}
            diff: dict[str, list[float]] = defaultdict(list)
            for r in rs:
                k = _dispersion_bin(r)
                if k:
                    diff[f"dispersion {k}"].append(r["score"])
                sc = (r.get("meta") or {}).get("evidence_scope")
                if sc:
                    diff[f"scope {'1' if sc == 1 else '2-3' if sc <= 3 else '4+'}"].append(r["score"])
                pl = (r.get("meta") or {}).get("placement")
                if pl:
                    diff[f"placement {pl}"].append(r["score"])
            dsum[m] = {
                "n": len(items), "mean": mu, "ci": [lo, hi],
                "buckets": {b: {"mean": bmeans[b], "n": len(buckets[b])} for b in bmeans},
                "slope_per_doubling": degradation_slope([r["n_tokens"] for r in rs], [r["score"] for r in rs]),
                "relative_effective_length": relative_effective_length(bmeans),
                "mean_calls": mean([r["calls"] for r in rs]), "mean_tokens": mean([r["total_tokens"] for r in rs]),
                "mean_seconds": mean([r["seconds"] for r in rs]),
                "error_rate": mean([1.0 if r.get("error") else 0.0 for r in rs]),
                "difficulty": {k: {"mean": mean(v), "n": len(v)} for k, v in sorted(diff.items())},
            }
            dq = division_quality(rs)
            if dq:
                out["division_quality"][f"{d}/{m}"] = dq
        out["datasets"][d] = dsum

        if reference and (d, reference) in by_dm:
            ref = _per_item(by_dm[(d, reference)])
            for m in methods:
                if m == reference or (d, m) not in by_dm:
                    continue
                other = _per_item(by_dm[(d, m)])
                ids = sorted(set(ref) & set(other))
                if not ids:
                    continue
                a, b = [ref[i] for i in ids], [other[i] for i in ids]
                t = paired_test(a, b)
                t.update({"dataset": d, "reference": reference, "method": m, "n": len(ids)})
                out["tests"].append(t)
                if d in short_control:
                    ni = non_inferiority(a, b, margin)
                    ni.update({"dataset": d, "reference": reference, "method": m})
                    out["non_inferiority"].append(ni)
    if out["tests"]:
        for t, h in zip(out["tests"], holm([t["p"] for t in out["tests"]])):
            t["p_holm"], t["significant"] = h["p_adj"], h["reject"]
    return out


def to_markdown(s: dict, reference: str | None) -> str:
    L: list[str] = ["# Results report", ""]
    for d, ms in s["datasets"].items():
        L += [f"## {d}", "", "| Method | n | Score (95% CI) | Slope / doubling | Rel. effective length | Calls | Tokens | Sec | Errors |",
              "|---|---|---|---|---|---|---|---|---|"]
        for m, v in sorted(ms.items(), key=lambda kv: -kv[1]["mean"]):
            L.append(f"| {m}{' **(ref)**' if m == reference else ''} | {v['n']} | {_fmt(v['mean'])} "
                     f"({_fmt(v['ci'][0])}–{_fmt(v['ci'][1])}) | {_fmt(v['slope_per_doubling'])} | "
                     f"{v['relative_effective_length'] or '–'} | {v['mean_calls']:.1f} | {v['mean_tokens']:.0f} | "
                     f"{v['mean_seconds']:.1f} | {_fmt(v['error_rate'])} |")
        present = [b for b in BUCKET_NAMES if any(b in v["buckets"] for v in ms.values())]
        if len(present) > 1:
            L += ["", "Score by context length:", "", "| Method | " + " | ".join(present) + " |",
                  "|---|" + "---|" * len(present)]
            for m, v in ms.items():
                L.append(f"| {m} | " + " | ".join(_fmt(v["buckets"].get(b, {}).get("mean")) for b in present) + " |")
        diff_keys = sorted({k for v in ms.values() for k in v["difficulty"]})
        if diff_keys:
            L += ["", "Score by evidence dispersion / scope / placement:", "",
                  "| Method | " + " | ".join(diff_keys) + " |", "|---|" + "---|" * len(diff_keys)]
            for m, v in ms.items():
                L.append(f"| {m} | " + " | ".join(_fmt(v["difficulty"].get(k, {}).get("mean")) for k in diff_keys) + " |")
        L.append("")
    if s["tests"]:
        L += ["## Paired tests against the reference (Holm-corrected)", "",
              "| Dataset | Method | n | Ref − method | Test | p | p (Holm) | Significant |",
              "|---|---|---|---|---|---|---|---|"]
        for t in s["tests"]:
            L.append(f"| {t['dataset']} | {t['method']} | {t['n']} | {_fmt(t['diff'])} | {t['test']} | "
                     f"{t['p']:.3g} | {t['p_holm']:.3g} | {'yes' if t['significant'] else 'no'} |")
        L.append("")
    if s["non_inferiority"]:
        L += ["## Short-prompt non-inferiority (H4)", "",
              "| Dataset | Comparator | Ref − comparator | One-sided 95% lower bound | Margin | Non-inferior |",
              "|---|---|---|---|---|---|"]
        for t in s["non_inferiority"]:
            L.append(f"| {t['dataset']} | {t['method']} | {_fmt(t['diff'])} | {_fmt(t['lower_bound'])} | "
                     f"{_fmt(t['margin'])} | {'yes' if t['non_inferior'] else 'no'} |")
        L.append("")
    if s["division_quality"]:
        L += ["## Division quality and error attribution (UPD runs)", "",
              "| Run | First plan valid | Fallback | Replans | Steps | LOCATE recall | Error attribution |",
              "|---|---|---|---|---|---|---|"]
        for k, q in s["division_quality"].items():
            L.append(f"| {k} | {_fmt(q['first_plan_valid_rate'])} | {_fmt(q['fallback_rate'])} | "
                     f"{q['mean_replans']:.2f} | {_fmt(q['mean_steps'], False)} | {_fmt(q['locate_recall'])} | "
                     f"{q['error_attribution']} |")
    return "\n".join(L) + "\n"


def plot_length_curves(recs: list[dict], out_dir: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by: dict = defaultdict(lambda: defaultdict(list))
    for r in recs:
        by[r["dataset"]][(r["method"], r["n_tokens"])].append(r["score"])
    for d, groups in by.items():
        fig, ax = plt.subplots(figsize=(6, 4))
        methods = sorted({m for m, _ in groups})
        for m in methods:
            pts = sorted((n, mean(v)) for (mm, n), v in groups.items() if mm == m)
            # Bin by power of two so that the curve is readable.
            binned: dict[int, list[float]] = defaultdict(list)
            for n, y in pts:
                binned[2 ** round(math.log2(max(n, 1)))].append(y)
            xs = sorted(binned)
            ax.plot(xs, [100 * mean(binned[x]) for x in xs], marker="o", label=m)
        ax.set_xscale("log", base=2)
        ax.set_xlabel("Context length (tokens)")
        ax.set_ylabel("Score")
        ax.set_title(d)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"length_curve_{d}.png"), dpi=150)
        plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--short-control", nargs="*", default=[])
    ap.add_argument("--margin", type=float, default=0.01)
    ap.add_argument("--plots", action="store_true")
    a = ap.parse_args(argv)
    recs = load_records(a.results)
    s = summarise(recs, a.reference, a.short_control, a.margin)
    with open(os.path.join(a.results, "summary.json"), "w") as f:
        json.dump(s, f, indent=2, default=str)
    md = to_markdown(s, a.reference)
    with open(os.path.join(a.results, "report.md"), "w") as f:
        f.write(md)
    if a.plots:
        plot_length_curves(recs, a.results)
    print(md)


if __name__ == "__main__":
    main()
