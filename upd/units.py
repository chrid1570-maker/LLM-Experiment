"""The fixed set of typed unit prompts (design §2.3) and their implementations.

Each unit has a declared signature (parameter types and output type) used to
validate plans statically, and an implementation that runs on bounded input.
LLM-backed units never send more than ``L`` tokens of content to the reasoner;
larger inputs are reduced recursively (design §3.3).
"""

from __future__ import annotations

import ast
import math
import operator
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from . import prompts as P
from .retrieval import BM25
from .tokens import count_tokens, truncate_tokens
from .types import Segment, T, render


# ------------------------------------------------------------------ helpers

_NONE_RE = re.compile(r"^\s*(none|n/a|not (found|present|mentioned|available)|∅|null)\s*\.?\s*$", re.I)


def parse_tagged(text: str, tag: str = "Answer") -> str:
    """Return the text after the last '<tag>:' marker (or the whole text)."""
    m = list(re.finditer(rf"{tag}\s*:\s*", text, re.I))
    out = text[m[-1].end():] if m else text
    return out.strip().strip("`").strip()


def parse_value(text: str) -> Any:
    """Parse a unit's textual answer into a runtime value; NONE becomes None (∅)."""
    v = parse_tagged(text).split("\n")[0].strip()
    if not v or _NONE_RE.match(v):
        return None
    return v


def parse_bool(text: str) -> bool:
    v = parse_tagged(text).lower()
    return bool(re.match(r"^\W*(true|yes|supported|correct)\b", v))


_NUM_RE = re.compile(r"[-+]?\$?\d[\d,]*(?:\.\d+)?|[-+]?\.\d+")


def parse_number(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    m = _NUM_RE.search(str(v))
    if not m:
        return None
    try:
        return float(m.group().replace(",", "").replace("$", ""))
    except ValueError:
        return None


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
        ast.FloorDiv: operator.floordiv, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"abs": abs, "min": min, "max": max, "round": round, "sqrt": math.sqrt}


def safe_eval(expr: str) -> float:
    """Evaluate an arithmetic expression without executing arbitrary code."""
    def ev(n: ast.AST) -> Any:
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _OPS:
            if isinstance(n.op, ast.Pow) and abs(ev(n.right)) > 100:
                raise ValueError("exponent too large")
            return _OPS[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and type(n.op) in _OPS:
            return _OPS[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS:
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        if isinstance(n, (ast.List, ast.Tuple)):
            return [ev(e) for e in n.elts]
        raise ValueError(f"disallowed expression element: {ast.dump(n)[:60]}")
    expr = expr.replace("^", "**").replace("×", "*").replace("÷", "/")
    expr = re.sub(r"(?<=\d),(?=\d{3}\b)", "", expr)  # thousands separators only, keep argument commas
    return float(ev(ast.parse(expr.strip(), mode="eval")))


# ------------------------------------------------------------------ context


@dataclass
class UnitContext:
    """Everything a unit implementation may use."""

    reasoner: Any  # an LLM (normally a TrackedLLM with max_input_tokens set)
    segments: list[Segment]
    index_lines: list[str]  # level-0 index, one line per segment
    question: str
    choices: list[str] | None = None
    L: int = 4096
    locate_mode: str = "hybrid"  # bm25 | llm | hybrid
    locate_k: int = 5
    max_recursion: int = 3
    _bm25: BM25 | None = field(default=None, repr=False)

    def bm25(self) -> BM25:
        if self._bm25 is None:
            self._bm25 = BM25([s.text for s in self.segments])
        return self._bm25

    def ask(self, prompt: str, max_tokens: int = 256) -> str:
        return self.reasoner.complete(prompt, max_tokens=max_tokens).text


def bounded_reduce(items: list[Any], make_prompt: Callable[[str], str], ctx: UnitContext,
                   parse: Callable[[str], Any] = parse_value, depth: int = 0) -> Any:
    """Run an LLM unit on ``items``; if they do not fit in L tokens, reduce recursively.

    Items are packed into groups that fit, each group is reduced to a partial
    result, and the partial results are reduced again (a tree), up to
    ``ctx.max_recursion`` levels. At the cap, the input is truncated.
    """
    rendered = [render(x) for x in items]
    full = "\n".join(f"- {r}" for r in rendered) if rendered else "(empty set)"
    if count_tokens(full) <= ctx.L or depth >= ctx.max_recursion:
        return parse(ctx.ask(make_prompt(truncate_tokens(full, ctx.L))))
    groups: list[list[str]] = []
    cur: list[str] = []
    tok = 0
    for r in rendered:
        r = truncate_tokens(r, ctx.L)
        rt = count_tokens(r) + 2
        if cur and tok + rt > ctx.L:
            groups.append(cur)
            cur, tok = [], 0
        cur.append(r)
        tok += rt
    if cur:
        groups.append(cur)
    partials = [parse(ctx.ask(make_prompt("\n".join(f"- {r}" for r in g)))) for g in groups]
    partials = [p for p in partials if p is not None]
    return bounded_reduce(partials, make_prompt, ctx, parse, depth + 1)


# ------------------------------------------------------------------ unit specs


@dataclass
class Param:
    type: T
    required: bool = True
    literal_only: bool = False  # e.g. "k", "op", "rel": must be a literal, not a reference


@dataclass
class UnitSpec:
    name: str
    params: dict[str, Param]
    output: T
    primary: str  # parameter used when "input" is a bare string or reference
    map_param: str  # parameter bound to each element under Map
    run: Callable[[dict, UnitContext], Any]
    description: str = ""

    def signature(self) -> str:
        ps = ", ".join(f"{k}: {p.type.value}{'' if p.required else '?'}" for k, p in self.params.items())
        return f"{self.name}({ps}) -> {self.output.value}"


def _locate(a: dict, ctx: UnitContext) -> list[Segment]:
    segs: list[Segment] = a.get("segments") or ctx.segments
    if not isinstance(segs, list):
        segs = [segs]
    k = int(a.get("k") or ctx.locate_k)
    if len(segs) <= 1:
        return list(segs)
    query = str(a["query"])
    pos = {s.id: i for i, s in enumerate(ctx.segments)}
    bm = ctx.bm25().scores(query)
    ranked = sorted(segs, key=lambda s: (-bm[pos[s.id]], s.position))
    if ctx.locate_mode == "bm25":
        return sorted([s for s in ranked[:k] if bm[pos[s.id]] > 0] or ranked[:1], key=lambda s: s.position)
    # LLM selection over index lines. In hybrid mode only BM25 candidates are shown.
    cands = ranked[: 3 * k] if ctx.locate_mode == "hybrid" else sorted(segs, key=lambda s: s.position)
    lines = [ctx.index_lines[s.position] for s in cands]
    chosen: list[str] = []
    batch: list[str] = []
    tok = 0
    for line in lines + [None]:  # type: ignore[list-item]
        if line is None or (batch and tok + count_tokens(line) > ctx.L):
            out = ctx.ask(P.LOCATE_PROMPT.format(query=query, index="\n".join(batch)), 128)
            chosen += re.findall(r"seg\d+", out)
            batch, tok = [], 0
        if line is not None:
            batch.append(line)
            tok += count_tokens(line) + 1
    picked = [s for s in cands if s.id in set(chosen)]
    if not picked:  # fall back to retrieval so that READ still has something to read
        picked = [s for s in ranked[:k] if bm[pos[s.id]] > 0] or ranked[:1]
    return sorted(picked[: max(k, 1) * 2], key=lambda s: s.position)


def _read(a: dict, ctx: UnitContext) -> Any:
    seg: Segment = a["segment"]
    return parse_value(ctx.ask(P.READ_PROMPT.format(
        seg_id=seg.id, segment=truncate_tokens(seg.text, ctx.L), query=a["query"]), 128))


def _summarise(a: dict, ctx: UnitContext) -> Any:
    seg: Segment = a["segment"]
    return parse_value(ctx.ask(P.SUMMARISE_PROMPT.format(
        seg_id=seg.id, segment=truncate_tokens(seg.text, ctx.L), focus=a.get("focus") or ctx.question), 256))


def _retrieve(a: dict, ctx: UnitContext) -> Any:
    return parse_value(ctx.ask(P.RETRIEVE_PROMPT.format(query=a["query"]), 128))


def _compute(a: dict, ctx: UnitContext) -> float | None:
    expr = str(a["expr"])
    try:
        return safe_eval(expr)
    except Exception:
        pass
    values = a.get("values")
    out = ctx.ask(P.COMPUTE_PROMPT.format(
        expr=expr, values=truncate_tokens(render(values) if values is not None else "(see request)", ctx.L)), 128)
    try:
        return safe_eval(parse_tagged(out, "Expression").split("\n")[0])
    except Exception:
        return parse_number(parse_tagged(out, "Expression"))


_REL = {"<": operator.lt, "<=": operator.le, ">": operator.gt, ">=": operator.ge,
        "==": operator.eq, "=": operator.eq, "!=": operator.ne}


def _compare(a: dict, ctx: UnitContext) -> bool:
    rel = str(a.get("rel") or "==").strip()
    x, y = parse_number(a["a"]), parse_number(a["b"])
    if rel in _REL and x is not None and y is not None:
        return bool(_REL[rel](x, y))
    if rel in ("==", "=") and isinstance(a["a"], str) and isinstance(a["b"], str):
        if a["a"].strip().lower() == a["b"].strip().lower():
            return True
    return parse_bool(ctx.ask(P.COMPARE_PROMPT.format(
        a=truncate_tokens(render(a["a"]), ctx.L // 2), b=truncate_tokens(render(a["b"]), ctx.L // 2), rel=rel), 16))


_NOT_EMPTY = re.compile(r"not[\s_-]*(empty|none|null|∅)|non[\s_-]*empty|is not ∅|exists", re.I)


def _filter(a: dict, ctx: UnitContext) -> list:
    items = a["set"] if isinstance(a["set"], list) else [a["set"]]
    cond = str(a.get("condition") or "not empty")
    if _NOT_EMPTY.search(cond):
        return [x for x in items if x is not None and str(x).strip() and not _NONE_RE.match(str(x))]
    return [x for x in items if parse_bool(ctx.ask(P.FILTER_PROMPT.format(
        condition=cond, item=truncate_tokens(render(x), ctx.L)), 16))]


def _aggregate(a: dict, ctx: UnitContext) -> Any:
    items = a["set"] if isinstance(a["set"], list) else [a["set"]]
    items = [x for x in items if x is not None]
    op = str(a.get("op") or "list").strip()
    low = op.lower()
    if low == "count":
        return float(len(items))
    if low in ("list", "concat", "merge_list"):
        return items
    if low == "unique":
        seen, out = set(), []
        for x in items:
            key = render(x).strip().lower()
            if key not in seen:
                seen.add(key)
                out.append(x)
        return out
    nums = [parse_number(x) for x in items]
    if low in ("sum", "max", "min", "mean", "argmax", "argmin") and items and all(n is not None for n in nums):
        if low == "sum":
            return float(sum(nums))  # type: ignore[arg-type]
        if low == "max":
            return max(nums)
        if low == "min":
            return min(nums)
        if low == "mean":
            return float(sum(nums)) / len(nums)  # type: ignore[arg-type]
        i = max(range(len(nums)), key=lambda j: nums[j]) if low == "argmax" else \
            min(range(len(nums)), key=lambda j: nums[j])
        return items[i]
    # Anything else (or non-numeric items) is an LLM merge with bounded recursion.
    return bounded_reduce(items, lambda s: P.AGGREGATE_PROMPT.format(op=op, items=s), ctx)


def _infer(a: dict, ctx: UnitContext) -> Any:
    prem = a["premises"]
    items = prem if isinstance(prem, list) else [prem]
    q = a.get("question") or ctx.question
    return bounded_reduce(items, lambda s: P.INFER_PROMPT.format(premises=s, question=q), ctx)


def _verify(a: dict, ctx: UnitContext) -> bool:
    ev = a.get("evidence")
    ev_items = ev if isinstance(ev, list) else [ev]
    text = "\n".join(f"- {render(x)}" for x in ev_items)
    return parse_bool(ctx.ask(P.VERIFY_PROMPT.format(
        claim=truncate_tokens(render(a["claim"]), ctx.L // 4), evidence=truncate_tokens(text, ctx.L)), 16))


def _answer(a: dict, ctx: UnitContext) -> str:
    vals = a.get("values")
    items = vals if isinstance(vals, list) else [vals]
    hint = ""
    q = ctx.question
    if ctx.choices:
        hint = P.MC_FORMAT_HINT
        q = q + "\n" + "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(ctx.choices))
    q = truncate_tokens(q, ctx.L // 4)
    return bounded_reduce(items, lambda s: P.ANSWER_PROMPT.format(question=q, values=s, format_hint=hint),
                          ctx, parse=lambda t: parse_tagged(t, "Final answer"))


UNITS: dict[str, UnitSpec] = {u.name: u for u in [
    UnitSpec("LOCATE", {"query": Param(T.TEXT), "segments": Param(T.SEGMENTS, required=False),
                        "k": Param(T.NUMBER, required=False, literal_only=True)},
             T.SEGMENTS, "query", "query", _locate,
             "Select the segments likely to contain evidence. segments defaults to ALL."),
    UnitSpec("READ", {"query": Param(T.TEXT), "segment": Param(T.SEGMENT)}, T.VALUE, "query", "segment",
             _read, "Extract the requested information from one segment, or ∅ if absent."),
    UnitSpec("SUMMARISE", {"segment": Param(T.SEGMENT), "focus": Param(T.TEXT, required=False)}, T.TEXT,
             "focus", "segment", _summarise, "Compress one segment with respect to a focus."),
    UnitSpec("RETRIEVE", {"query": Param(T.TEXT)}, T.VALUE, "query", "query", _retrieve,
             "Recall world knowledge that is not in the context."),
    UnitSpec("COMPUTE", {"expr": Param(T.TEXT), "values": Param(T.VALUE, required=False)}, T.NUMBER,
             "expr", "values", _compute, "Arithmetic; evaluated by a calculator."),
    UnitSpec("COMPARE", {"a": Param(T.VALUE), "b": Param(T.VALUE),
                         "rel": Param(T.TEXT, required=False, literal_only=True)}, T.BOOL, "a", "a", _compare,
             "Compare two values with rel in <, <=, >, >=, ==, != or a word relation."),
    UnitSpec("FILTER", {"set": Param(T.SET), "condition": Param(T.TEXT, required=False)}, T.SET, "set",
             "set", _filter, "Keep the items that satisfy the condition ('not empty' removes ∅)."),
    UnitSpec("AGGREGATE", {"set": Param(T.SET), "op": Param(T.TEXT, required=False, literal_only=True)},
             T.VALUE, "set", "set", _aggregate,
             "op in count, sum, mean, max, min, argmax, argmin, list, unique, or a free-text merge instruction."),
    UnitSpec("INFER", {"premises": Param(T.VALUE), "question": Param(T.TEXT, required=False)}, T.VALUE,
             "premises", "premises", _infer, "One deduction step from the premises."),
    UnitSpec("VERIFY", {"claim": Param(T.TEXT), "evidence": Param(T.VALUE, required=False)}, T.BOOL,
             "claim", "claim", _verify, "Check whether the evidence supports the claim."),
    UnitSpec("ANSWER", {"values": Param(T.VALUE)}, T.TEXT, "values", "values", _answer,
             "Format the final answer to the original question."),
]}


def unit_catalogue() -> str:
    """Human/LLM-readable list of units with signatures, for the decomposer prompt."""
    return "\n".join(f"- {u.signature()}: {u.description}" for u in UNITS.values())
