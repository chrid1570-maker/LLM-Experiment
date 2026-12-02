"""Plans: JSON DAGs of unit prompts (design §2.4), with parsing and static validation.

Plan format::

    {"steps": [
        {"id": "s1", "unit": "LOCATE", "input": {"query": "...", "segments": "ALL"}},
        {"id": "s2", "unit": "READ", "map": "#s1", "input": {"query": "..."}},
        {"id": "s3", "unit": "ANSWER", "input": "#s2"}
    ]}

* ``input`` is a dict of parameters, or a bare string/reference for the unit's
  primary parameter.
* ``"#sN"`` refers to step sN's output; references inside longer strings are
  substituted as text. ``"ALL"`` means all segments. ``"#item"`` is the
  current element under ``map``.
* ``map`` (optional) applies the unit to every element of a set (``"ALL"`` maps
  over every segment); the element is
  bound to the unit's map parameter unless ``#item`` is used explicitly.
* ``when`` (optional) is a reference to a Bool step; the step runs only if it
  is true (``unless`` is the negation). This implements the Conditional operator.
* The plan's result is the output of its last ``ANSWER`` step.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .types import T, element_type, is_assignable
from .units import UNITS

REF_RE = re.compile(r"#(s\d+|item)\b")
FULL_REF_RE = re.compile(r"^\s*#(s\d+|item)\s*$")


@dataclass
class Step:
    id: str
    unit: str
    input: dict[str, Any]
    map: str | None = None
    when: str | None = None
    unless: str | None = None

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"id": self.id, "unit": self.unit, "input": self.input}
        for k in ("map", "when", "unless"):
            if getattr(self, k):
                d[k] = getattr(self, k)
        return d


@dataclass
class Plan:
    steps: list[Step]
    raw: str = ""
    extra: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps({"steps": [s.to_dict() for s in self.steps]}, ensure_ascii=False)

    def answer_step(self) -> Step | None:
        for s in reversed(self.steps):
            if s.unit == "ANSWER":
                return s
        return None

    def __len__(self) -> int:
        return len(self.steps)


class PlanParseError(ValueError):
    pass


def extract_json(text: str) -> dict:
    """Extract the first balanced JSON object from model output (tolerates code fences)."""
    text = re.sub(r"```(?:json)?", "", text)
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
                continue
            if c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find("{", start + 1)
    raise PlanParseError("no valid JSON object found in decomposer output")


def parse_plan(text_or_obj: str | dict) -> Plan:
    obj = extract_json(text_or_obj) if isinstance(text_or_obj, str) else text_or_obj
    raw = text_or_obj if isinstance(text_or_obj, str) else json.dumps(text_or_obj)
    steps_raw = obj.get("steps")
    if not isinstance(steps_raw, list) or not steps_raw:
        raise PlanParseError("plan has no 'steps' list")
    steps: list[Step] = []
    for i, s in enumerate(steps_raw):
        if not isinstance(s, dict):
            raise PlanParseError(f"step {i} is not an object")
        unit = str(s.get("unit", "")).upper()
        sid = str(s.get("id") or f"s{i + 1}")
        inp = s.get("input", {})
        if not isinstance(inp, dict):
            spec = UNITS.get(unit)
            inp = {spec.primary if spec else "input": inp}
        steps.append(Step(sid, unit, inp, s.get("map"), s.get("when"), s.get("unless")))
    return Plan(steps, raw=raw, extra={k: v for k, v in obj.items() if k != "steps"})


def _refs(v: Any) -> list[str]:
    if isinstance(v, str):
        return [m for m in REF_RE.findall(v)]
    if isinstance(v, dict):
        return [r for x in v.values() for r in _refs(x)]
    if isinstance(v, list):
        return [r for x in v for r in _refs(x)]
    return []


def topo_levels(plan: Plan) -> list[list[Step]]:
    """Group steps into levels whose members depend only on earlier levels."""
    ids = {s.id: s for s in plan.steps}
    deps = {s.id: {r for r in _refs(s.input) + _refs(s.map or "") + _refs(s.when or "") +
                   _refs(s.unless or "") if r != "item"} for s in plan.steps}
    for sid, d in deps.items():
        missing = d - ids.keys()
        if missing:
            raise PlanParseError(f"step {sid} references undefined step(s): {sorted(missing)}")
    levels: list[list[Step]] = []
    done: set[str] = set()
    remaining = [s.id for s in plan.steps]
    while remaining:
        ready = [i for i in remaining if deps[i] <= done]
        if not ready:
            raise PlanParseError(f"cycle among steps {remaining}")
        levels.append([ids[i] for i in ready])
        done |= set(ready)
        remaining = [i for i in remaining if i not in done]
    return levels


def output_type(step: Step) -> T:
    spec = UNITS[step.unit]
    return T.SET if step.map else spec.output


def validate(plan: Plan) -> list[str]:
    """Return a list of static errors (empty if the plan is valid)."""
    errors: list[str] = []
    seen: set[str] = set()
    for s in plan.steps:
        if s.id in seen:
            errors.append(f"duplicate step id {s.id}")
        seen.add(s.id)
        if s.unit not in UNITS:
            errors.append(f"{s.id}: unknown unit '{s.unit}'")
    if errors:
        return errors
    try:
        topo_levels(plan)
    except PlanParseError as e:
        return [str(e)]
    by_id = {s.id: s for s in plan.steps}

    def type_of(v: Any, item_t: T | None) -> T:
        if isinstance(v, str):
            m = FULL_REF_RE.match(v)
            if m:
                r = m.group(1)
                if r == "item":
                    return item_t or T.VALUE
                return output_type(by_id[r])
            if v.strip().upper() == "ALL":
                return T.SEGMENTS
            return T.TEXT
        if isinstance(v, bool):
            return T.BOOL
        if isinstance(v, (int, float)):
            return T.NUMBER
        if isinstance(v, list):
            return T.SET
        return T.TEXT

    for s in plan.steps:
        spec = UNITS[s.unit]
        item_t: T | None = None
        if s.map and str(s.map).strip().upper() == "ALL":
            item_t = T.SEGMENT
        elif s.map:
            m = FULL_REF_RE.match(str(s.map))
            if not m or m.group(1) == "item":
                errors.append(f"{s.id}: map must reference a step, got {s.map!r}")
                continue
            src_t = output_type(by_id[m.group(1)])
            try:
                item_t = element_type(src_t)
            except TypeError as e:
                errors.append(f"{s.id}: {e}")
                continue
        for k in s.input:
            if k not in spec.params:
                errors.append(f"{s.id}: {s.unit} has no parameter '{k}' (signature {spec.signature()})")
        uses_item = "item" in _refs(s.input)
        for name, p in spec.params.items():
            bound_by_map = s.map and name == spec.map_param and not uses_item and name not in s.input
            if bound_by_map:
                if not is_assignable(item_t, p.type):  # type: ignore[arg-type]
                    errors.append(f"{s.id}: map element of type {item_t.value} "  # type: ignore[union-attr]
                                  f"cannot bind to {name}: {p.type.value}")
                continue
            if name not in s.input:
                if p.required and not (name == "segments"):
                    errors.append(f"{s.id}: missing required parameter '{name}'")
                continue
            v = s.input[name]
            if p.literal_only and isinstance(v, str) and REF_RE.search(v):
                errors.append(f"{s.id}: parameter '{name}' must be a literal")
                continue
            t = type_of(v, item_t)
            if not is_assignable(t, p.type):
                errors.append(f"{s.id}: parameter '{name}' expects {p.type.value}, got {t.value}")
        for cond in (s.when, s.unless):
            if cond:
                m = FULL_REF_RE.match(str(cond))
                if not m or m.group(1) == "item" or output_type(by_id[m.group(1)]) != T.BOOL:
                    errors.append(f"{s.id}: when/unless must reference a Bool step")
    if plan.answer_step() is None:
        errors.append("plan has no ANSWER step")
    return errors

