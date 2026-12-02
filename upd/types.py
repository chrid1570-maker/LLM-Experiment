"""The type system for unit prompts (design §2.1–2.3).

Static types are used to validate plans before execution; runtime values are
plain Python objects (Segment, list, float, bool, str, or None for ∅).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class T(str, Enum):
    SEGMENT = "Segment"
    SEGMENTS = "Set<Segment>"
    TEXT = "Text"
    NUMBER = "Number"
    ENTITY = "Entity"
    BOOL = "Bool"
    SET = "Set"
    VALUE = "Value"  # any non-segment value (Text, Number, Entity, Bool, Set); may be ∅


# dst type -> source types that may be passed to it
_ASSIGNABLE: dict[T, set[T]] = {
    T.SEGMENT: {T.SEGMENT},
    T.SEGMENTS: {T.SEGMENTS},
    T.TEXT: {T.TEXT, T.ENTITY, T.NUMBER, T.BOOL, T.VALUE, T.SET},  # anything can be rendered as text
    T.NUMBER: {T.NUMBER, T.VALUE},
    T.ENTITY: {T.ENTITY, T.TEXT, T.VALUE},
    T.BOOL: {T.BOOL, T.VALUE},
    T.SET: {T.SET, T.SEGMENTS},
    T.VALUE: {T.TEXT, T.ENTITY, T.NUMBER, T.BOOL, T.SET, T.VALUE},
}


def is_assignable(src: T, dst: T) -> bool:
    return src in _ASSIGNABLE[dst]


def element_type(t: T) -> T:
    """Type of one element when ``Map`` iterates over a value of type ``t``."""
    if t == T.SEGMENTS:
        return T.SEGMENT
    if t in (T.SET, T.VALUE):
        return T.VALUE
    raise TypeError(f"cannot map over a value of type {t.value}")


@dataclass
class Segment:
    """A slice of the context of at most L tokens (design §3.1)."""

    id: str
    text: str
    doc_id: int
    position: int  # 0-based index in the full segment list
    start_char: int  # offset in the concatenated context
    end_char: int
    heading: str = ""
    summary: str = ""
    n_tokens: int = 0
    meta: dict = field(default_factory=dict)

    def index_line(self, total: int) -> str:
        head = f" | {self.heading}" if self.heading else ""
        return f"{self.id} [doc {self.doc_id}, pos {self.position + 1}/{total}{head}] {self.summary}"

    def __hash__(self) -> int:
        return hash(self.id)


def runtime_type(v: Any) -> T:
    if isinstance(v, Segment):
        return T.SEGMENT
    if isinstance(v, bool):
        return T.BOOL
    if isinstance(v, (int, float)):
        return T.NUMBER
    if isinstance(v, (list, tuple, set)):
        if v and all(isinstance(x, Segment) for x in v):
            return T.SEGMENTS
        return T.SET
    return T.TEXT


def render(v: Any, max_items: int | None = None) -> str:
    """Render a runtime value as text for inclusion in a prompt."""
    if v is None:
        return "∅"
    if isinstance(v, Segment):
        return f"[{v.id}] {v.text}"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, float):
        return f"{v:g}"
    if isinstance(v, dict):
        return "; ".join(f"{k}: {render(x)}" for k, x in v.items())
    if isinstance(v, (list, tuple, set)):
        items = list(v)
        if max_items is not None:
            items = items[:max_items]
        return "\n".join(f"- {render(x)}" for x in items) if items else "(empty set)"
    return str(v)
