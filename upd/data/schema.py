"""Common example and prediction formats shared by all benchmarks and methods."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from ..segmentation import Document
from ..tokens import count_tokens


@dataclass
class Example:
    id: str
    dataset: str
    question: str  # the instruction
    context: str | list[Document]  # empty string for short, context-free prompts
    answers: list[str]  # one or more acceptable gold answers
    choices: list[str] | None = None  # multiple-choice options (gold answer is a letter)
    metric: str = "em"  # em | f1 | mc | contains | judge
    meta: dict[str, Any] = field(default_factory=dict)
    # Optional supervision:
    gold_decomposition: list[str] | None = None
    evidence: list[str] | None = None  # gold supporting texts (used for LOCATE recall)

    def context_text(self) -> str:
        if isinstance(self.context, str):
            return self.context
        return "\n\n".join((f"{d.title}\n{d.text}" if d.title else d.text) for d in self.context)

    @property
    def n_tokens(self) -> int:
        return self.meta.get("n_tokens") or count_tokens(self.context_text()) + count_tokens(self.question)

    def to_dict(self) -> dict:
        d = asdict(self)
        if not isinstance(self.context, str):
            d["context"] = [{"title": x.title, "text": x.text} for x in self.context]
        return d

    @staticmethod
    def from_dict(d: dict) -> "Example":
        ctx = d.get("context", "")
        if isinstance(ctx, list):
            ctx = [Document(x.get("text", ""), x.get("title", "")) for x in ctx]
        return Example(
            id=str(d["id"]), dataset=d.get("dataset", ""), question=d["question"], context=ctx,
            answers=list(d.get("answers") or []), choices=d.get("choices"), metric=d.get("metric", "em"),
            meta=d.get("meta") or {}, gold_decomposition=d.get("gold_decomposition"),
            evidence=d.get("evidence"))


@dataclass
class Prediction:
    answer: str
    raw: str = ""
    usage: dict[str, Any] = field(default_factory=dict)
    seconds: float = 0.0
    error: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)  # plan, trace, replans, ...
