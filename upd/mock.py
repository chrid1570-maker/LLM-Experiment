"""A heuristic mock LLM so the whole pipeline can run offline (tests, smoke runs).

It is NOT a model of reasoning ability; it only produces well-formed outputs
for each prompt template (e.g. READ returns the best-matching sentence) so
that code paths, accounting and reports can be exercised without a GPU.
"""

from __future__ import annotations

import json
import re

from .llm import MockLLM
from .retrieval import BM25, tokenize


def _section(prompt: str, start: str, end: str | None = None) -> str:
    i = prompt.find(start)
    if i < 0:
        return ""
    s = prompt[i + len(start):]
    if end:
        j = s.find(end)
        if j >= 0:
            s = s[:j]
    return s.strip()


def _best_sentence(text: str, query: str) -> str | None:
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]
    if not sents:
        return None
    bm = BM25(sents)
    sc = bm.scores(query)
    i = max(range(len(sents)), key=lambda j: sc[j])
    return sents[i] if sc[i] > 0 else None


def _respond(prompt: str, system: str | None) -> str:
    if system and "You are a decomposer" in system:
        q = _section(prompt.split("### Task")[-1], "Question:", "\nIndex")
        n = re.search(r"Index \((\d+) segment", prompt.split("### Task")[-1])
        many = n and int(n.group(1)) > 1
        steps = []
        if many:
            steps.append({"id": "s1", "unit": "LOCATE", "input": {"query": q, "segments": "ALL"}})
            steps.append({"id": "s2", "unit": "READ", "map": "#s1", "input": {"query": q}})
        else:
            steps.append({"id": "s1", "unit": "READ", "map": "ALL", "input": {"query": q}})
            steps.append({"id": "s2", "unit": "FILTER", "input": {"set": "#s1", "condition": "not empty"}})
        steps.append({"id": "s3", "unit": "ANSWER", "input": "#s2"})
        return json.dumps({"steps": steps})
    if prompt.startswith("You are given one segment"):  # READ
        seg = _section(prompt, "Segment [", "\n\nRequest:")
        seg = seg.split("]:", 1)[-1]
        req = _section(prompt, "Request:")
        s = _best_sentence(seg, req)
        return f"Answer: {s}" if s else "Answer: NONE"
    if prompt.startswith("Below is an index of segments"):  # LOCATE
        q = set(tokenize(_section(prompt, "Query:", "\n\nIndex:")))
        ids = [m.group(1) for line in _section(prompt, "Index:", "\n\nRelevant IDs").split("\n")
               if (m := re.match(r"(seg\d+)", line)) and q & set(tokenize(line))]
        return ", ".join(ids) or "NONE"
    if prompt.startswith("Answer the question using the intermediate results"):  # ANSWER
        vals = _section(prompt, "Intermediate results:", "\n\nGive a short final answer")
        first = next((v.lstrip("- ").strip() for v in vals.split("\n") if v.strip() and v.strip() != "∅"), "")
        return f"Final answer: {first}"
    if "Final answer" in prompt:
        return "Final answer: unknown"
    if "Answer: true" in prompt:
        return "Answer: true"
    if prompt.startswith("Summarise") or "summary" in prompt.lower():
        body = prompt.split("Text:")[-1].strip() if "Text:" in prompt else prompt[-400:]
        return " ".join(body.split()[:20])
    return "Answer: NONE"


def heuristic_mock_llm() -> MockLLM:
    return MockLLM(_respond)
