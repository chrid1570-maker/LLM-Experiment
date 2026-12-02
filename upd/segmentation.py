"""Layer A: deterministic context segmentation and hierarchical indexing (design §3.1)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Sequence

from .tokens import count_tokens, truncate_tokens
from .types import Segment


@dataclass
class Document:
    text: str
    title: str = ""


@dataclass
class IndexLevel:
    entries: list[str]
    # For levels above 0: which level-0 segment positions each entry covers.
    spans: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class SegmentedContext:
    segments: list[Segment]
    levels: list[IndexLevel]  # levels[0] = one line per segment; last = top level
    total_tokens: int

    @property
    def top_index(self) -> str:
        return "\n".join(self.levels[-1].entries)

    @property
    def n_segments(self) -> int:
        return len(self.segments)

    def by_id(self, sid: str) -> Segment:
        for s in self.segments:
            if s.id == sid:
                return s
        raise KeyError(sid)


_SENT_RE = re.compile(r"(?<=[.!?。！？])\s+")


def _split_units(text: str, max_tokens: int) -> list[str]:
    """Split ``text`` into pieces of at most ``max_tokens`` along natural boundaries.

    Order of preference: paragraph, then sentence, then word.
    """
    out: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if count_tokens(para) <= max_tokens:
            out.append(para)
            continue
        for sent in _SENT_RE.split(para):
            if count_tokens(sent) <= max_tokens:
                out.append(sent)
                continue
            words, cur = sent.split(" "), ""
            for w in words:
                cand = f"{cur} {w}" if cur else w
                if count_tokens(cand) > max_tokens and cur:
                    out.append(cur)
                    cand = w
                if count_tokens(cand) > max_tokens:  # a single huge "word"
                    while count_tokens(cand) > max_tokens:
                        piece = truncate_tokens(cand, max_tokens)
                        out.append(piece)
                        cand = cand[len(piece):]
                cur = cand
            if cur:
                out.append(cur)
    return out


def _heading(doc: Document, first_piece: str) -> str:
    if doc.title:
        return doc.title[:80]
    line = first_piece.split("\n", 1)[0].strip()
    if 0 < len(line) <= 80 and not line.endswith((".", "?", "!")):
        return line
    return ""


def extractive_summary(text: str, max_tokens: int = 30) -> str:
    """Cheap summary: the first sentence, truncated. Used in tests and as a fallback."""
    first = _SENT_RE.split(text.strip(), maxsplit=1)[0].replace("\n", " ")
    return truncate_tokens(first, max_tokens)


SummaryFn = Callable[[str], str]


def segment_context(
    context: str | Sequence[Document],
    L: int = 4096,
    overlap: float = 0.10,
    summary_tokens: int = 30,
    summarise: SummaryFn | None = None,
    index_budget: int | None = None,
) -> SegmentedContext:
    """Split a context into segments of at most ``L`` tokens and build its index.

    ``summarise`` maps segment text to a short summary; it defaults to an
    extractive summary (no LLM call). Pass an LLM-backed function for the
    experiments (see :func:`llm_summariser`).
    """
    docs = [Document(context)] if isinstance(context, str) else list(context)
    summarise = summarise or (lambda t: extractive_summary(t, summary_tokens))
    index_budget = index_budget or L
    overlap_tokens = int(L * overlap)
    body_budget = L - overlap_tokens

    segments: list[Segment] = []
    offset = 0
    for d_i, doc in enumerate(docs):
        pieces = _split_units(doc.text, body_budget)
        chunks: list[str] = []
        cur: list[str] = []
        cur_tok = 0
        for p in pieces:
            pt = count_tokens(p)
            if cur and cur_tok + pt > body_budget:
                chunks.append("\n\n".join(cur))
                cur, cur_tok = [], 0
            cur.append(p)
            cur_tok += pt + 1
        if cur:
            chunks.append("\n\n".join(cur))
        prev_tail = ""
        for c_i, chunk in enumerate(chunks):
            text = (prev_tail + "\n\n" + chunk) if prev_tail else chunk
            if count_tokens(text) > L:  # never exceed L, even with overlap
                text = chunk
            start = doc.text.find(chunk[:50]) if chunk else 0
            seg = Segment(
                id=f"seg{len(segments) + 1:03d}", text=text, doc_id=d_i,
                position=len(segments), start_char=offset + max(0, start),
                end_char=offset + max(0, start) + len(chunk),
                heading=_heading(doc, chunk) if c_i == 0 else (doc.title[:80] if doc.title else ""),
                n_tokens=count_tokens(text))
            segments.append(seg)
            # Overlap: the tail of this chunk is prepended to the next one.
            if overlap_tokens:
                tail_words, tail = chunk.split(" "), ""
                for w in reversed(tail_words):
                    cand = f"{w} {tail}" if tail else w
                    if count_tokens(cand) > overlap_tokens:
                        break
                    tail = cand
                prev_tail = tail
        offset += len(doc.text) + 2

    for s in segments:
        s.summary = truncate_tokens(summarise(s.text).replace("\n", " ").strip(), summary_tokens)

    total = len(segments)
    levels = [IndexLevel([s.index_line(total) for s in segments],
                         [(s.position, s.position) for s in segments])]
    levels.extend(_build_hierarchy(levels[0], index_budget, summarise, summary_tokens))
    return SegmentedContext(segments, levels, sum(count_tokens(d.text) for d in docs))


def _build_hierarchy(level0: IndexLevel, budget: int, summarise: SummaryFn,
                     summary_tokens: int, max_levels: int = 8) -> list[IndexLevel]:
    """Group index entries into blocks until the top level fits in ``budget`` tokens."""
    levels: list[IndexLevel] = []
    cur = level0
    while count_tokens("\n".join(cur.entries)) > budget and len(levels) < max_levels:
        # Pack consecutive entries into blocks that each fit in the budget.
        blocks: list[list[int]] = []
        block: list[int] = []
        tok = 0
        for i, e in enumerate(cur.entries):
            et = count_tokens(e) + 1
            if block and tok + et > budget:
                blocks.append(block)
                block, tok = [], 0
            block.append(i)
            tok += et
        if block:
            blocks.append(block)
        if len(blocks) == len(cur.entries):  # cannot compress further
            break
        # Ensure the next level is smaller: merge blocks pairwise if needed.
        entries, spans = [], []
        for b_i, b in enumerate(blocks):
            lo, hi = cur.spans[b[0]][0], cur.spans[b[-1]][1]
            text = "\n".join(cur.entries[j] for j in b)
            summ = truncate_tokens(summarise(text).replace("\n", " "), summary_tokens * 2)
            entries.append(f"blk{len(levels) + 1}.{b_i + 1:03d} (seg{lo + 1:03d}–seg{hi + 1:03d}) {summ}")
            spans.append((lo, hi))
        cur = IndexLevel(entries, spans)
        levels.append(cur)
    return levels


def llm_summariser(llm, max_tokens: int = 30) -> SummaryFn:
    """Return a summary function backed by an LLM (one call per segment/block)."""
    from .prompts import SUMMARY_PROMPT

    def fn(text: str) -> str:
        return llm.complete(SUMMARY_PROMPT.format(text=text, n=max_tokens),
                            max_tokens=max_tokens * 2).text.strip()
    return fn


def split_prompt(prompt: str, max_instruction_tokens: int = 512) -> tuple[str, str]:
    """Separate a raw prompt into (instruction, context) when no split is given.

    Heuristic: the last paragraph is the instruction if it is short; the rest is
    context. Benchmarks normally provide the split explicitly, so this is only
    a fallback for free-form prompts.
    """
    parts = [p for p in re.split(r"\n\s*\n", prompt.strip()) if p.strip()]
    if len(parts) <= 1:
        return prompt.strip(), ""
    instr = parts[-1]
    if count_tokens(instr) > max_instruction_tokens:
        return truncate_tokens(instr, max_instruction_tokens), "\n\n".join(parts)
    return instr, "\n\n".join(parts[:-1])
