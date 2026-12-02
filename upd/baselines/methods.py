"""Baselines, all using the same reasoner as UPD.

* FullContext: direct answering or CoT over the whole input (middle-truncated to
  the reasoner's window), optionally with Self-Consistency.
* RAG: BM25 top-k segments from the same segmentation, then CoT.
* ChainOfAgents: sequential workers over L-token chunks plus a manager
  [Zhang et al., 2024]; prompts adapted from the paper's description.
* LeastToMost: sub-questions first, then sequential answering over the full
  (truncated) context [Zhou et al., 2023].
* FreeFormDecomposition: untyped sub-questions answered with bounded retrieval;
  this is both the "untyped units" ablation and a Divide-or-Conquer-style baseline.
* ExternalMethod: adapter for methods with their own official code (ReadAgent,
  GraphReader, Recursive Language Models). It runs a user-supplied command.
"""

from __future__ import annotations

import json
import subprocess
import time
from collections import Counter

from .. import prompts as P
from ..answers import extract_choice, extract_final
from ..data.schema import Example, Prediction
from ..eval.metrics import normalize_answer
from ..llm import LLM, TrackedLLM
from ..retrieval import BM25
from ..segmentation import extractive_summary, segment_context
from ..tokens import count_tokens, truncate_middle, truncate_tokens


def _question_with_choices(ex: Example) -> tuple[str, str]:
    if not ex.choices:
        return ex.question, ""
    q = ex.question + "\n" + "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(ex.choices))
    return q, P.MC_FORMAT_HINT


def _finish(ex: Example, raw: str, llm: TrackedLLM, t0: float, **extra) -> Prediction:
    final = extract_final(raw)
    ans = extract_choice(final or raw, len(ex.choices)) if ex.choices else final
    u = llm.tracker.usage.as_dict()
    return Prediction(ans, raw, {"reasoner": u, "calls": u["calls"], "total_tokens": u["total_tokens"]},
                      time.time() - t0, extra=extra)


class FullContext:
    def __init__(self, reasoner: LLM, window: int = 131072, cot: bool = True, n_samples: int = 1,
                 temperature: float = 0.7, max_new_tokens: int = 1024):
        self.reasoner, self.window, self.cot = reasoner, window, cot
        self.n_samples, self.temperature, self.max_new_tokens = n_samples, temperature, max_new_tokens
        self.name = ("cot" if cot else "direct") + (f"_sc{n_samples}" if n_samples > 1 else "")

    def answer(self, ex: Example) -> Prediction:
        t0 = time.time()
        llm = TrackedLLM(self.reasoner, name="reasoner")
        q, hint = _question_with_choices(ex)
        budget = self.window - self.max_new_tokens - count_tokens(q) - 200
        ctx = ex.context_text()
        truncated = count_tokens(ctx) > budget
        ctx = truncate_middle(ctx, budget)
        tmpl = P.COT_PROMPT if self.cot else P.DIRECT_PROMPT
        prompt = tmpl.format(context=ctx, question=q, format_hint=hint)
        if self.n_samples == 1:
            raw = llm.complete(prompt, max_tokens=self.max_new_tokens).text
            return _finish(ex, raw, llm, t0, truncated=truncated)
        outs = [llm.complete(prompt, max_tokens=self.max_new_tokens, temperature=self.temperature).text
                for _ in range(self.n_samples)]
        finals = [extract_choice(extract_final(o), len(ex.choices)) if ex.choices else extract_final(o)
                  for o in outs]
        votes = Counter(normalize_answer(f) for f in finals if f)
        best = votes.most_common(1)[0][0] if votes else ""
        chosen = next((o for o, f in zip(outs, finals) if normalize_answer(f) == best), outs[0])
        return _finish(ex, chosen, llm, t0, truncated=truncated, votes=dict(votes))


class RAG:
    def __init__(self, reasoner: LLM, L: int = 4096, k: int = 5, max_new_tokens: int = 1024):
        self.reasoner, self.L, self.k, self.max_new_tokens = reasoner, L, k, max_new_tokens
        self.name = f"rag_k{k}"

    def answer(self, ex: Example) -> Prediction:
        t0 = time.time()
        llm = TrackedLLM(self.reasoner, name="reasoner")
        seg = segment_context(ex.context if ex.context else ex.question, L=self.L,
                              summarise=lambda t: extractive_summary(t, 30))
        bm = BM25([s.text for s in seg.segments])
        top = sorted(bm.top_k(ex.question, self.k))
        ctx = "\n\n".join(f"[{seg.segments[i].id}]\n{seg.segments[i].text}" for i in top)
        q, hint = _question_with_choices(ex)
        raw = llm.complete(P.COT_PROMPT.format(context=ctx, question=q, format_hint=hint),
                           max_tokens=self.max_new_tokens).text
        return _finish(ex, raw, llm, t0, retrieved=[seg.segments[i].id for i in top])


class ChainOfAgents:
    def __init__(self, reasoner: LLM, L: int = 4096, max_new_tokens: int = 1024):
        self.reasoner, self.L, self.max_new_tokens = reasoner, L, max_new_tokens
        self.name = "chain_of_agents"

    def answer(self, ex: Example) -> Prediction:
        t0 = time.time()
        llm = TrackedLLM(self.reasoner, name="reasoner")
        seg = segment_context(ex.context if ex.context else ex.question, L=self.L, overlap=0.0,
                              summarise=lambda t: "")
        q, hint = _question_with_choices(ex)
        cu = ""
        for s in seg.segments:
            cu = llm.complete(P.COA_WORKER_PROMPT.format(chunk=s.text, previous=cu or "(none)", question=q),
                              max_tokens=self.max_new_tokens).text.strip()
            cu = truncate_tokens(cu, self.max_new_tokens)
        raw = llm.complete(P.COA_MANAGER_PROMPT.format(summary=cu, question=q, format_hint=hint),
                           max_tokens=self.max_new_tokens).text
        return _finish(ex, raw, llm, t0, n_workers=seg.n_segments)


class LeastToMost:
    def __init__(self, reasoner: LLM, window: int = 131072, max_new_tokens: int = 512, max_subq: int = 6):
        self.reasoner, self.window, self.max_new_tokens, self.max_subq = reasoner, window, max_new_tokens, max_subq
        self.name = "least_to_most"

    def answer(self, ex: Example) -> Prediction:
        t0 = time.time()
        llm = TrackedLLM(self.reasoner, name="reasoner")
        subqs = [s.strip(" -*0123456789.)") for s in llm.complete(
            P.L2M_DECOMPOSE_PROMPT.format(question=ex.question), max_tokens=256).text.split("\n") if s.strip()]
        subqs = [s for s in subqs if s][: self.max_subq]
        ctx = truncate_middle(ex.context_text(), self.window - 4 * self.max_new_tokens - 1000)
        history: list[str] = []
        for sq in subqs:
            a = extract_final(llm.complete(P.SUBQ_ANSWER_PROMPT.format(
                context=ctx, history="\n".join(history) or "(none)", subq=sq), max_tokens=self.max_new_tokens).text)
            history.append(f"Q: {sq}\nA: {a}")
        q, hint = _question_with_choices(ex)
        raw = llm.complete(P.COT_PROMPT.format(
            context=ctx + "\n\nAnswered sub-questions:\n" + "\n".join(history), question=q, format_hint=hint),
            max_tokens=self.max_new_tokens).text
        return _finish(ex, raw, llm, t0, subquestions=subqs)


class FreeFormDecomposition:
    """Untyped sub-questions (no unit grammar), each answered from BM25-located segments within L tokens."""

    def __init__(self, reasoner: LLM, decomposer_llm: LLM | None = None, L: int = 4096, k: int = 3,
                 max_subq: int = 6, max_new_tokens: int = 512):
        self.reasoner, self.decomposer_llm = reasoner, decomposer_llm or reasoner
        self.L, self.k, self.max_subq, self.max_new_tokens = L, k, max_subq, max_new_tokens
        self.name = "freeform_decomposition"

    def answer(self, ex: Example) -> Prediction:
        t0 = time.time()
        llm = TrackedLLM(self.reasoner, name="reasoner")
        dec = TrackedLLM(self.decomposer_llm, name="decomposer")
        seg = segment_context(ex.context if ex.context else ex.question, L=self.L,
                              summarise=lambda t: extractive_summary(t, 30))
        subqs = [s.strip(" -*0123456789.)") for s in dec.complete(
            P.FREEFORM_DECOMPOSE_PROMPT.format(question=ex.question, index=truncate_tokens(seg.top_index, self.L)),
            max_tokens=256).text.split("\n") if s.strip()]
        subqs = [s for s in subqs if s][: self.max_subq]
        bm = BM25([s.text for s in seg.segments])
        history: list[str] = []
        per = max(1, self.L // max(self.k, 1))
        for sq in subqs:
            top = sorted(bm.top_k(sq + " " + " ".join(history[-2:]), self.k))
            ctx = "\n\n".join(truncate_tokens(seg.segments[i].text, per) for i in top)
            a = extract_final(llm.complete(P.SUBQ_ANSWER_PROMPT.format(
                context=ctx, history="\n".join(history) or "(none)", subq=sq), max_tokens=self.max_new_tokens).text)
            history.append(f"Q: {sq}\nA: {a}")
        q, hint = _question_with_choices(ex)
        raw = llm.complete(P.ANSWER_PROMPT.format(
            question=q, values=truncate_tokens("\n".join(history), self.L), format_hint=hint), max_tokens=256).text
        pred = _finish(ex, raw, llm, t0, subquestions=subqs)
        du = dec.tracker.usage.as_dict()
        pred.usage["decomposer"] = du
        pred.usage["calls"] += du["calls"]
        pred.usage["total_tokens"] += du["total_tokens"]
        return pred


class ExternalMethod:
    """Runs an external implementation once per example.

    The command receives the example as JSON on stdin and must print a JSON
    object ``{"answer": ..., "usage": {...}}`` on stdout. Use this to wrap the
    official code of ReadAgent, GraphReader or Recursive Language Models,
    configured to call the same reasoner endpoint.
    """

    def __init__(self, name: str, command: list[str], timeout: float = 3600.0):
        self.name, self.command, self.timeout = name, command, timeout

    def answer(self, ex: Example) -> Prediction:
        t0 = time.time()
        p = subprocess.run(self.command, input=json.dumps(ex.to_dict()), capture_output=True, text=True,
                           timeout=self.timeout, check=False)
        if p.returncode != 0:
            return Prediction("", p.stdout, {}, time.time() - t0, error=p.stderr[-2000:])
        out = json.loads(p.stdout.strip().splitlines()[-1])
        raw = str(out.get("answer", ""))
        ans = extract_choice(raw, len(ex.choices)) if ex.choices else raw
        return Prediction(ans, raw, out.get("usage", {}), time.time() - t0)
