"""The full UPD system: segment → decompose → validate → execute → (re-plan) → answer."""

from __future__ import annotations

import time
from dataclasses import asdict

from .answers import extract_choice
from .data.schema import Example, Prediction
from .decomposer import LLMDecomposer, MapReduceDecomposer
from .executor import ExecutionError, Executor
from .llm import LLM, TrackedLLM
from .plan import Plan
from .segmentation import extractive_summary, llm_summariser, segment_context
from .units import UnitContext

# Room for the unit prompt template, the query and rendered inputs on top of the
# L-token context slice. The hard limit protects the "bounded" property.
PROMPT_OVERHEAD_TOKENS = 1536


class UPDSystem:
    name = "upd"

    def __init__(self, reasoner: LLM, decomposer: LLMDecomposer | MapReduceDecomposer, *,
                 L: int = 4096, overlap: float = 0.10, summary: str = "llm", summary_tokens: int = 30,
                 locate_mode: str = "hybrid", locate_k: int = 5, max_replans: int = 2,
                 use_verify_replan: bool = True, max_recursion: int = 3, max_workers: int = 16,
                 fallback_to_map_reduce: bool = True):
        self.reasoner = reasoner
        self.decomposer = decomposer
        self.L = L
        self.overlap = overlap
        self.summary = summary
        self.summary_tokens = summary_tokens
        self.locate_mode = locate_mode
        self.locate_k = locate_k
        self.max_replans = max_replans
        self.use_verify_replan = use_verify_replan
        self.max_recursion = max_recursion
        self.executor = Executor(max_workers=max_workers)
        self.fallback = fallback_to_map_reduce

    def answer(self, ex: Example) -> Prediction:
        t0 = time.time()
        reasoner = TrackedLLM(self.reasoner, max_input_tokens=self.L + PROMPT_OVERHEAD_TOKENS, name="reasoner")
        dec = self.decomposer
        dec_tracker = None
        if isinstance(dec, LLMDecomposer):
            dec_llm = TrackedLLM(dec.llm, name="decomposer")
            dec_tracker = dec_llm.tracker
            dec = LLMDecomposer(dec_llm, few_shot=dec.few_shot, temperature=dec.temperature,
                                max_tokens=dec.max_tokens)

        # Layer A: segmentation and index (short contexts become a single segment).
        ctx_text = ex.context
        summ = llm_summariser(reasoner, self.summary_tokens) if self.summary == "llm" else \
            (lambda t: extractive_summary(t, self.summary_tokens))
        if (isinstance(ctx_text, str) and not ctx_text.strip()):
            ctx_text = ex.question  # context-free prompt: the question itself is the only segment
        seg = segment_context(ctx_text, L=self.L, overlap=self.overlap,
                              summary_tokens=self.summary_tokens, summarise=summ)
        uctx = UnitContext(reasoner=reasoner, segments=seg.segments, index_lines=seg.levels[0].entries,
                           question=ex.question, choices=ex.choices, L=self.L,
                           locate_mode=self.locate_mode, locate_k=self.locate_k,
                           max_recursion=self.max_recursion)

        extra: dict = {"n_segments": seg.n_segments, "index_levels": len(seg.levels), "attempts": []}
        if ex.evidence:
            # For error attribution: which segments contain each gold evidence text?
            ev_segs = []
            for e in ex.evidence:
                key = e.strip()[:200]
                ev_segs.append([s.id for s in seg.segments if key and key in s.text])
            extra["evidence_segments"] = ev_segs
            extra["evidence_split"] = any(not ids for ids in ev_segs)
        feedback: str | None = None
        result = None
        plan: Plan | None = None
        error: str | None = None
        for attempt in range(self.max_replans + 1):
            d = dec.decompose(ex.question, seg.top_index, seg.n_segments, ex.choices, feedback)
            rec = {"raw": d.raw[:4000], "errors": d.errors}
            extra["attempts"].append(rec)
            if d.plan is None or d.errors:
                feedback = "; ".join(d.errors)[:1000]
                continue
            plan = d.plan
            try:
                result = self.executor.run(plan, uctx)
            except ExecutionError as e:
                rec["exec_error"] = str(e)
                feedback = f"execution error at {e}"
                result = None
                continue
            rec["trace"] = [asdict(t) for t in result.trace]
            if self.use_verify_replan and result.failed_verifications and attempt < self.max_replans:
                feedback = f"verification failed at steps {result.failed_verifications}"
                continue
            if result.answer is None and attempt < self.max_replans:
                feedback = "the plan produced no answer (∅)"
                continue
            break

        if result is None and self.fallback:
            extra["fallback"] = "map_reduce"
            d = MapReduceDecomposer().decompose(ex.question, seg.top_index, seg.n_segments)
            plan = d.plan
            try:
                result = self.executor.run(plan, uctx)  # type: ignore[arg-type]
                extra["attempts"].append({"raw": d.raw, "errors": [], "fallback": True,
                                          "trace": [asdict(t) for t in result.trace]})
            except ExecutionError as e:
                error = str(e)

        raw = (result.answer or "") if result else ""
        answer = extract_choice(raw, len(ex.choices)) if ex.choices else raw
        extra["plan"] = plan.to_json() if plan else None
        extra["n_replans"] = len(extra["attempts"]) - 1
        extra["valid_first_plan"] = not extra["attempts"][0]["errors"] if extra["attempts"] else False
        usage = {"reasoner": reasoner.tracker.usage.as_dict()}
        if dec_tracker:
            usage["decomposer"] = dec_tracker.usage.as_dict()
        usage["calls"] = sum(u["calls"] for u in usage.values())
        usage["total_tokens"] = sum(u["total_tokens"] for k, u in usage.items() if isinstance(u, dict))
        return Prediction(answer=answer, raw=raw, usage=usage, seconds=time.time() - t0,
                          error=error if result is None else None, extra=extra)
