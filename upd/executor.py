"""Executes a validated plan (design §4.2).

* Steps run level by level in topological order; steps in the same level run in parallel.
* ``map`` branches run in parallel.
* ``#sN`` references are replaced by earlier outputs.
* Each LLM-backed unit sees at most L context tokens; oversized inputs are
  reduced recursively inside the unit (see ``units.bounded_reduce``).
* Failed steps are retried; persistent failure raises ``ExecutionError``, which
  the pipeline answers by re-planning.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .plan import FULL_REF_RE, REF_RE, Plan, Step, topo_levels
from .tokens import truncate_tokens
from .types import Segment, render
from .units import UNITS, UnitContext


class ExecutionError(RuntimeError):
    def __init__(self, step_id: str, message: str):
        super().__init__(f"{step_id}: {message}")
        self.step_id = step_id


@dataclass
class StepTrace:
    id: str
    unit: str
    output: str
    n_items: int = 1
    seconds: float = 0.0
    error: str | None = None
    skipped: bool = False
    output_segment_ids: list[str] | None = None


@dataclass
class ExecResult:
    answer: str | None
    values: dict[str, Any]
    trace: list[StepTrace] = field(default_factory=list)
    failed_verifications: list[str] = field(default_factory=list)


class Executor:
    def __init__(self, max_workers: int = 16, step_retries: int = 1, max_map_items: int = 256):
        self.max_workers = max_workers
        self.step_retries = step_retries
        self.max_map_items = max_map_items

    # ------------------------------------------------------------ references

    def _resolve(self, v: Any, values: dict[str, Any], ctx: UnitContext, item: Any = None) -> Any:
        if isinstance(v, str):
            m = FULL_REF_RE.match(v)
            if m:
                return item if m.group(1) == "item" else values[m.group(1)]
            if v.strip().upper() == "ALL":
                return ctx.segments
            if REF_RE.search(v):
                return REF_RE.sub(
                    lambda mm: truncate_tokens(render(item if mm.group(1) == "item" else values[mm.group(1)]),
                                               ctx.L // 4), v)
            return v
        if isinstance(v, dict):
            return {k: self._resolve(x, values, ctx, item) for k, x in v.items()}
        if isinstance(v, list):
            return [self._resolve(x, values, ctx, item) for x in v]
        return v

    # ------------------------------------------------------------ execution

    def _run_unit(self, step: Step, args: dict, ctx: UnitContext) -> Any:
        spec = UNITS[step.unit]
        last: Exception | None = None
        for _ in range(self.step_retries + 1):
            try:
                return spec.run(args, ctx)
            except Exception as e:  # noqa: BLE001 - any unit failure is retried, then reported
                last = e
        raise ExecutionError(step.id, f"{step.unit} failed: {last}")

    def _run_step(self, step: Step, values: dict[str, Any], ctx: UnitContext,
                  pool: ThreadPoolExecutor) -> tuple[Any, StepTrace]:
        t0 = time.time()
        spec = UNITS[step.unit]
        for cond, want in ((step.when, True), (step.unless, False)):
            if cond and bool(values[FULL_REF_RE.match(cond).group(1)]) != want:  # type: ignore[union-attr]
                return None, StepTrace(step.id, step.unit, "skipped", skipped=True)
        if step.map:
            src = ctx.segments if step.map.strip().upper() == "ALL" else \
                values[FULL_REF_RE.match(step.map).group(1)]  # type: ignore[union-attr]
            items = list(src) if isinstance(src, (list, tuple)) else [src]
            items = items[: self.max_map_items]
            uses_item = any(isinstance(x, str) and "#item" in x for x in step.input.values())

            def one(it: Any) -> Any:
                args = self._resolve(step.input, values, ctx, it)
                if not uses_item and spec.map_param not in step.input:
                    args[spec.map_param] = it
                return self._run_unit(step, args, ctx)

            out = list(pool.map(one, items)) if items else []
            n = len(items)
        else:
            args = self._resolve(step.input, values, ctx)
            out = self._run_unit(step, args, ctx)
            n = 1
        tr = StepTrace(step.id, step.unit, truncate_tokens(render(out), 200), n, time.time() - t0)
        if isinstance(out, list) and out and all(isinstance(x, Segment) for x in out):
            tr.output_segment_ids = [x.id for x in out]
        return out, tr

    def run(self, plan: Plan, ctx: UnitContext) -> ExecResult:
        values: dict[str, Any] = {}
        trace: list[StepTrace] = []
        failed: list[str] = []
        # Two pools: one for steps of a level, one for map branches (avoids nested-pool deadlock).
        with ThreadPoolExecutor(self.max_workers) as step_pool, \
                ThreadPoolExecutor(self.max_workers) as map_pool:
            for level in topo_levels(plan):
                futs = [(s, step_pool.submit(self._run_step, s, values, ctx, map_pool)) for s in level]
                for s, f in futs:
                    try:
                        out, tr = f.result()
                    except ExecutionError as e:
                        trace.append(StepTrace(s.id, s.unit, "", error=str(e)))
                        raise
                    values[s.id] = out
                    trace.append(tr)
                    if s.unit == "VERIFY" and out is False:
                        failed.append(s.id)
        ans_step = plan.answer_step()
        answer = values.get(ans_step.id) if ans_step else None
        if isinstance(answer, list):
            answer = "; ".join(render(a) for a in answer)
        return ExecResult(answer if answer is None else str(answer), values, trace, failed)
