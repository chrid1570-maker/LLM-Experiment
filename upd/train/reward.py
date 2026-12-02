"""Execution reward for decomposer RL (design §4.1).

    R = 1[final answer correct] + λ1·1[valid DAG] − λ2·(reasoner calls) − λ3·1[type error]

A plan that does not parse gets ``invalid_reward``. Rewards are computed by
actually executing the plan with the reasoner, so this module needs a reasoner
endpoint during training.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..answers import extract_choice
from ..data.schema import Example
from ..eval.metrics import score
from ..executor import ExecutionError, Executor
from ..llm import LLM, TrackedLLM
from ..pipeline import PROMPT_OVERHEAD_TOKENS
from ..plan import PlanParseError, parse_plan, validate
from ..segmentation import extractive_summary, segment_context
from ..units import UnitContext


@dataclass
class RewardConfig:
    lambda_valid: float = 0.2
    lambda_calls: float = 0.002  # per reasoner call
    lambda_type: float = 0.3
    invalid_reward: float = -0.5
    L: int = 4096
    correct_threshold: float = 0.5


def plan_reward(completion: str, ex: Example, reasoner: LLM, cfg: RewardConfig | None = None,
                seg_cache: dict | None = None) -> dict:
    cfg = cfg or RewardConfig()
    try:
        plan = parse_plan(completion)
    except PlanParseError:
        return {"reward": cfg.invalid_reward, "valid": False, "correct": False, "calls": 0}
    errors = validate(plan)
    if errors:
        type_err = any("expects" in e or "cannot bind" in e for e in errors)
        return {"reward": cfg.invalid_reward - (cfg.lambda_type if type_err else 0.0), "valid": False,
                "correct": False, "calls": 0, "errors": errors}
    key = ex.id
    if seg_cache is not None and key in seg_cache:
        seg = seg_cache[key]
    else:
        seg = segment_context(ex.context if ex.context else ex.question, L=cfg.L,
                              summarise=lambda t: extractive_summary(t, 30))
        if seg_cache is not None:
            seg_cache[key] = seg
    r = TrackedLLM(reasoner, max_input_tokens=cfg.L + PROMPT_OVERHEAD_TOKENS)
    uctx = UnitContext(reasoner=r, segments=seg.segments, index_lines=seg.levels[0].entries,
                       question=ex.question, choices=ex.choices, L=cfg.L)
    try:
        res = Executor(max_workers=8).run(plan, uctx)
        ans = res.answer or ""
        if ex.choices:
            ans = extract_choice(ans, len(ex.choices))
        correct = score(ex.metric if ex.metric != "judge" else "f1", ans, ex.answers) >= cfg.correct_threshold
    except ExecutionError:
        correct = False
    calls = r.tracker.usage.calls
    reward = float(correct) + cfg.lambda_valid - cfg.lambda_calls * calls
    return {"reward": reward, "valid": True, "correct": correct, "calls": calls}
