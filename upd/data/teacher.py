"""Decomposer training data: teacher generation + execution filtering (design §3.4).

For each training example:
1. segment and index the context (Layer A);
2. sample k candidate plans from a strong teacher LLM (few-shot prompt, temperature > 0),
   giving the gold decomposition as a hint when the dataset has one;
3. keep plans that parse, type-check and give a correct answer when executed;
4. prefer the correct plan with the fewest reasoner calls.

Outputs:
* ``sft.jsonl``: {"system", "prompt", "completion"} with the compact (zero-shot)
  decomposer prompt, used by train/sft.py;
* ``dpo.jsonl``: {"system", "prompt", "chosen", "rejected"} pairs (correct vs incorrect plan);
* ``rl.jsonl``: prompts plus the example (for execution rewards in train/grpo.py).
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from ..decomposer import LLMDecomposer, build_decomposer_input, system_prompt
from ..eval.metrics import score
from ..executor import ExecutionError, Executor
from ..llm import LLM, TrackedLLM
from ..pipeline import PROMPT_OVERHEAD_TOKENS
from ..segmentation import extractive_summary, llm_summariser, segment_context
from ..units import UnitContext
from .schema import Example


@dataclass
class Candidate:
    raw: str
    plan_json: str | None
    errors: list[str]
    correct: bool
    calls: int
    answer: str


def _hint(ex: Example) -> str:
    if not ex.gold_decomposition:
        return ""
    return ("\n(Hint: a correct reasoning chain is: " + " -> ".join(ex.gold_decomposition) +
            ". Express it with units.)")


def generate_for_example(ex: Example, teacher: LLM, reasoner: LLM, k: int = 8, L: int = 4096,
                         temperature: float = 0.8, summary: str = "extractive",
                         correct_threshold: float = 0.5) -> tuple[dict, list[Candidate]]:
    summ = llm_summariser(reasoner) if summary == "llm" else (lambda t: extractive_summary(t, 30))
    seg = segment_context(ex.context if ex.context else ex.question, L=L, summarise=summ)
    dec = LLMDecomposer(teacher, few_shot=True)
    executor = Executor(max_workers=8)
    cands: list[Candidate] = []
    for _ in range(k):
        d = dec.decompose(ex.question + _hint(ex), seg.top_index, seg.n_segments, ex.choices,
                          temperature=temperature)
        if d.plan is None or d.errors:
            cands.append(Candidate(d.raw, None, d.errors, False, 0, ""))
            continue
        r = TrackedLLM(reasoner, max_input_tokens=L + PROMPT_OVERHEAD_TOKENS)
        uctx = UnitContext(reasoner=r, segments=seg.segments, index_lines=seg.levels[0].entries,
                           question=ex.question, choices=ex.choices, L=L)
        try:
            res = executor.run(d.plan, uctx)
            ans = res.answer or ""
            if ex.choices:
                from ..answers import extract_choice
                ans = extract_choice(ans, len(ex.choices))
            ok = score(ex.metric if ex.metric != "judge" else "f1", ans, ex.answers) >= correct_threshold
        except ExecutionError as e:
            ans, ok = "", False
            d.errors.append(str(e))
        cands.append(Candidate(d.raw, d.plan.to_json(), d.errors, ok, r.tracker.usage.calls, ans))
    # The training prompt never contains the hint: the student must decompose unaided.
    prompt = build_decomposer_input(ex.question, seg.top_index, seg.n_segments, ex.choices)
    return {"prompt": prompt, "n_segments": seg.n_segments}, cands


def build_training_data(examples: list[Example], teacher: LLM, reasoner: LLM, out_dir: str, k: int = 8,
                        L: int = 4096, workers: int = 4, **kw) -> dict:
    os.makedirs(out_dir, exist_ok=True)
    sys_p = system_prompt()
    stats = {"examples": 0, "with_correct_plan": 0, "candidates": 0, "valid": 0, "correct": 0}
    paths = {n: os.path.join(out_dir, f"{n}.jsonl") for n in ("sft", "dpo", "rl", "candidates")}
    files = {n: open(p, "a") for n, p in paths.items()}
    try:
        with ThreadPoolExecutor(workers) as pool:
            futs = [pool.submit(generate_for_example, ex, teacher, reasoner, k, L, **kw) for ex in examples]
            for ex, f in zip(examples, futs):
                info, cands = f.result()
                stats["examples"] += 1
                stats["candidates"] += len(cands)
                stats["valid"] += sum(1 for c in cands if c.plan_json)
                stats["correct"] += sum(1 for c in cands if c.correct)
                files["candidates"].write(json.dumps({"id": ex.id, "candidates": [c.__dict__ for c in cands]}) + "\n")
                files["rl"].write(json.dumps({"system": sys_p, "prompt": info["prompt"],
                                              "example": ex.to_dict()}, ensure_ascii=False) + "\n")
                good = sorted([c for c in cands if c.correct], key=lambda c: (c.calls, len(c.plan_json or "")))
                bad = [c for c in cands if not c.correct and c.plan_json]
                if good:
                    stats["with_correct_plan"] += 1
                    files["sft"].write(json.dumps({"system": sys_p, "prompt": info["prompt"],
                                                   "completion": good[0].plan_json, "id": ex.id},
                                                  ensure_ascii=False) + "\n")
                    if bad:
                        files["dpo"].write(json.dumps({"system": sys_p, "prompt": info["prompt"],
                                                       "chosen": good[0].plan_json, "rejected": bad[0].plan_json,
                                                       "id": ex.id}, ensure_ascii=False) + "\n")
    finally:
        for fh in files.values():
            fh.close()
    with open(os.path.join(out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    return stats
