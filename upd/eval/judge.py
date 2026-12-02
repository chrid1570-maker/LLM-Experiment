"""LLM-as-judge scoring for open-ended benchmarks such as Loong.

The judge model is fixed across all methods (design §8). For results reported
against published Loong numbers, use the benchmark's official evaluation script;
this generic judge is for consistent internal comparisons.
"""

from __future__ import annotations

import re

from ..llm import LLM

JUDGE_PROMPT = """You are grading an answer to a question against a reference answer.
Give a score from 0 to 100 for how correct and complete the answer is relative to the reference. 100 means fully correct and complete; 0 means wrong or missing. Judge only correctness, not style.

Question: {question}
Reference answer: {reference}
Answer to grade: {answer}

Reply in the form "Score: <0-100>"."""


def judge_score(judge: LLM, question: str, references: list[str], answer: str) -> float:
    out = judge.complete(JUDGE_PROMPT.format(question=question, reference=" | ".join(references),
                                             answer=answer or "(no answer)"), max_tokens=16).text
    m = re.search(r"(\d{1,3})", out.split("Score:")[-1])
    return min(100, int(m.group(1))) / 100 if m else 0.0
