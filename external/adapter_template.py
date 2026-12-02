"""Template adapter for baselines with their own official code.

Used by ``ExternalMethod`` (configs/experiments/exp1b_external_baselines.yaml).
Copy this file to external/<name>_adapter.py (readagent, graphreader, rlm) and
fill in ``solve`` with a call into that method's official implementation,
configured to use the SAME reasoner endpoint as UPD (configs/models.yaml).

Contract: read one example as JSON from stdin; print one JSON line
``{"answer": str, "usage": {"calls": int, "total_tokens": int}}`` to stdout.
"""

import json
import sys


def solve(example: dict) -> dict:
    question = example["question"]
    context = example["context"]  # a string, or a list of {"title", "text"} documents
    choices = example.get("choices")  # multiple-choice options, if any
    raise NotImplementedError(
        "Call the official implementation here, e.g. Recursive Language Models "
        "(arXiv:2512.24601), ReadAgent (arXiv:2402.09727) or GraphReader (arXiv:2406.14550).")


if __name__ == "__main__":
    ex = json.loads(sys.stdin.read())
    print(json.dumps(solve(ex)))
