"""End-to-end tests: pipeline, baselines, synthetic data, metrics, statistics, reward, runner."""

import json
import math
import os
import subprocess
import sys

import yaml

from upd.baselines import RAG, ChainOfAgents, FreeFormDecomposition, FullContext
from upd.data.loaders import load_examples, save_jsonl
from upd.data.schema import Example
from upd.data.synth import lengthen
from upd.decomposer import LLMDecomposer, MapReduceDecomposer
from upd.eval import metrics as M
from upd.eval import stats as S
from upd.eval.report import summarise, to_markdown
from upd.llm import MockLLM
from upd.mock import heuristic_mock_llm
from upd.pipeline import UPDSystem
from upd.segmentation import Document
from upd.train.reward import RewardConfig, plan_reward

from .test_core import DOCS, oracle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _example(**kw):
    base = dict(id="ex1", dataset="t", question="Where was the director of Night Harbor born?", context=DOCS,
                answers=["Port Elm"], metric="contains",
                evidence=["directed by Lena Park", "Lena Park was born in Port Elm"])
    base.update(kw)
    return Example(**base)


def test_upd_pipeline_with_replan_and_fallback():
    good = json.dumps({"steps": [
        {"id": "s1", "unit": "LOCATE", "input": {"query": "Night Harbor directed", "segments": "ALL"}},
        {"id": "s2", "unit": "READ", "map": "#s1", "input": {"query": "Who directed Night Harbor?"}},
        {"id": "s3", "unit": "FILTER", "input": {"set": "#s2", "condition": "not empty"}},
        {"id": "s4", "unit": "AGGREGATE", "input": {"set": "#s3", "op": "name"}},
        {"id": "s5", "unit": "LOCATE", "input": {"query": "#s4 born", "segments": "ALL"}},
        {"id": "s6", "unit": "READ", "map": "#s5", "input": {"query": "Where was #s4 born?"}},
        {"id": "s7", "unit": "FILTER", "input": {"set": "#s6", "condition": "not empty"}},
        {"id": "s8", "unit": "ANSWER", "input": "#s7"}]})
    outputs = iter(['{"steps": [{"id": "s1", "unit": "BOGUS", "input": "x"}]}', good])
    dec = LLMDecomposer(MockLLM(lambda p, s: next(outputs)), few_shot=False)
    sysm = UPDSystem(MockLLM(oracle), dec, L=200, summary="extractive", locate_mode="bm25", locate_k=3)
    pred = sysm.answer(_example())
    assert pred.answer == "Port Elm"
    assert pred.extra["n_replans"] == 1 and not pred.extra["valid_first_plan"]
    assert pred.usage["decomposer"]["calls"] == 2
    assert pred.usage["reasoner"]["max_prompt_tokens"] <= 200 + 1536
    assert pred.extra["evidence_split"] is False

    # A decomposer that never produces a valid plan falls back to map-reduce.
    bad = LLMDecomposer(MockLLM(lambda p, s: "not json"), few_shot=False)
    pred2 = UPDSystem(MockLLM(oracle), bad, L=200, summary="extractive", max_replans=1).answer(
        _example(question="Who directed Night Harbor?", answers=["Lena Park"]))
    assert pred2.extra.get("fallback") == "map_reduce" and pred2.answer == "Lena Park"


def test_short_prompt_uses_single_segment():
    sysm = UPDSystem(heuristic_mock_llm(), MapReduceDecomposer(), L=4096, summary="extractive")
    pred = sysm.answer(Example(id="s", dataset="t", question="Tom has 3 apples. How many apples?", context="",
                               answers=["3"], metric="contains"))
    assert pred.extra["n_segments"] == 1 and pred.error is None


def test_baselines_run_offline():
    llm = heuristic_mock_llm()
    ex = _example()
    for m in [FullContext(llm), FullContext(llm, n_samples=3), RAG(llm, L=200), ChainOfAgents(llm, L=200),
              FreeFormDecomposition(llm, L=200)]:
        pred = m.answer(ex)
        assert pred.usage["calls"] >= 1 and isinstance(pred.answer, str)
    coa = ChainOfAgents(llm, L=200).answer(ex)
    assert coa.extra["n_workers"] > 5  # one worker per segment


def test_full_context_truncates_to_window():
    seen = []
    m = FullContext(MockLLM(lambda p, s: seen.append(p) or "Final answer: x"), window=2000, max_new_tokens=100)
    pred = m.answer(_example(context="word " * 20000))
    assert pred.extra["truncated"] and len(seen[0]) < 4 * 2000


def test_lengthen_controls_length_and_placement():
    ex = _example(context=[DOCS[0], DOCS[-1]])
    pool = [Document(f"Distractor {i}. " * 20) for i in range(500)]
    long = lengthen(ex, 5000, pool, "dispersed")
    assert 5000 <= long.meta["n_tokens"] < 5600
    assert long.meta["evidence_dispersion"] > 0.8 and long.meta["evidence_scope"] == 2
    clustered = lengthen(ex, 5000, pool, "clustered")
    assert clustered.meta["evidence_dispersion"] < 0.1
    assert "Port Elm" in clustered.context_text()


def test_metrics():
    assert M.exact_match("The Port Elm.", ["port elm"]) == 1.0
    assert 0 < M.f1("Port Elm city", ["Port Elm"]) < 1
    assert M.contains("It was Port Elm, I think", ["Port Elm"]) == 1.0
    assert M.multiple_choice("B", ["B"]) == 1.0 and M.numeric_match("29.0", ["29"]) == 1.0
    assert M.length_bucket(5000) == "<=8k" and M.length_bucket(200_000) == "128k-1M"
    assert M.degradation_slope([1000, 2000, 4000, 8000], [1.0, 0.9, 0.8, 0.7]) == -0.1 or \
        math.isclose(M.degradation_slope([1000, 2000, 4000, 8000], [1.0, 0.9, 0.8, 0.7]), -0.1)
    assert M.relative_effective_length({"<=8k": 0.8, "8-32k": 0.75, "32-128k": 0.5}) == "8-32k"
    assert M.absolute_effective_length({4000: 0.9, 8000: 0.87, 16000: 0.8}, 0.856) == 8000


def test_stats():
    a = [1.0] * 80 + [0.0] * 20
    b = [1.0] * 60 + [0.0] * 40
    t = S.paired_test(a, b)
    assert t["test"] == "mcnemar" and t["p"] < 0.001
    mu, lo, hi = S.bootstrap_ci(a, n_boot=2000)
    assert lo < mu < hi
    h = S.holm([0.01, 0.04, 0.03])
    assert [x["reject"] for x in h] == [True, False, False]
    ni = S.non_inferiority(a, a, margin=0.01, n_boot=2000)
    assert ni["non_inferior"]
    assert S.paired_test([0.5, 0.7, 0.9, 0.3], [0.4, 0.6, 0.5, 0.2])["test"] == "wilcoxon"
    assert S.cohens_kappa(["A", "B", "A", "C"], ["A", "B", "A", "C"]) == 1.0


def test_reward():
    ex = _example(question="Who directed Night Harbor?", answers=["Lena Park"])
    good = json.dumps({"steps": [
        {"id": "s1", "unit": "LOCATE", "input": {"query": "Night Harbor directed", "segments": "ALL"}},
        {"id": "s2", "unit": "READ", "map": "#s1", "input": {"query": "Who directed Night Harbor?"}},
        {"id": "s3", "unit": "FILTER", "input": {"set": "#s2", "condition": "not empty"}},
        {"id": "s4", "unit": "ANSWER", "input": "#s3"}]})
    cfg = RewardConfig(L=200)
    r = plan_reward(good, ex, MockLLM(oracle), cfg)
    assert r["correct"] and r["reward"] > 1.0
    assert plan_reward("garbage", ex, MockLLM(oracle), cfg)["reward"] == cfg.invalid_reward
    typed = json.dumps({"steps": [{"id": "s1", "unit": "COMPARE", "input": {"a": 1, "b": 2}},
                                  {"id": "s2", "unit": "LOCATE", "input": {"query": "x", "segments": "#s1"}},
                                  {"id": "s3", "unit": "ANSWER", "input": "#s2"}]})
    assert plan_reward(typed, ex, MockLLM(oracle), cfg)["reward"] < cfg.invalid_reward


def test_report_summary():
    recs = []
    for m, base in (("upd", 0.9), ("cot", 0.6)):
        for i in range(40):
            n = 2000 * (2 ** (i % 5))
            sc = 1.0 if (i * 7 % 10) / 10 < base - (0.05 if m == "cot" else 0.0) * (i % 5) else 0.0
            recs.append({"id": f"x{i}", "dataset": "d", "method": m, "seed": 0, "score": sc, "n_tokens": n,
                         "bucket": M.length_bucket(n), "calls": 3, "total_tokens": 100, "seconds": 1.0,
                         "meta": {"evidence_dispersion": (i % 3) / 3, "evidence_scope": 2}, "extra": {}})
    s = summarise(recs, "upd", ["d"], 0.01)
    assert s["datasets"]["d"]["upd"]["n"] == 40 and len(s["tests"]) == 1 and s["non_inferiority"]
    assert "# Results report" in to_markdown(s, "upd")


def test_runner_and_report_cli_end_to_end(tmp_path):
    exs = [lengthen(_example(id=f"e{i}", context=[DOCS[0], DOCS[-1]]), n,
                    [Document(f"Distractor {j}. " * 20) for j in range(300)], "dispersed")
           for i, n in enumerate([500, 3000])]
    data = tmp_path / "toy.jsonl"
    save_jsonl(exs, str(data))
    assert len(load_examples(str(data))) == 2
    cfg = {"models": {"reasoner": {"type": "mock"}, "decomposer": {"type": "mock"}},
           "output_dir": str(tmp_path / "out"), "seeds": [0], "workers": 2,
           "datasets": [{"name": "toy", "loader": "examples", "path": str(data)}],
           "methods": [{"name": "upd_d1", "type": "upd", "decomposer": "few_shot", "summary": "extractive", "L": 256},
                       {"name": "rag", "type": "rag", "L": 256}]}
    cpath = tmp_path / "cfg.yaml"
    cpath.write_text(yaml.safe_dump(cfg))
    env = {**os.environ, "PYTHONPATH": ROOT}
    subprocess.run([sys.executable, "-m", "upd.eval.run", "--config", str(cpath)], check=True, env=env, cwd=ROOT,
                   capture_output=True)
    out = tmp_path / "out" / "toy" / "upd_d1" / "seed0.jsonl"
    recs = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(recs) == 2 and all(r["error"] is None for r in recs)
    r = subprocess.run([sys.executable, "-m", "upd.eval.report", "--results", str(tmp_path / "out"),
                        "--reference", "upd_d1"], check=True, env=env, cwd=ROOT, capture_output=True, text=True)
    assert "toy" in r.stdout and (tmp_path / "out" / "report.md").exists()
