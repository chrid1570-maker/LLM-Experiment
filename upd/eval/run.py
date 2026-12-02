"""Experiment runner.

    python -m upd.eval.run --config configs/experiments/exp1_length_scaling.yaml [--limit 20] [--dry-run]

Writes one JSONL file per (dataset, method, seed) under ``output_dir`` and
skips examples already present, so interrupted runs can be resumed.
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

import yaml

from ..baselines import ChainOfAgents, ExternalMethod, FreeFormDecomposition, FullContext, LeastToMost, RAG
from ..data.loaders import load
from ..data.schema import Example, Prediction
from ..decomposer import LLMDecomposer, MapReduceDecomposer
from ..llm import build_llm
from ..pipeline import UPDSystem
from .judge import judge_score
from .metrics import length_bucket, score


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    models = cfg.get("models")
    if isinstance(models, str):  # path to a shared models file
        with open(models) as f:
            cfg["models"] = yaml.safe_load(f)["models"]
    return cfg


def build_method(spec: dict, models: dict, cache: dict):
    """Instantiate a method from its config entry."""
    def llm(name: str):
        if name not in cache:
            cache[name] = build_llm(models[name])
        return cache[name]

    t = spec["type"]
    reasoner = llm(spec.get("reasoner", "reasoner"))
    L = spec.get("L", 4096)
    if t == "upd":
        dkind = spec.get("decomposer", "few_shot")
        if dkind == "map_reduce":
            dec = MapReduceDecomposer()
        else:
            dec = LLMDecomposer(llm(spec.get("decomposer_model", "decomposer")), few_shot=(dkind == "few_shot"))
        m = UPDSystem(reasoner, dec, L=L, summary=spec.get("summary", "llm"),
                      locate_mode=spec.get("locate_mode", "hybrid"), locate_k=spec.get("locate_k", 5),
                      max_replans=spec.get("max_replans", 2), use_verify_replan=spec.get("verify_replan", True),
                      max_recursion=spec.get("max_recursion", 3), max_workers=spec.get("max_workers", 16))
    elif t == "full_context":
        m = FullContext(reasoner, window=spec.get("window", 131072), cot=spec.get("cot", True),
                        n_samples=spec.get("n_samples", 1), temperature=spec.get("temperature", 0.7))
    elif t == "rag":
        m = RAG(reasoner, L=L, k=spec.get("k", 5))
    elif t == "chain_of_agents":
        m = ChainOfAgents(reasoner, L=L)
    elif t == "least_to_most":
        m = LeastToMost(reasoner, window=spec.get("window", 131072))
    elif t == "freeform":
        dm = spec.get("decomposer_model")
        m = FreeFormDecomposition(reasoner, llm(dm) if dm else None, L=L, k=spec.get("k", 3))
    elif t == "external":
        m = ExternalMethod(spec["name"], spec["command"], timeout=spec.get("timeout", 3600))
    else:
        raise ValueError(f"unknown method type {t}")
    m.name = spec["name"]
    return m


def _record(ex: Example, pred: Prediction, method: str, seed: int, sc: float, dataset: str) -> dict:
    n = ex.n_tokens
    return {
        "id": ex.id, "dataset": dataset, "source_dataset": ex.dataset, "method": method, "seed": seed,
        "prediction": pred.answer, "gold": ex.answers, "score": sc, "metric": ex.metric,
        "n_tokens": n, "bucket": length_bucket(n), "seconds": round(pred.seconds, 3),
        "calls": pred.usage.get("calls", 0), "total_tokens": pred.usage.get("total_tokens", 0),
        "usage": pred.usage, "error": pred.error, "meta": ex.meta,
        "evidence": ex.evidence, "extra": pred.extra, "raw": pred.raw[-2000:],
    }


def run_one(method, ex: Example, seed: int, dataset: str, judge=None) -> dict:
    try:
        pred = method.answer(ex)
    except Exception as e:  # noqa: BLE001 - record and continue
        pred = Prediction("", usage={}, error=f"{type(e).__name__}: {e}\n{traceback.format_exc()[-1500:]}")
    js = None
    if ex.metric == "judge" and judge is not None and pred.answer:
        js = judge_score(judge, ex.question, ex.answers, pred.answer)
    return _record(ex, pred, method.name, seed, score(ex.metric, pred.answer, ex.answers, js), dataset)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None, help="override per-dataset limit (for smoke tests)")
    ap.add_argument("--methods", nargs="*", help="run only these method names")
    ap.add_argument("--datasets", nargs="*", help="run only these dataset names")
    ap.add_argument("--dry-run", action="store_true", help="load data and build methods, but do not call models")
    a = ap.parse_args(argv)

    cfg = load_config(a.config)
    out_dir = cfg["output_dir"]
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    cache: dict = {}
    judge = build_llm(cfg["models"]["judge"]) if "judge" in cfg["models"] else None
    workers = cfg.get("workers", 8)

    for dspec in cfg["datasets"]:
        dname = dspec["name"]
        if a.datasets and dname not in a.datasets:
            continue
        spec = dict(dspec)
        if a.limit is not None:
            spec["limit"] = a.limit
        examples = load(spec)
        print(f"[{dname}] {len(examples)} examples")
        for mspec in cfg["methods"]:
            if a.methods and mspec["name"] not in a.methods:
                continue
            if dname in mspec.get("skip_datasets", []):
                continue
            method = build_method(mspec, cfg["models"], cache)
            for seed in cfg.get("seeds", [0]):
                path = os.path.join(out_dir, dname, mspec["name"], f"seed{seed}.jsonl")
                os.makedirs(os.path.dirname(path), exist_ok=True)
                done = set()
                if os.path.exists(path):
                    with open(path) as f:
                        done = {json.loads(x)["id"] for x in f if x.strip()}
                todo = [e for e in examples if e.id not in done]
                print(f"  {mspec['name']} seed {seed}: {len(todo)} to run ({len(done)} done)")
                if a.dry_run or not todo:
                    continue
                lock = threading.Lock()
                t0 = time.time()
                with open(path, "a") as fout, ThreadPoolExecutor(workers) as pool:
                    for rec in pool.map(lambda e: run_one(method, e, seed, dname, judge), todo):
                        with lock:
                            fout.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                            fout.flush()
                print(f"    done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
