"""Benchmark loaders (design §5.2). Each returns a list of :class:`Example`.

Hugging Face loaders need ``pip install datasets``. Dataset IDs and field
names below were correct when written; if a hub dataset changes, point the
``path`` argument at a local JSONL export instead. Benchmarks distributed
outside the hub (RULER is generated with NVIDIA's scripts; Loong, LooGLE v2,
LongBench Pro and MuSiQue ship their own files) are read from local JSONL with
:func:`load_jsonl`, using a field mapping in the experiment config.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any, Callable

from ..segmentation import Document
from .schema import Example


def _hf(name: str, config: str | None = None, split: str = "test", **kw):
    try:
        from datasets import load_dataset
    except ImportError as e:  # pragma: no cover - depends on optional dependency
        raise ImportError("install the 'datasets' package: pip install -e '.[hf]'") from e
    return load_dataset(name, config, split=split, **kw)


def _subsample(items: list, limit: int | None, seed: int = 0) -> list:
    if limit is None or limit >= len(items):
        return items
    rng = random.Random(seed)
    return sorted(rng.sample(items, limit), key=lambda e: e.id)


# ---------------------------------------------------------------- long-context benchmarks


def load_babilong(length: str = "4k", tasks: list[str] | None = None, limit: int | None = None,
                  path: str = "RMT-team/babilong", seed: int = 0) -> list[Example]:
    """BABILong [Kuratov et al., 2024]. ``length`` is a config such as 0k, 1k, 4k, 16k, 64k, 128k, 1M."""
    tasks = tasks or [f"qa{i}" for i in range(1, 21)]
    out: list[Example] = []
    for t in tasks:
        ds = _hf(path, length, split=t)
        for i, r in enumerate(ds):
            out.append(Example(
                id=f"babilong-{length}-{t}-{i}", dataset="babilong", question=r["question"],
                context=r["input"], answers=[r["target"]], metric="contains",
                meta={"task": t, "length_config": length}))
    return _subsample(out, limit, seed)


def load_longbench_v2(limit: int | None = None, path: str = "THUDM/LongBench-v2", seed: int = 0,
                      lengths: list[str] | None = None) -> list[Example]:
    """LongBench v2 [Bai et al., 2024]: 503 multiple-choice questions (evaluation only)."""
    ds = _hf(path, split="train")
    out = []
    for r in ds:
        if lengths and r.get("length") not in lengths:
            continue
        out.append(Example(
            id=f"lbv2-{r['_id']}", dataset="longbench_v2", question=r["question"], context=r["context"],
            answers=[r["answer"]], choices=[r["choice_A"], r["choice_B"], r["choice_C"], r["choice_D"]],
            metric="mc", meta={"domain": r.get("domain"), "sub_domain": r.get("sub_domain"),
                               "difficulty": r.get("difficulty"), "length_class": r.get("length")}))
    return _subsample(out, limit, seed)


def load_hotpotqa(split: str = "validation", limit: int | None = None, path: str = "hotpotqa/hotpot_qa",
                  seed: int = 0) -> list[Example]:
    """HotpotQA (distractor setting). Keeps gold supporting sentences as ``evidence``."""
    ds = _hf(path, "distractor", split=split)
    out = []
    for r in ds:
        titles, sents = r["context"]["title"], r["context"]["sentences"]
        docs = [Document("".join(s), t) for t, s in zip(titles, sents)]
        sup = []
        for t, sid in zip(r["supporting_facts"]["title"], r["supporting_facts"]["sent_id"]):
            if t in titles and sid < len(sents[titles.index(t)]):
                sup.append(sents[titles.index(t)][sid].strip())
        out.append(Example(id=f"hotpot-{r['id']}", dataset="hotpotqa", question=r["question"], context=docs,
                           answers=[r["answer"]], metric="f1", evidence=sup,
                           meta={"type": r.get("type"), "level": r.get("level")}))
    return _subsample(out, limit, seed)


def load_gsm8k(split: str = "test", limit: int | None = None, path: str = "openai/gsm8k",
               seed: int = 0) -> list[Example]:
    ds = _hf(path, "main", split=split)
    out = []
    for i, r in enumerate(ds):
        ans = r["answer"].split("####")[-1].strip().replace(",", "")
        out.append(Example(id=f"gsm8k-{split}-{i}", dataset="gsm8k", question=r["question"], context="",
                           answers=[ans], metric="numeric"))
    return _subsample(out, limit, seed)


def load_break_qdmr(split: str = "train", limit: int | None = None, path: str = "break_data",
                    seed: int = 0) -> list[dict]:
    """Break / QDMR decompositions [Wolfson et al., 2020] as {question, steps} records."""
    ds = _hf(path, "QDMR", split=split)
    out = []
    for r in ds:
        steps = [s.strip() for s in re.split(r";\s*return\s+", r["decomposition"].replace("return ", "", 1))]
        out.append({"id": r["question_id"], "question": r["question_text"], "steps": steps,
                    "operators": r.get("operators")})
    if limit:
        random.Random(seed).shuffle(out)
        out = out[:limit]
    return out


def load_musique(path: str, limit: int | None = None, answerable_only: bool = True,
                 seed: int = 0) -> list[Example]:
    """MuSiQue from the official JSONL release [Trivedi et al., 2022]."""
    out = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if answerable_only and not r.get("answerable", True):
                continue
            docs = [Document(p["paragraph_text"], p.get("title", "")) for p in r["paragraphs"]]
            ev = [p["paragraph_text"] for p in r["paragraphs"] if p.get("is_supporting")]
            dec = [d["question"] for d in r.get("question_decomposition", [])]
            out.append(Example(id=f"musique-{r['id']}", dataset="musique", question=r["question"], context=docs,
                               answers=[r["answer"]] + list(r.get("answer_aliases", [])), metric="f1",
                               evidence=ev, gold_decomposition=dec))
    return _subsample(out, limit, seed)


def load_jsonl(path: str, dataset: str, fields: dict[str, str] | None = None, metric: str = "em",
               limit: int | None = None, seed: int = 0,
               transform: Callable[[dict], dict] | None = None) -> list[Example]:
    """Generic loader for local JSONL files (RULER output, Loong, LooGLE v2, LongBench Pro, ...).

    ``fields`` maps Example fields to record keys, e.g. for RULER output::

        {"id": "index", "context": "input", "answers": "outputs", "question": "query"}

    Missing ``question`` keys mean the whole input is the prompt; it is then
    split with :func:`upd.segmentation.split_prompt`.
    """
    from ..segmentation import split_prompt
    fields = fields or {}
    out = []
    with open(path) as f:
        for i, line in enumerate(f):
            r: dict[str, Any] = json.loads(line)
            if transform:
                r = transform(r)
            get = lambda k, default=None: r.get(fields.get(k, k), default)  # noqa: E731
            ans = get("answers", get("answer"))
            ans = ans if isinstance(ans, list) else [ans]
            q, ctx = get("question"), get("context", "")
            if q is None:
                q, ctx = split_prompt(ctx)
            if isinstance(ctx, list):
                ctx = [Document(d.get("text", ""), d.get("title", "")) if isinstance(d, dict) else Document(str(d))
                       for d in ctx]
            out.append(Example(id=f"{dataset}-{get('id', i)}", dataset=dataset, question=q, context=ctx,
                               answers=[str(a) for a in ans], choices=get("choices"),
                               metric=get("metric", metric), meta={k: v for k, v in r.items()
                                                                  if k in (fields.get("meta_keys") or [])}))
    return _subsample(out, limit, seed)


def save_jsonl(examples: list[Example], path: str) -> None:
    import os
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for e in examples:
            f.write(json.dumps(e.to_dict(), ensure_ascii=False) + "\n")


def load_examples(path: str, limit: int | None = None, seed: int = 0) -> list[Example]:
    """Load examples saved with :func:`save_jsonl`."""
    with open(path) as f:
        out = [Example.from_dict(json.loads(line)) for line in f if line.strip()]
    return _subsample(out, limit, seed)


LOADERS: dict[str, Callable[..., list[Example]]] = {
    "babilong": load_babilong,
    "longbench_v2": load_longbench_v2,
    "hotpotqa": load_hotpotqa,
    "gsm8k": load_gsm8k,
    "musique": load_musique,
    "jsonl": load_jsonl,
    "examples": load_examples,
}


def load(spec: dict) -> list[Example]:
    """Load a dataset from a config entry: {"loader": name, ...kwargs}."""
    spec = dict(spec)
    name = spec.pop("loader")
    spec.pop("name", None)
    return LOADERS[name](**spec)
