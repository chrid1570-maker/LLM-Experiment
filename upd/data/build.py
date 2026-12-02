"""Command-line data preparation.

Build length-scaled synthetic evaluation/training sets (design §3.4)::

    python -m upd.data.build synth --source hotpotqa --split train --limit 2000 \
        --lengths 1000 4000 16000 64000 128000 --placements dispersed clustered \
        --out data/synth/hotpot_train.jsonl

    python -m upd.data.build synth --source musique --path data/raw/musique_ans_v1.0_train.jsonl ...

Split RL data into a short-to-long curriculum::

    python -m upd.data.build split-rl --rl data/decomp/rl.jsonl --out-prefix data/decomp/rl_

Generate decomposer training data with a teacher model (design §3.4)::

    python -m upd.data.build teacher --examples data/synth/hotpot_train.jsonl \
        --models configs/models.yaml --k 8 --out data/decomp/
"""

from __future__ import annotations

import argparse
import json

import yaml

from ..llm import build_llm
from .loaders import load_examples, load_hotpotqa, load_musique, save_jsonl
from .synth import build_distractor_pool, length_scaled_set
from .teacher import build_training_data


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("synth")
    s.add_argument("--source", choices=["hotpotqa", "musique", "examples"], required=True)
    s.add_argument("--path", help="local file for musique/examples")
    s.add_argument("--split", default="train")
    s.add_argument("--limit", type=int, default=None)
    s.add_argument("--lengths", type=int, nargs="+", default=[1000, 4000, 16000, 64000, 128000])
    s.add_argument("--placements", nargs="+", default=["dispersed"])
    s.add_argument("--pool-size", type=int, default=20000, help="examples used as the distractor pool")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", required=True)

    t = sub.add_parser("teacher")
    t.add_argument("--examples", required=True)
    t.add_argument("--models", default="configs/models.yaml")
    t.add_argument("--teacher", default="teacher")
    t.add_argument("--reasoner", default="reasoner")
    t.add_argument("--k", type=int, default=8)
    t.add_argument("--L", type=int, default=4096)
    t.add_argument("--limit", type=int, default=None)
    t.add_argument("--workers", type=int, default=4)
    t.add_argument("--out", required=True)
    sp = sub.add_parser("split-rl", help="split rl.jsonl into one file per target length (RL curriculum)")
    sp.add_argument("--rl", required=True)
    sp.add_argument("--out-prefix", required=True, help="e.g. data/decomp/rl_ -> rl_4000.jsonl, ...")
    a = ap.parse_args(argv)

    if a.cmd == "split-rl":
        files: dict = {}
        with open(a.rl) as f:
            for line in f:
                n = (json.loads(line)["example"].get("meta") or {}).get("target_tokens", "unknown")
                if n not in files:
                    files[n] = open(f"{a.out_prefix}{n}.jsonl", "w")
                files[n].write(line)
        for fh in files.values():
            fh.close()
        print("wrote", ", ".join(f"{a.out_prefix}{n}.jsonl" for n in sorted(files, key=str)))
        return

    if a.cmd == "synth":
        if a.source == "hotpotqa":
            seeds = load_hotpotqa(a.split, limit=a.limit, seed=a.seed)
            pool_src = load_hotpotqa(a.split, limit=a.pool_size, seed=a.seed + 1)
        elif a.source == "musique":
            seeds = load_musique(a.path, limit=a.limit, seed=a.seed)
            pool_src = load_musique(a.path, limit=a.pool_size, seed=a.seed + 1)
        else:
            seeds = load_examples(a.path, limit=a.limit, seed=a.seed)
            pool_src = load_examples(a.path, limit=a.pool_size, seed=a.seed + 1)
        seed_ids = {e.id for e in seeds}
        pool = build_distractor_pool(pool_src, exclude_ids=seed_ids)
        out = length_scaled_set(seeds, a.lengths, a.placements, pool, seed=a.seed)
        save_jsonl(out, a.out)
        print(f"wrote {len(out)} examples to {a.out}")
    else:
        with open(a.models) as f:
            models = yaml.safe_load(f)["models"]
        exs = load_examples(a.examples, limit=a.limit)
        stats = build_training_data(exs, build_llm(models[a.teacher]), build_llm(models[a.reasoner]), a.out,
                                    k=a.k, L=a.L, workers=a.workers)
        print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
