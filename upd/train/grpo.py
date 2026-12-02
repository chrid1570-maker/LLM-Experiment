"""Stage 2: GRPO with an execution reward (design §4.1, variant D3).

The reward executes each sampled plan with the reasoner, so start a reasoner
server first (e.g. ``vllm serve <reasoner> --port 8001``) and point
``--reasoner-url`` at it. Train on a curriculum by passing several ``--data``
files ordered from short to long contexts.

Usage (GPU required)::

    python -m upd.train.grpo --data data/decomp/rl_4k.jsonl data/decomp/rl_32k.jsonl \
        --model checkpoints/decomposer-sft --out checkpoints/decomposer-grpo \
        --reasoner-model <reasoner> --reasoner-url http://localhost:8001/v1
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor

from ..data.schema import Example
from ..llm import OpenAICompatibleLLM
from .reward import RewardConfig, plan_reward


def _text(c) -> str:
    """Completions are strings (standard format) or message lists (conversational format)."""
    if isinstance(c, list):
        return c[-1]["content"] if c else ""
    return str(c)


def make_reward_fn(reasoner, cfg: RewardConfig, workers: int = 16):
    seg_cache: dict = {}

    def reward_fn(prompts, completions, example, **kwargs) -> list[float]:
        exs = [Example.from_dict(json.loads(e) if isinstance(e, str) else e) for e in example]
        with ThreadPoolExecutor(workers) as pool:
            outs = list(pool.map(lambda pc: plan_reward(_text(pc[0]), pc[1], reasoner, cfg, seg_cache),
                                 zip(completions, exs)))
        return [o["reward"] for o in outs]

    reward_fn.__name__ = "execution_reward"
    return reward_fn


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="rl.jsonl files, short to long (curriculum)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reasoner-model", required=True)
    ap.add_argument("--reasoner-url", default="http://localhost:8001/v1")
    ap.add_argument("--L", type=int, default=4096)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--epochs-per-stage", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-completion-length", type=int, default=1024)
    ap.add_argument("--lambda-valid", type=float, default=0.2)
    ap.add_argument("--lambda-calls", type=float, default=0.002)
    ap.add_argument("--lambda-type", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    reasoner = OpenAICompatibleLLM(a.reasoner_model, a.reasoner_url)
    rcfg = RewardConfig(lambda_valid=a.lambda_valid, lambda_calls=a.lambda_calls,
                        lambda_type=a.lambda_type, L=a.L)
    reward_fn = make_reward_fn(reasoner, rcfg)
    model = a.model
    for stage, path in enumerate(a.data):
        with open(path) as f:
            rows = []
            for line in f:
                r = json.loads(line)
                rows.append({"prompt": [{"role": "system", "content": r["system"]},
                                        {"role": "user", "content": r["prompt"]}],
                             "example": json.dumps(r["example"], ensure_ascii=False)})
        ds = Dataset.from_list(rows)
        out = f"{a.out}/stage{stage}"
        cfg = GRPOConfig(output_dir=out, learning_rate=a.lr, num_train_epochs=a.epochs_per_stage,
                         per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
                         num_generations=a.num_generations, max_completion_length=a.max_completion_length,
                         bf16=True, logging_steps=5, seed=a.seed, report_to="none")
        trainer = GRPOTrainer(model=model, reward_funcs=[reward_fn], args=cfg, train_dataset=ds)
        trainer.train()
        trainer.save_model(out)
        model = out  # next stage of the curriculum starts from this checkpoint
    trainer.save_model(f"{a.out}/final")
    print(f"final model: {a.out}/final")


if __name__ == "__main__":
    main()
