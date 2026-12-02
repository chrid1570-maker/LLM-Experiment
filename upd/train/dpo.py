"""Stage 2 (alternative to GRPO): DPO on correct vs incorrect plans (design §4.1).

Usage (GPU required)::

    python -m upd.train.dpo --data data/decomp/dpo.jsonl --model checkpoints/decomposer-sft \
        --out checkpoints/decomposer-dpo
"""

from __future__ import annotations

import argparse
import json


def to_conversational(rec: dict) -> dict:
    return {"prompt": [{"role": "system", "content": rec["system"]}, {"role": "user", "content": rec["prompt"]}],
            "chosen": [{"role": "assistant", "content": rec["chosen"]}],
            "rejected": [{"role": "assistant", "content": rec["rejected"]}]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-7)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import DPOConfig, DPOTrainer

    with open(a.data) as f:
        ds = Dataset.from_list([to_conversational(json.loads(x)) for x in f if x.strip()])
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype="auto")
    cfg = DPOConfig(output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr, beta=a.beta,
                    per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
                    bf16=True, logging_steps=10, seed=a.seed, report_to="none")
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok)
    trainer.train()
    trainer.save_model(a.out)


if __name__ == "__main__":
    main()
