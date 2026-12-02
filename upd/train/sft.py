"""Stage 1: supervised fine-tuning of the decomposer (design §4.1, variant D2).

Usage (GPU required)::

    python -m upd.train.sft --data data/decomp/sft.jsonl --model <base-model> \
        --out checkpoints/decomposer-sft [--lora]

Needs ``pip install -e '.[train]'`` (torch, transformers, trl, peft, datasets).
"""

from __future__ import annotations

import argparse
import json


def to_conversational(rec: dict) -> dict:
    return {"prompt": [{"role": "system", "content": rec["system"]}, {"role": "user", "content": rec["prompt"]}],
            "completion": [{"role": "assistant", "content": rec["completion"]}]}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=8192)
    ap.add_argument("--lora", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    with open(a.data) as f:
        rows = [to_conversational(json.loads(line)) for line in f if line.strip()]
    ds = Dataset.from_list(rows)
    cfg = SFTConfig(output_dir=a.out, num_train_epochs=a.epochs, learning_rate=a.lr,
                    per_device_train_batch_size=a.batch, gradient_accumulation_steps=a.grad_accum,
                    max_length=a.max_length, bf16=True, logging_steps=10, save_strategy="epoch",
                    seed=a.seed, report_to="none")
    peft_config = None
    if a.lora:
        from peft import LoraConfig
        peft_config = LoraConfig(r=64, lora_alpha=128, lora_dropout=0.05, target_modules="all-linear",
                                 task_type="CAUSAL_LM")
    trainer = SFTTrainer(model=a.model, args=cfg, train_dataset=ds, peft_config=peft_config)
    trainer.train()
    trainer.save_model(a.out)


if __name__ == "__main__":
    main()
