# LLM-Experiment: Unit-Prompt Decomposition (UPD) for Long-Context Reasoning

UPD rewrites any prompt, short or long, as a plan built from a **fixed set of typed unit prompts** (`LOCATE`, `READ`, `COMPUTE`, `COMPARE`, `AGGREGATE`, ...). Each unit runs on at most *L* tokens of context. A trained **decomposer** LLM writes the plan from the question and a compact index of the input, and a **reasoner** LLM runs the units.

The research design, hypotheses and related work are in **[EXPERIMENT_DESIGN.md](EXPERIMENT_DESIGN.md)**. This README covers the code.

## Status

| Part | State |
|------|-------|
| Units, type checker, plan grammar, executor, segmentation, full UPD pipeline | Implemented and tested offline |
| Baselines: full context (direct, CoT, Self-Consistency), RAG, Chain-of-Agents, Least-to-Most, free-form decomposition | Implemented and tested offline |
| ReadAgent, GraphReader, Recursive Language Models | Adapter interface only (`external/`): wrap each method's official code |
| Length-scaled data, teacher generation and filtering | Implemented |
| SFT, DPO and GRPO training scripts | Written against Hugging Face TRL; **not yet run** (needs GPUs) |
| Experiment configs 1–9, runner, statistics, report | Implemented; smoke-tested with a mock LLM |
| Real results | **None yet.** All numbers so far come from the mock model, which does not reason |

## Install

```bash
pip install -e '.[dev]'            # core + tests (numpy, scipy, pyyaml)
pip install -e '.[hf,plots]'       # + Hugging Face datasets, matplotlib
pip install -e '.[train]'          # + torch, transformers, trl, peft (GPU machines)
python -m pytest                   # offline test suite
```

## Run order

**0. Smoke test (offline, no GPU)**

```bash
python scripts/make_toy_data.py
python -m upd.eval.run --config configs/experiments/smoke_mock.yaml
python -m upd.eval.report --results results/smoke --reference upd_d1
```

**1. Serve models.** Start OpenAI-compatible servers, e.g. with vLLM, and fill in the `REPLACE_*` entries in `configs/models.yaml`. Every method uses the same `reasoner`, which needs a window of at least 128k tokens for the full-context baselines.

```bash
vllm serve <reasoner-model> --port 8001 --max-model-len 131072
vllm serve <decomposer-base-model> --port 8002
```

**2. Build decomposer training data** (design §3.4)

```bash
python -m upd.data.build synth --source hotpotqa --split train --limit 5000 \
    --lengths 1000 4000 16000 32000 64000 128000 --placements dispersed clustered \
    --out data/synth/hotpot_train.jsonl
python -m upd.data.build teacher --examples data/synth/hotpot_train.jsonl --k 8 --out data/decomp/
```

Split the RL data into one file per length for the curriculum:

```bash
python -m upd.data.build split-rl --rl data/decomp/rl.jsonl --out-prefix data/decomp/rl_
```

**3. Train the decomposer** (design §4.1)

```bash
python -m upd.train.sft  --data data/decomp/sft.jsonl --model <decomposer-base-model> --out checkpoints/decomposer-sft
python -m upd.train.grpo --data data/decomp/rl_4000.jsonl data/decomp/rl_32000.jsonl data/decomp/rl_128000.jsonl \
    --model checkpoints/decomposer-sft --out checkpoints/decomposer-grpo \
    --reasoner-model <reasoner-model> --reasoner-url http://localhost:8001/v1
# alternative to GRPO:
python -m upd.train.dpo  --data data/decomp/dpo.jsonl --model checkpoints/decomposer-sft --out checkpoints/decomposer-dpo
```

Serve the checkpoints as `decomposer_sft` and `decomposer_grpo` (see `configs/models.yaml`).

**4. Build evaluation sets.** Generate the synthetic evaluation sets from HotpotQA validation and MuSiQue dev, and fetch RULER, Loong, LooGLE v2, LongBench Pro and StrategyQA as described in `data/README.md`.

**5. Run the experiments** (design §5.4)

| Config | Experiment |
|--------|-----------|
| `exp1_length_scaling.yaml` | 1. Accuracy vs length (BABILong, RULER) |
| `exp1b_external_baselines.yaml` | ReadAgent, GraphReader and RLM on experiments 1–2 |
| `exp2_realistic.yaml` | 2. LongBench v2, LongBench Pro, Loong, LooGLE v2 |
| `exp3_difficulty.yaml` | 3. Gain vs evidence dispersion, scope and depth |
| `exp4_short_control.yaml` | 4. Short-prompt non-inferiority |
| `exp5_division_ablation.yaml` | 5. Decomposers D0–D3 |
| `exp6_segment_size.yaml` | 6. Segment size *L* |
| `exp7_unit_ablation.yaml` | 7. Typed units vs free-form sub-questions |
| `exp8_length_generalisation.yaml` | 8. Train on ≤32k, test longer |
| `exp9_compute_matched.yaml` | 9. Compute-matched comparison |
| `ablation_upd_components.yaml` | No re-planning, no recursion, BM25-only `LOCATE` |

```bash
python -m upd.eval.run --config configs/experiments/exp1_length_scaling.yaml --limit 20   # quick check first
python -m upd.eval.run --config configs/experiments/exp1_length_scaling.yaml
python -m upd.eval.report --results results/exp1_length_scaling --reference upd_d3 --plots
python -m upd.eval.report --results results/exp4_short_control --reference upd_d3 \
    --short-control gsm8k hotpotqa_short strategyqa --margin 0.01
```

Runs can be resumed: finished examples are skipped. The report gives scores with 95% bootstrap confidence intervals, scores per length bucket, degradation slope, relative effective length, scores grouped by evidence dispersion and placement, paired tests with Holm correction, non-inferiority, plan-quality statistics and error attribution.

## Code map

```
upd/
├── units.py          fixed set of typed units + implementations; bounded recursive reduce
├── types.py          type system and Segment
├── plan.py           JSON plan grammar, parsing, static validation, topological order
├── segmentation.py   Layer A: bounded segments, overlap, hierarchical index
├── decomposer.py     Layer B: D0 map-reduce, D1 few-shot, D2/D3 trained (zero-shot prompt)
├── executor.py       parallel DAG execution, map, conditionals, retries
├── pipeline.py       UPDSystem: segment → decompose → validate → execute → re-plan/fallback
├── llm.py            OpenAI-compatible client, usage tracking, input-size limit, cache, mock
├── prompts.py        every prompt template
├── baselines/        full context, RAG, Chain-of-Agents, Least-to-Most, free-form, external
├── data/             loaders, length-scaled synthesis, teacher data generation, CLI
├── train/            SFT, DPO, GRPO with execution reward
├── eval/             runner, metrics, statistics, judge, report
└── analysis/         plan quality, error attribution, unit coverage and annotator agreement
```

## Notes and limitations

- **The bounded property is enforced.** The reasoner client raises an error if any UPD call exceeds *L* + 1,536 tokens, where the extra room holds the prompt template and the query.
- **Token counts are approximate** (about 4 characters per token) unless you install the reasoner's tokenizer with `upd.tokens.set_tokenizer`.
- **Seeds only matter for sampled decoding.** With temperature 0, the three seeds give identical runs. The reasoner cache in `configs/models.yaml` makes the repeats free.
- **The Chain-of-Agents prompts are adapted from the paper's description,** and the Loong judge is a generic one. For numbers to compare against published results, use each benchmark's official scorer.
- **Hugging Face dataset IDs and field names** in `upd/data/loaders.py` were correct when written. If one changes, export the data to JSONL and use the `jsonl` loader.
