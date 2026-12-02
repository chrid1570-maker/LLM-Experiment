# Unit-Prompt Decomposition (UPD) for Long-Context Reasoning: Experiment Design

> **Status:** Draft v0.4 · **Last updated:** 2026-12-02
> **Changes in v0.4:** Added §2.2 on what "a fixed set of typed units" means; fixed the §2.4 example plan, which failed the type check; replaced the planned layout with the implementation map (§10).
> **Changes from v0.2 (in v0.3):** Benchmark facts and references checked against their sources. Closer prior work added: Recursive Language Models, ReadAgent and GraphReader. Training-data sources corrected. Hypotheses now follow evidence-based measures of long-context difficulty. Metric definitions and statistical tests made precise.

## 1. Motivation and overview

Long-context models often use far less of their context than their advertised window. RULER found that only about half of the 17 models it tested work reliably at 32k tokens, even though every one of them claims a window of 32k or more [Hsieh et al., 2024]. Models also miss facts placed in the middle of the input [Liu et al., 2024].

Recent analysis shows that **length alone does not decide difficulty**. Accuracy also falls as the evidence gets more spread out, as more evidence is needed, and as more reasoning steps are required. When evidence is scattered, accuracy drops sharply with length. When evidence sits in one place, accuracy stays fairly stable [Qin et al., 2026].

**Unit-Prompt Decomposition (UPD)** is built around that finding. It rewrites **any prompt, whatever its length**, as a **composition of typed unit prompts**. Every unit runs on a bounded slice of at most *L* tokens.

| Role | Model | Responsibility |
|------|-------|----------------|
| **Decomposer** | An LLM fine-tuned for division | Reads the instruction and a compact index of the context, and outputs a plan of unit prompts |
| **Reasoner** | A general LLM (frozen, or lightly tuned) | Runs each unit prompt on a context slice of at most *L* tokens |

**Design goal: length invariance.** The same unit set, the same composition grammar and the same division algorithm apply to a 200-token question and to an input of millions of tokens. A short prompt is simply the case where the context fits in one segment.

### 1.1 Research questions

- **RQ1 (Units):** Can a small, fixed set of typed unit prompts express the reasoning that both short and long-context tasks need?
- **RQ2 (Division):** Can one division method turn any prompt, short or long, into a valid and faithful composition of units?
- **RQ3 (Long-context reasoning):** With the same reasoner, does UPD beat full-context prompting, retrieval-augmented generation (RAG) and existing long-context agents and scaffolds? Does the advantage grow with length?
- **RQ4 (No short-prompt cost):** Does UPD stay as accurate as standard prompting on short prompts?

### 1.2 Hypotheses

- **H1 (Length):** Full-context baselines degrade with length. UPD's accuracy curve is flatter, because no reasoner call sees more than *L* tokens.
- **H2 (Difficulty measures):** UPD's advantage over full-context prompting grows with *evidence dispersion*, *evidence scope* and *reasoning depth* [Qin et al., 2026]. When evidence is in one place and the task needs one step, the advantage is small.
- **H3 (Trained division):** A trained decomposer beats a few-shot prompted decomposer and beats fixed chunk pipelines such as map-reduce and Chain-of-Agents.
- **H4 (Short prompts):** On short prompts, UPD's accuracy is statistically no worse than Chain-of-Thought (CoT), tested for non-inferiority with a 1-point margin.

---

## 2. Phase 1: Define the basic unit prompts

### 2.1 Design principles

Every unit prompt must be:

1. **Atomic:** it performs one cognitive operation.
2. **Typed:** its inputs and output have declared types (`Segment`, `Text`, `Number`, `Entity`, `Bool`, `Set`).
3. **Bounded:** it runs on at most *L* tokens of context, with *L* = 4k by default.
4. **Verifiable:** its output can be checked by a rule, a tool or a lightweight model.
5. **Composable:** a unit's output can be passed directly as another unit's input.

### 2.2 What "a fixed set of typed units" means

- **Fixed set:** the decomposer may only build plans from the closed list of units below. It cannot invent new kinds of steps. This works like a small programming language with a few built-in functions: endless programs are possible, but only by combining those functions.
- **Typed:** each unit declares the type of its inputs and output, for example `COMPARE: (Number, Number, rel) → Bool`. A plan can therefore be **checked before it runs**. Passing a `Bool` into `COMPUTE`, which expects numbers, is rejected without calling the LLM.

Here is the same question decomposed two ways: *"Was 2024 revenue higher than 2023's?"*, asked over a 200-page report.

| Free-form sub-questions (prior work) | Fixed, typed units (UPD) |
|--------------------------------------|--------------------------|
| 1. "Find the revenue for each year." <br> 2. "Figure out which is bigger and explain." | `s1 = LOCATE("revenue figures", ALL) → Set⟨Segment⟩` <br> `s2 = READ("2024 revenue", map s1) → Number` <br> `s3 = READ("2023 revenue", map s1) → Number` <br> `s4 = COMPARE(s2, s3, ">") → Bool` <br> `s5 = ANSWER(s4)` |
| The steps are open-ended text: they can be vague or too large, and they cannot be checked automatically | Each step is bounded, can be checked, and runs the same way whatever the document's length |

**Why it matters:**
1. Plans and step outputs can be validated, and `COMPUTE` can be run by a tool.
2. Every unit sees at most *L* tokens, so a longer input means more `READ` calls, not harder ones.
3. Short and long prompts share one vocabulary.
4. The decomposer learns to choose and wire together 11 options, not to write open text.
5. Every error can be traced to a specific unit.

**Where it sits among existing methods:** Recursive Language Models plan with free-form code, and Divide-or-Conquer with free-form sub-questions. UPD is more constrained than both. Experiment 7 (typed vs. untyped units) tests whether that constraint actually helps.

### 2.3 Unit set (v0)

| ID | Unit | Signature | Purpose |
|----|------|-----------|---------|
| **Context units** ||||
| C1 | `LOCATE` | (query, Set⟨Segment⟩) → Set⟨Segment⟩ | Select the segments likely to hold relevant evidence |
| C2 | `READ` | (query, Segment) → Value ∣ ∅ | Extract the requested information from one segment, or return ∅ if it is absent |
| C3 | `SUMMARISE` | (Segment, focus) → Text | Compress one segment with respect to a focus |
| **Reasoning units** ||||
| R1 | `RETRIEVE` | query → Fact | Recall world knowledge from outside the context |
| R2 | `COMPUTE` | expr(values) → Number | Arithmetic; sent to a calculator tool |
| R3 | `COMPARE` | (a, b, rel) → Bool | Compare two values |
| R4 | `FILTER` | (Set, condition) → Set | Keep the items that meet a condition |
| R5 | `AGGREGATE` | Set → Value | count / sum / max / min / list / merge |
| R6 | `INFER` | premises → conclusion | One step of deduction |
| R7 | `VERIFY` | (claim, evidence) → Bool | Check a step's result |
| R8 | `ANSWER` | values → final answer | Format the final response |

The set will be refined from data (§2.5). The goal is the **smallest set that still covers at least 95% of annotated reasoning steps** across both short and long benchmarks.

### 2.4 Composition grammar

Units combine into a **directed acyclic graph (DAG)** using five operators:

- **Sequence:** `A → B`, where B uses A's output.
- **Parallel:** `{A, B} → C`, where A and B are independent.
- **Map:** apply a unit to every element of a set, for example `READ` over every located segment.
- **Conditional:** `if VERIFY(x) then A else B`.
- **Recurse:** if a unit's input is still longer than *L*, divide that sub-problem again with the same algorithm (§3.3).

Example plan for a long-context question:

```json
{
  "question": "Across the three annual reports, in which year did R&D spending grow the most?",
  "context_index": ["seg01: Report 2023, Sec 1–3", "...", "seg87: Report 2025, Notes"],
  "steps": [
    {"id": "s1", "unit": "LOCATE",    "input": {"query": "R&D expenditure figures", "segments": "ALL"}},
    {"id": "s2", "unit": "READ",      "map": "#s1", "input": {"query": "R&D spending and fiscal year"}},
    {"id": "s3", "unit": "FILTER",    "input": {"set": "#s2", "condition": "value is not ∅"}},
    {"id": "s4", "unit": "AGGREGATE", "input": {"set": "#s3", "op": "the fiscal year with the largest year-over-year increase"}},
    {"id": "s5", "unit": "ANSWER",    "input": "#s4"}
  ]
}
```

On a short prompt there is only one segment, so `LOCATE` drops out and the plan reduces to the reasoning units alone.

### 2.5 Validating the unit set

- **Coverage:** annotate 200 development problems from each benchmark, using model annotations spot-checked by hand. Measure the share of steps that map onto a unit.
- **Inter-annotator agreement:** two annotators label the same 100 problems, and agreement is measured with Cohen's κ (target ≥ 0.7).
- **Granularity ablation:** compare a coarse set (about 6 units), the default set (11 units) and a fine set (about 20 units).

---

## 3. Phase 2: A division method for all prompts, short or long

The method has two layers and runs the same steps on every prompt.

### 3.1 Layer A: Context segmentation (deterministic)

1. **Separate** the prompt into an *instruction* (the task or question) and a *context* (documents, history, data).
2. **Split** the context into segments of at most *L* tokens. Splits follow natural boundaries in this order: document, then section, then paragraph, then sentence. Adjacent segments overlap by 10%.
3. **Index** each segment with an ID, its position, a heading, and a summary of about *s* = 30 tokens. The index is therefore about *s*/*L* of the context's size, roughly 1/130 when *L* = 4k.
4. **Hierarchical index:** if the index itself is longer than *L*, group its entries into blocks and summarise each block, so every level of the index fits in *L* tokens. The number of levels grows only logarithmically with input length.
5. **Short-prompt case:** if the context is *L* tokens or fewer, it forms exactly one segment and Layer A changes nothing.

### 3.2 Layer B: Task decomposition (learned)

The decomposer reads the **instruction and the top level of the index, never the full context**, and outputs a DAG of units (§2.4). Its input therefore stays bounded however long the prompt is.

### 3.3 Recursion

If a unit's input exceeds *L* tokens at execution time, the executor calls the decomposer again on that sub-problem. Examples are a `Map` result too large to `AGGREGATE` in one call, or a step that needs a lower level of the hierarchical index. Recursion depth is capped at 3.

### 3.4 Training data for the decomposer

1. **Length-scaled synthetic data.** This is the core of the training data.
   - **Seed problems with gold decompositions:** QDMR / Break, StrategyQA and MuSiQue all provide question decompositions.
   - **Seed problems with gold supporting facts only:** HotpotQA and 2WikiMultiHopQA. For these, decompositions come from the teacher model (step 2).
   - **Lengthening:** spread the supporting facts through distractor text, as BABILong does with bAbI, at lengths of 1k, 4k, 16k, 64k and 128k tokens. The KeyChain method in LoongRL is a related way of building such data [Wang et al., 2026].
   - The **reasoning DAG stays the same while the context grows**. Only the `LOCATE` / `READ` steps change, which teaches the decomposer that length changes *where* to look, not *how* to reason.
2. **Teacher generation:** a strong LLM writes *k* = 5–10 candidate DAGs for each training problem, prompted with the unit definitions, the instruction and the context index.
3. **Execution filtering:** keep a DAG only if it parses, has correct types, uses only valid units, and **leads to the correct final answer** when run.
4. **Minimality preference:** among correct DAGs, prefer the one with the fewest reasoner calls.
5. **Quality audit:** check a random 5% sample by hand for faithfulness.

### 3.5 Division approaches to compare

| Variant | Description |
|---------|-------------|
| D0 | Fixed map-reduce: `READ` on every segment, then one `AGGREGATE` |
| D1 | Few-shot prompted decomposer, with no training |
| D2 | Supervised fine-tuning (SFT) on the filtered DAGs |
| D3 | SFT followed by reinforcement learning (RL) with GRPO [Shao et al., 2024], rewarding correct execution |

---

## 4. Phase 3: Train the decomposer and run the reasoner

### 4.1 Decomposer training

- **Base model:** an open-weight model with roughly 7–8B parameters. Also try a model of about 1–3B, to see whether a cheap decomposer is enough.
- **Stage 1, SFT:** train on (instruction + index → DAG) pairs from §3.4.
- **Stage 2, RL (GRPO) or DPO.** The reward for each sampled DAG is

  ```
  R = 1[final answer correct] + λ₁·1[valid DAG] − λ₂·(number of reasoner calls) − λ₃·1[type error]
  ```

  Choose λ values on the development set. Training follows a curriculum over context lengths from 1k to 128k tokens.

### 4.2 Reasoner and executor

- **Reasoner:** a general instruction-tuned LLM with a native window of at least 128k tokens, so that the full-context baselines can run on the same model. **Every method uses this same reasoner.**
- **Executor:** a lightweight program that:
  1. runs the steps in topological order, and runs independent steps and `Map` branches in parallel,
  2. replaces `#sN` references with earlier outputs,
  3. sends each unit prompt to the reasoner with at most *L* tokens of context, or to a tool for `COMPUTE`,
  4. runs `VERIFY` units, and on failure retries the step or asks the decomposer to re-plan, up to a fixed budget,
  5. triggers recursion (§3.3) when a unit's input exceeds *L*.

### 4.3 System diagram

```
             ┌─────────────────┐  instruction + index  ┌──────────────┐  JSON DAG  ┌──────────────┐
 Prompt ────►│ Layer A:        │──────────────────────►│  Decomposer  │───────────►│   Executor   │──► Answer
 (any length)│ segment & index │                       └──────────────┘            └──────┬───────┘
             └────────┬────────┘                              ▲                           │ unit prompts
                      │ segments (≤ L tokens each)            │ re-plan / recurse         ▼ (≤ L tokens)
                      └───────────────────────────────────────┴──────────────────┌──────────────┐
                                                                                  │   Reasoner   │ (+ tools)
                                                                                  └──────────────┘
```

---

## 5. Phase 4: Compare reasoning ability with other methods

### 5.1 Baselines

All baselines use the **same reasoner model** wherever the method allows it.

| Category | Method |
|----------|--------|
| Full context | Direct answering; full-context CoT. Inputs longer than the reasoner's window are middle-truncated, and this is reported |
| Retrieval | RAG: top-*k* segments from the same segmentation, followed by CoT |
| Fixed chunk pipelines | Map-reduce (= D0); Chain-of-Agents [Zhang et al., 2024] |
| Memory / graph agents | ReadAgent [Lee et al., 2024]; GraphReader [arXiv:2406.14550] |
| Recursive scaffolds | Recursive Language Models (RLM) [Zhang, Kraska & Khattab, 2025] |
| Decomposition | Least-to-Most; Decomposed Prompting; distilled decomposer + solver in the style of Divide-or-Conquer [Wu et al., 2024] |
| Long-context RL | A reasoner trained with LoongRL [Wang et al., 2026], as a reference for gains from training rather than from the scaffold |
| UPD ablations | Few-shot decomposer (D1); untyped free-form sub-questions; no `VERIFY` or re-planning; no recursion; no hierarchical index |

### 5.2 Benchmarks

| Benchmark | Facts relevant to this study | Native metric |
|-----------|------------------------------|---------------|
| **BABILong** [Kuratov et al., 2024] | 20 bAbI reasoning tasks hidden in long text; splits up to 10M tokens; length is controllable | Accuracy |
| **RULER** [Hsieh et al., 2024] | Synthetic; 13 tasks in 4 categories (retrieval, multi-hop tracing, aggregation, QA); length is configurable | Accuracy |
| **LongBench v2** [Bai et al., 2024] | 503 multiple-choice questions; contexts of 8k–2M **words**; evaluation only | Accuracy |
| **LongBench Pro** [2026] | 1,500 natural samples in English and Chinese; 11 main tasks; 8k–256k tokens; labels full or partial dependency on the context | Task-specific metrics |
| **Loong** [Wang et al., 2024] | Multi-document QA (finance, law, papers); 4 task types: spotlight locating, comparison, clustering, chain of reasoning; 10k to more than 200k tokens; every document is needed | GPT-4-judged average score and perfect rate |
| **LooGLE v2** [2025] | 1,934 closed-form questions; 16k–2M tokens; law, finance, games, code | Accuracy |
| **Short-prompt control** | GSM8K, StrategyQA, HotpotQA (distractor setting, original length), BIG-Bench Hard (subset) | Exact match / F1 |

Each benchmark is reported with its **native metric**. For Loong, keep the benchmark's judge protocol and fix the judge model across all methods. The decomposer is **never trained on evaluation data**, and evaluation-only benchmarks are used for testing only.

### 5.3 Metrics

- **Primary:** native-metric score in each length bucket: ≤8k, 8–32k, 32–128k, 128k–1M, and more than 1M tokens where available.
- **Length robustness:**
  - *Degradation slope:* the fitted change in score per doubling of length.
  - *Relative effective length:* the longest length bucket in which the score is still at least 85% of the method's own score at ≤8k tokens. This is our own definition. RULER instead uses an absolute threshold, set by Llama-2-7B's score at 4k tokens, and we report that as well on RULER.
- **Difficulty breakdown:** scores grouped by evidence dispersion, evidence scope and reasoning depth [Qin et al., 2026], and by LongBench Pro's full versus partial dependency label.
- **Evidence position:** scores by where the key facts sit (start, middle or end) on BABILong and RULER.
- **Efficiency:** total input and output tokens, number of reasoner calls, wall-clock latency, and how each grows with input length.
- **Division quality:** DAG validity rate, number of steps, `LOCATE` recall of the gold evidence segments (on synthetic data, where these are known), and faithfulness.
- **Error attribution:** for each failure, whether segmentation, `LOCATE`, decomposition or a reasoner step caused it.

### 5.4 Key experiments

1. **Length-scaling curves (main result):** BABILong and RULER from 1k to 1M tokens, comparing all methods (tests H1).
2. **Realistic long-context comparison:** LongBench v2, LongBench Pro, Loong and LooGLE v2 (tests RQ3).
3. **Difficulty analysis:** UPD's gain over full-context CoT, grouped by dispersion, scope and depth (tests H2).
4. **Short-prompt control:** a non-inferiority test of UPD against CoT (tests H4).
5. **Division ablation:** D0 to D3, and decomposer size of about 1B, 3B and 8B (tests H3).
6. **Segment size *L*:** 1k, 2k, 4k and 8k tokens, trading accuracy against the number of calls.
7. **Unit-set ablation:** coarse, default and fine sets, plus untyped sub-questions (tests RQ1).
8. **Length generalisation:** train the decomposer on contexts of at most 32k tokens and test on longer ones.
9. **Compute-matched comparison:** compare at equal total-token budgets, for example against full-context CoT with Self-Consistency.

### 5.5 Statistical protocol

- Report the mean ± standard deviation over **3 random seeds** for sampled decoding.
- Give 95% bootstrap confidence intervals for each benchmark and length bucket.
- **Paired tests on the same items:** McNemar's test for binary metrics. For continuous metrics, such as Loong's score, use the paired bootstrap or the Wilcoxon signed-rank test. Apply Holm correction for multiple comparisons.
- **H4:** a non-inferiority test using the one-sided lower bound of a 95% confidence interval on the accuracy difference, with margin δ = 1 point.

---

## 6. Related work and novelty

| Line of work | Representative papers | How UPD differs |
|--------------|----------------------|-----------------|
| Fixed chunk pipelines | Chain-of-Agents [Zhang et al., 2024]; Chow–Liu chunk ordering for Chain-of-Agents [Gupta et al., 2026] | These process chunks in a fixed or reordered sequence. UPD learns a task-specific DAG that can be parallel, conditional or recursive |
| Memory and graph agents | ReadAgent [Lee et al., 2024]; GraphReader [2024] | These build a gist memory or a graph and explore it with a prompted agent. UPD uses a trained decomposer and a closed vocabulary of typed units |
| Recursive scaffolds | Recursive Language Models [Zhang, Kraska & Khattab, 2025] | **Closest prior work.** An RLM keeps the prompt in a programming environment and writes free-form code that calls the model on snippets, and its authors also post-train an 8B RLM. UPD restricts plans to a typed, checkable unit grammar, trains a separate decomposer, and tests length invariance explicitly, including on short prompts |
| Long-context RL | LoongRL [Wang et al., 2026] | That work improves one model's native long-context reasoning. The two approaches are complementary |
| Trained decomposer + separate solver | Divide-or-Conquer [Wu et al., 2024]; Decomposer–Responser distillation [Li et al., 2024] | Those works target short multi-hop QA with free-form sub-questions, and have no handling of long contexts |
| DAG planning | GAP [Wu et al., 2025]; PLAN-TUNING [2025]; Select-Then-Decompose [2025] | Those works plan tool calls or sub-tasks, not a segmented long context |
| Atomic reasoning units | Atomic Reasoner [Liu et al., 2025] | Its units are not bounded in context and are not tested for length invariance |

**Claimed contribution:** one **length-invariant division method**, consisting of typed and bounded unit prompts, deterministic hierarchical segmentation, and a separately trained decomposer optimised by execution reward. It is evaluated by **how accuracy changes with length and with evidence dispersion, scope and depth**, from short prompts to millions of tokens, against fixed-pipeline, agentic and recursive baselines.

**What must be shown to support the claim:** UPD must beat RLM and Chain-of-Agents with the same reasoner at matched compute. In addition, the typed-unit ablation (experiment 7) must show that the typed unit grammar itself contributes to the gain.

---

## 7. Expected results (pre-registered predictions)

- Full-context baselines lose most of their accuracy beyond 32k tokens on tasks with scattered evidence. UPD stays much flatter.
- UPD beats Chain-of-Agents most clearly on aggregation and comparison tasks, such as Loong's comparison and clustering tasks, where evidence is non-sequential.
- UPD's gain over full-context CoT is small for localised, single-hop evidence, such as simple retrieval in RULER.
- On short prompts, UPD is non-inferior to CoT.
- The main cost is more reasoner calls. Because `Map` branches run in parallel, latency grows more slowly than total token count.
- Most remaining errors are **`LOCATE` misses**, where the evidence is never found.

---

## 8. Risks and mitigations

| Risk | Mitigation |
|------|------------|
| Evidence is split across a segment boundary | Overlap segments by 10%; allow `READ` on adjacent segment pairs |
| The index loses information `LOCATE` needs | Hierarchical index; combine summaries with keyword or embedding search inside `LOCATE` |
| Too many calls on very long inputs | Penalise reasoner calls in the reward; cap `Map` fan-out; hierarchical `LOCATE` |
| Errors compound across many steps | `VERIFY` units and re-planning |
| Full-context baselines cannot run beyond the reasoner's window | Report truncated results separately, and compare at lengths within the window as well |
| The comparison favours UPD unfairly | Same reasoner for all methods; compute-matched comparisons; all prompts and code published |
| Leakage between training and evaluation data | Strict splits; n-gram overlap checks; evaluation-only benchmarks never used for training |
| LLM-judge bias on Loong | Fix the judge model; check a sample of judgments by hand |

---

## 9. Timeline (indicative)

| Weeks | Milestone |
|-------|-----------|
| 1–2 | Finalise the unit set; implement segmentation, the hierarchical index and the executor |
| 3–4 | Build length-scaled synthetic data; generate and filter DAGs |
| 5–6 | Train the decomposer (SFT, then RL) |
| 7–8 | Run baselines, including RLM and Chain-of-Agents; produce the length-scaling curves |
| 9–10 | Run realistic benchmarks, the difficulty analysis, ablations and the short-prompt control |
| 11–12 | Analyse errors and write up |

---

## 10. Implementation

The design is implemented in this repository. See `README.md` for setup and the run order.

| Design section | Code |
|----------------|------|
| §2 Unit set, types, grammar | `upd/units.py`, `upd/types.py`, `upd/plan.py` (parsing and static type checking) |
| §3.1 Layer A: segmentation, hierarchical index | `upd/segmentation.py` |
| §3.2 Layer B: decomposers D0–D3 | `upd/decomposer.py` |
| §3.3 Recursion; §4.2 Executor | `upd/units.py` (`bounded_reduce`), `upd/executor.py`, `upd/pipeline.py` (re-planning, fallback) |
| §3.4 Length-scaled data; teacher generation and filtering | `upd/data/synth.py`, `upd/data/teacher.py`, `upd/data/build.py` |
| §4.1 SFT, GRPO with execution reward, DPO | `upd/train/sft.py`, `upd/train/grpo.py`, `upd/train/reward.py`, `upd/train/dpo.py` |
| §5.1 Baselines | `upd/baselines/methods.py`; ReadAgent, GraphReader and RLM through `external/` adapters |
| §5.2 Benchmarks | `upd/data/loaders.py` |
| §5.3 Metrics, error attribution | `upd/eval/metrics.py`, `upd/analysis/errors.py`, `upd/analysis/coverage.py` |
| §5.4 Experiments 1–9 | `configs/experiments/*.yaml`, run with `upd/eval/run.py` |
| §5.5 Statistics and report | `upd/eval/stats.py`, `upd/eval/report.py` |

---

## 11. References

**Long-context methods**
- Zhang, Y. et al., 2024. *Chain of Agents: Large Language Models Collaborating on Long-Context Tasks.* NeurIPS 2024. arXiv:2406.02818
- Gupta, N., Singh, V. et al., 2026. *Chow-Liu Ordering for Long-Context Reasoning in Chain-of-Agents.* ICLR 2026 Workshop (MemAgents). arXiv:2603.09835
- Lee, K.-H., Chen, X., Furuta, H., Canny, J., Fischer, I., 2024. *A Human-Inspired Reading Agent with Gist Memory of Very Long Contexts* (ReadAgent). ICML 2024. arXiv:2402.09727
- *GraphReader: Building Graph-based Agent to Enhance Long-Context Abilities of Large Language Models.* 2024. arXiv:2406.14550
- Zhang, A. L., Kraska, T., Khattab, O., 2025. *Recursive Language Models.* arXiv:2512.24601
- Wang, S., Zhang, G., Zhang, L. L. et al., 2026. *LoongRL: Reinforcement Learning for Advanced Reasoning over Long Contexts.* ICLR 2026. arXiv:2510.19363

**Long-context evaluation and analysis**
- Hsieh, C.-P. et al., 2024. *RULER: What's the Real Context Size of Your Long-Context Language Models?* COLM 2024. arXiv:2404.06654
- Kuratov, Y. et al., 2024. *BABILong: Testing the Limits of LLMs with Long Context Reasoning-in-a-Haystack.* arXiv:2406.10149
- Bai, Y. et al., 2024. *LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks.* arXiv:2412.15204
- *LongBench Pro: A More Realistic and Comprehensive Bilingual Long-Context Evaluation Benchmark.* 2026. arXiv:2601.02872
- Wang, M. et al., 2024. *Leave No Document Behind: Benchmarking Long-Context LLMs with Extended Multi-Doc QA* (Loong). EMNLP 2024. arXiv:2406.17419
- *LooGLE v2: Are LLMs Ready for Real World Long Dependency Challenges?* NeurIPS 2025. arXiv:2510.22548
- Qin, S. et al., 2026. *Beyond Context Length: Characterising the Difficulty of Long-Context Reasoning.* arXiv:2610.22067
- Liu, N. F. et al., 2024. *Lost in the Middle: How Language Models Use Long Contexts.* TACL 2024.

**Decomposition, planning and training**
- Wu, Z., Bai, H., Zhang, A. et al., 2024. *Divide-or-Conquer? Which Part Should You Distill Your LLM?* Findings of EMNLP 2024. arXiv:2402.15000
- Li, X., He, S., Lei, F. et al., 2024. *Teaching Small Language Models to Reason for Knowledge-Intensive Multi-Hop Question Answering.* Findings of ACL 2024.
- Wu, J. et al., 2025. *GAP: Graph-based Agent Planning with Parallel Tool Use and Reinforcement Learning.* arXiv:2510.25320
- *PLAN-TUNING: Post-Training Language Models to Learn Step-by-Step* (title as shown in search results; check the full title on arXiv). 2025. arXiv:2507.07495
- *Select-Then-Decompose.* EMNLP 2025.
- Liu, J. et al., 2025. *From Chaos to Order: The Atomic Reasoner Framework for Fine-grained Reasoning in Large Language Models.* arXiv:2503.15944
- Shao, Z. et al., 2024. *DeepSeekMath* (introduces GRPO). arXiv:2402.03300
- Zhou, D. et al., 2023. *Least-to-Most Prompting Enables Complex Reasoning in Large Language Models.* ICLR 2023.
- Khot, T. et al., 2023. *Decomposed Prompting: A Modular Approach for Solving Complex Tasks.* ICLR 2023.
- Wolfson, T. et al., 2020. *Break It Down: A Question Understanding Benchmark* (QDMR). TACL.
- Geva, M. et al., 2021. *Did Aristotle Use a Laptop?* (StrategyQA). TACL.
- Trivedi, H. et al., 2022. *MuSiQue: Multihop Questions via Single-hop Question Composition.* TACL.
- Wei, J. et al., 2022. *Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.* NeurIPS 2022.
- Wang, X. et al., 2023. *Self-Consistency Improves Chain of Thought Reasoning in Language Models.* ICLR 2023.
