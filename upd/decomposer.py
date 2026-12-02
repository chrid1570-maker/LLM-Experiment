"""Layer B: task decomposition (design §3.2, §3.5).

* ``MapReduceDecomposer`` (D0): fixed plan, READ on every segment then AGGREGATE.
* ``LLMDecomposer`` with ``few_shot=True`` (D1): prompted decomposer.
* ``LLMDecomposer`` with ``few_shot=False`` pointed at a fine-tuned model (D2/D3).

The decomposer only ever sees the instruction and the top level of the context
index, never the context itself.
"""

from __future__ import annotations

from dataclasses import dataclass

from .plan import Plan, parse_plan, validate
from .units import unit_catalogue

SYSTEM = """You are a decomposer. You turn a task over a (possibly very long) input into a plan made ONLY of the unit prompts listed below. You never see the input itself, only an index of its segments.

Units (signature: purpose):
{catalogue}

Plan format: a JSON object {{"steps": [...]}}. Each step has "id" (s1, s2, ...), "unit", and "input" (an object of parameters, or a single value for the unit's main parameter).
Optional step fields: "map": "#sN" applies the unit to every element of step sN's output ("map": "ALL" maps over every segment) (for READ/SUMMARISE the element is bound to "segment"); "when": "#sN" / "unless": "#sN" run the step only if Bool step sN is true / false.
References: "#sN" is the output of step sN; "ALL" is every segment; "#item" is the current element inside a map.
Rules:
- Use LOCATE before READ when there is more than one segment; never READ all segments unless the task needs information from all of them.
- Use COMPUTE for arithmetic, COMPARE for comparisons, AGGREGATE for count/sum/max/min/argmax/list or to merge many partial results.
- Keep the plan minimal. The last step must be ANSWER.
- Output only the JSON object."""

FEW_SHOT_TEXT = """### Example 1
Question: Tom has 3 boxes with 12 apples each. He gives away 7 apples. How many apples are left?
Index (1 segment):
seg001 [doc 0, pos 1/1] Tom has 3 boxes with 12 apples each.
Plan:
{"steps": [
 {"id": "s1", "unit": "COMPUTE", "input": {"expr": "3 * 12 - 7"}},
 {"id": "s2", "unit": "ANSWER", "input": "#s1"}]}

### Example 2
Question: Which city was the birthplace of the director of the film "Night Harbor"?
Index (64 segments):
seg001 [doc 0, pos 1/64 | Night Harbor] Night Harbor is a 1998 drama film ...
seg002 [doc 0, pos 2/64 | Night Harbor] Plot summary of the film ...
... (60 more segments about films, people and places) ...
seg064 [doc 31, pos 64/64 | Lena Park] Lena Park is a South Korean director ...
Plan:
{"steps": [
 {"id": "s1", "unit": "LOCATE", "input": {"query": "director of the film Night Harbor", "segments": "ALL"}},
 {"id": "s2", "unit": "READ", "map": "#s1", "input": {"query": "Who directed Night Harbor?"}},
 {"id": "s3", "unit": "AGGREGATE", "input": {"set": "#s2", "op": "the director's name"}},
 {"id": "s4", "unit": "LOCATE", "input": {"query": "#s3 born birthplace", "segments": "ALL"}},
 {"id": "s5", "unit": "READ", "map": "#s4", "input": {"query": "Where was #s3 born?"}},
 {"id": "s6", "unit": "AGGREGATE", "input": {"set": "#s5", "op": "the birthplace city"}},
 {"id": "s7", "unit": "ANSWER", "input": "#s6"}]}

### Example 3
Question: Across the three annual reports, what was the total R&D spending?
Index (87 segments):
blk1.001 (seg001–seg030) Annual report 2023: strategy, financial statements, notes ...
blk1.002 (seg031–seg058) Annual report 2024: ...
blk1.003 (seg059–seg087) Annual report 2025: ...
Plan:
{"steps": [
 {"id": "s1", "unit": "LOCATE", "input": {"query": "research and development expenditure total", "segments": "ALL", "k": 6}},
 {"id": "s2", "unit": "READ", "map": "#s1", "input": {"query": "R&D spending amount and its fiscal year"}},
 {"id": "s3", "unit": "FILTER", "input": {"set": "#s2", "condition": "not empty"}},
 {"id": "s4", "unit": "AGGREGATE", "input": {"set": "#s3", "op": "one amount per fiscal year, removing duplicates"}},
 {"id": "s5", "unit": "COMPUTE", "input": {"expr": "sum of the yearly amounts", "values": "#s4"}},
 {"id": "s6", "unit": "ANSWER", "input": "#s5"}]}

### Example 4
Question: Is the statement "The treaty was signed before the war ended" true according to the documents?
Index (12 segments):
seg001 [doc 0, pos 1/12 | Treaty of Arlen] The treaty was signed in 1921 ...
...
Plan:
{"steps": [
 {"id": "s1", "unit": "LOCATE", "input": {"query": "treaty signed date", "segments": "ALL"}},
 {"id": "s2", "unit": "READ", "map": "#s1", "input": {"query": "year the treaty was signed"}},
 {"id": "s3", "unit": "LOCATE", "input": {"query": "war ended year", "segments": "ALL"}},
 {"id": "s4", "unit": "READ", "map": "#s3", "input": {"query": "year the war ended"}},
 {"id": "s5", "unit": "AGGREGATE", "input": {"set": "#s2", "op": "the signing year"}},
 {"id": "s6", "unit": "AGGREGATE", "input": {"set": "#s4", "op": "the year the war ended"}},
 {"id": "s7", "unit": "COMPARE", "input": {"a": "#s5", "b": "#s6", "rel": "<"}},
 {"id": "s8", "unit": "ANSWER", "input": "#s7"}]}
"""


def build_decomposer_input(instruction: str, index: str, n_segments: int,
                           choices: list[str] | None = None, feedback: str | None = None) -> str:
    """The user-turn text given to the decomposer (also the SFT/RL prompt format)."""
    q = instruction
    if choices:
        q += "\nOptions:\n" + "\n".join(f"{chr(65 + i)}. {c}" for i, c in enumerate(choices))
    out = f"Question: {q}\nIndex ({n_segments} segment{'s' if n_segments != 1 else ''}):\n{index}\n"
    if feedback:
        out += f"\nA previous plan failed: {feedback}\nWrite a corrected plan.\n"
    return out + "Plan:"


def system_prompt() -> str:
    return SYSTEM.format(catalogue=unit_catalogue())


@dataclass
class Decomposition:
    plan: Plan | None
    errors: list[str]
    raw: str


class LLMDecomposer:
    def __init__(self, llm, few_shot: bool = True, temperature: float = 0.0, max_tokens: int = 1024):
        self.llm = llm
        self.few_shot = few_shot
        self.temperature = temperature
        self.max_tokens = max_tokens

    def prompt(self, instruction: str, index: str, n_segments: int, choices=None, feedback=None) -> str:
        body = build_decomposer_input(instruction, index, n_segments, choices, feedback)
        return (FEW_SHOT_TEXT + "\n### Task\n" + body) if self.few_shot else body

    def decompose(self, instruction: str, index: str, n_segments: int, choices=None,
                  feedback: str | None = None, temperature: float | None = None) -> Decomposition:
        raw = self.llm.complete(
            self.prompt(instruction, index, n_segments, choices, feedback), system=system_prompt(),
            max_tokens=self.max_tokens,
            temperature=self.temperature if temperature is None else temperature).text
        try:
            plan = parse_plan(raw)
        except ValueError as e:
            return Decomposition(None, [str(e)], raw)
        return Decomposition(plan, validate(plan), raw)


class MapReduceDecomposer:
    """D0: READ every segment, drop empty results, merge, answer. No LLM call."""

    def decompose(self, instruction: str, index: str, n_segments: int, choices=None,
                  feedback: str | None = None, temperature: float | None = None) -> Decomposition:
        plan = parse_plan({"steps": [
            {"id": "s1", "unit": "READ", "map": "ALL", "input": {"query": instruction}},
            {"id": "s2", "unit": "FILTER", "input": {"set": "#s1", "condition": "not empty"}},
            {"id": "s3", "unit": "AGGREGATE", "input": {
                "set": "#s2", "op": "merge into the information needed to answer the question"}},
            {"id": "s4", "unit": "ANSWER", "input": "#s3"}]})
        return Decomposition(plan, [], plan.to_json())
