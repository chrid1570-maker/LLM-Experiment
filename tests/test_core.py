"""Offline tests for the UPD core (no GPU, no network)."""

import json
import re

import pytest

from upd.decomposer import LLMDecomposer, MapReduceDecomposer, build_decomposer_input
from upd.executor import Executor
from upd.llm import InputTooLongError, MockLLM, TrackedLLM
from upd.plan import PlanParseError, extract_json, parse_plan, topo_levels, validate
from upd.segmentation import Document, segment_context, split_prompt
from upd.tokens import count_tokens, truncate_middle
from upd.units import UnitContext, parse_number, safe_eval

# ------------------------------------------------------------------ helpers


def oracle(prompt, system=None):
    """A deterministic mock that 'reads' by substring matching, for exact assertions."""
    if prompt.startswith("You are given one segment"):
        seg = prompt.split("\n\nRequest:")[0]
        req = prompt.split("Request:")[-1].lower()
        if "director" in req or "directed" in req:
            m = re.search(r"directed by ([A-Z]\w+ [A-Z]\w+)", seg)
            return f"Answer: {m.group(1)}" if m else "Answer: NONE"
        if "born" in req:
            m = re.search(r"born in ([A-Z][\w ]+?)\.", seg)
            return f"Answer: {m.group(1)}" if m else "Answer: NONE"
        if "revenue" in req:
            m = re.search(r"revenue (?:was|of) \$?([\d.]+)", seg)
            return f"Answer: {m.group(1)}" if m else "Answer: NONE"
        return "Answer: NONE"
    if prompt.startswith("Below is an index"):
        q = prompt.split("Query:")[1].split("\n")[0].lower()
        words = [w for w in re.findall(r"\w+", q) if len(w) > 3]
        ids = [line.split()[0] for line in prompt.split("Index:")[1].split("\n")
               if line.startswith("seg") and any(w in line.lower() for w in words)]
        return ", ".join(ids) or "NONE"
    if prompt.startswith("Combine the following items"):
        items = [x[2:] for x in prompt.split("Items:\n")[1].split("\n") if x.startswith("- ")]
        return f"Answer: {items[0] if items else 'NONE'}"
    if prompt.startswith("Answer the question using"):
        vals = prompt.split("Intermediate results:\n")[1].split("\n\n")[0]
        first = vals.split("\n")[0].lstrip("- ")
        return f"Final answer: {first}"
    if prompt.startswith("Summarise"):
        return "summary"
    return "Answer: NONE"


def make_ctx(text_or_docs, L=200, llm=None, question="q"):
    seg = segment_context(text_or_docs, L=L)
    llm = llm or TrackedLLM(MockLLM(oracle), max_input_tokens=L + 1536)
    return seg, UnitContext(reasoner=llm, segments=seg.segments, index_lines=seg.levels[0].entries,
                            question=question, L=L, locate_mode="bm25", locate_k=3)


# ------------------------------------------------------------------ tokens & segmentation


def test_truncate_middle_keeps_head_and_tail():
    text = "HEAD " + "x " * 5000 + " TAIL"
    out = truncate_middle(text, 100)
    assert count_tokens(out) <= 100 and out.startswith("HEAD") and out.endswith("TAIL")


def test_segments_are_bounded_and_cover_text():
    paras = [f"Paragraph {i}. " + "word " * 60 for i in range(50)]
    seg = segment_context("\n\n".join(paras), L=200)
    assert seg.n_segments > 5
    assert all(s.n_tokens <= 200 for s in seg.segments)
    joined = " ".join(s.text for s in seg.segments)
    assert all(f"Paragraph {i}." in joined for i in range(50))


def test_short_context_is_single_segment():
    seg = segment_context("A short question context.", L=4096)
    assert seg.n_segments == 1 and len(seg.levels) == 1


def test_hierarchical_index_fits_budget():
    docs = [Document("Fact number %d is about topic %d. " % (i, i) * 3, f"Doc {i}") for i in range(400)]
    seg = segment_context(docs, L=120, index_budget=400)
    assert len(seg.levels) >= 2
    assert count_tokens(seg.top_index) <= 400


def test_split_prompt():
    instr, ctx = split_prompt("Doc text one.\n\nDoc text two.\n\nWhat is in doc two?")
    assert instr == "What is in doc two?" and "Doc text one." in ctx


# ------------------------------------------------------------------ plans


def test_parse_and_validate_good_plan():
    p = parse_plan('```json\n{"steps": [{"id": "s1", "unit": "LOCATE", "input": {"query": "x", "segments": "ALL"}},'
                   '{"id": "s2", "unit": "READ", "map": "#s1", "input": {"query": "x"}},'
                   '{"id": "s3", "unit": "ANSWER", "input": "#s2"}]}\n```')
    assert validate(p) == []
    assert [len(level) for level in topo_levels(p)] == [1, 1, 1]


@pytest.mark.parametrize("steps,needle", [
    ([{"id": "s1", "unit": "FOO", "input": "x"}], "unknown unit"),
    ([{"id": "s1", "unit": "READ", "input": {"query": "x"}}, {"id": "s2", "unit": "ANSWER", "input": "#s1"}],
     "missing required parameter 'segment'"),
    ([{"id": "s1", "unit": "COMPARE", "input": {"a": 1, "b": 2, "rel": "<"}},
      {"id": "s2", "unit": "COMPUTE", "input": {"expr": "1+1", "values": "#s1"}},
      {"id": "s3", "unit": "LOCATE", "input": {"query": "q", "segments": "#s1"}},
      {"id": "s4", "unit": "ANSWER", "input": "#s2"}], "expects Set<Segment>"),
    ([{"id": "s1", "unit": "ANSWER", "input": "#s2"}, {"id": "s2", "unit": "ANSWER", "input": "#s1"}], "cycle"),
    ([{"id": "s1", "unit": "COMPUTE", "input": {"expr": "1"}}], "no ANSWER step"),
    ([{"id": "s1", "unit": "READ", "map": "#s2", "input": {"query": "x"}},
      {"id": "s2", "unit": "COMPUTE", "input": {"expr": "1"}}, {"id": "s3", "unit": "ANSWER", "input": "#s1"}],
     "cannot map"),
])
def test_validation_errors(steps, needle):
    errs = validate(parse_plan({"steps": steps}))
    assert any(needle in e for e in errs), errs


def test_extract_json_rejects_garbage():
    with pytest.raises(PlanParseError):
        extract_json("no json here")


# ------------------------------------------------------------------ units


def test_safe_eval_and_numbers():
    assert safe_eval("3 * 12 - 7") == 29
    assert safe_eval("max(2, 5) ^ 2") == 25
    with pytest.raises(ValueError):
        safe_eval("__import__('os').system('echo hi')")
    assert parse_number("$1,234.5 million") == 1234.5
    assert parse_number("none") is None


def test_bounded_input_is_enforced():
    llm = TrackedLLM(MockLLM(lambda p, s: "x"), max_input_tokens=10)
    with pytest.raises(InputTooLongError):
        llm.complete("word " * 100)


# ------------------------------------------------------------------ execution


DOCS = [Document("Night Harbor is a 1998 drama film directed by Lena Park. It won a prize.", "Night Harbor")] + \
       [Document(f"Filler paragraph {i} about canals and weather. " * 8, f"Filler {i}") for i in range(30)] + \
       [Document("Lena Park was born in Port Elm. She studied painting.", "Lena Park")]


def test_two_hop_plan_executes_with_bounded_calls():
    seg, ctx = make_ctx(DOCS, L=200, question="Where was the director of Night Harbor born?")
    plan = parse_plan({"steps": [
        {"id": "s1", "unit": "LOCATE", "input": {"query": "Night Harbor directed", "segments": "ALL"}},
        {"id": "s2", "unit": "READ", "map": "#s1", "input": {"query": "Who directed Night Harbor?"}},
        {"id": "s3", "unit": "FILTER", "input": {"set": "#s2", "condition": "not empty"}},
        {"id": "s4", "unit": "AGGREGATE", "input": {"set": "#s3", "op": "the director's name"}},
        {"id": "s5", "unit": "LOCATE", "input": {"query": "#s4 born", "segments": "ALL"}},
        {"id": "s6", "unit": "READ", "map": "#s5", "input": {"query": "Where was #s4 born?"}},
        {"id": "s7", "unit": "FILTER", "input": {"set": "#s6", "condition": "not empty"}},
        {"id": "s8", "unit": "ANSWER", "input": "#s7"}]})
    assert validate(plan) == []
    res = Executor(max_workers=4).run(plan, ctx)
    assert res.answer == "Port Elm"
    u = ctx.reasoner.tracker.usage
    assert u.max_prompt_tokens <= 200 + 1536
    assert u.calls < seg.n_segments  # far fewer calls than reading everything


def test_compute_compare_and_conditional():
    _, ctx = make_ctx("Revenue was $120 in 2024. Revenue of $100 in 2023.", L=4096)
    plan = parse_plan({"steps": [
        {"id": "s1", "unit": "COMPUTE", "input": {"expr": "120 - 100"}},
        {"id": "s2", "unit": "COMPARE", "input": {"a": "#s1", "b": 0, "rel": ">"}},
        {"id": "s3", "unit": "AGGREGATE", "input": {"set": [3, 9, 4], "op": "max"}},
        {"id": "s4", "unit": "COMPUTE", "input": {"expr": "#s3 * 2"}, "when": "#s2"},
        {"id": "s5", "unit": "COMPUTE", "input": {"expr": "0"}, "unless": "#s2"},
        {"id": "s6", "unit": "ANSWER", "input": "#s4"}]})
    assert validate(plan) == []
    res = Executor().run(plan, ctx)
    assert res.values["s1"] == 20 and res.values["s2"] is True and res.values["s4"] == 18
    assert res.values["s5"] is None  # skipped
    assert res.answer == "18"


def test_map_reduce_decomposer_and_recursion():
    _, ctx = make_ctx(DOCS, L=200, question="Who directed Night Harbor?")
    d = MapReduceDecomposer().decompose("Who directed Night Harbor?", "", 0)
    assert d.errors == [] and validate(d.plan) == []
    res = Executor(max_workers=4).run(d.plan, ctx)
    assert res.answer == "Lena Park"


def test_llm_decomposer_parses_and_replans_feedback():
    plan_json = json.dumps({"steps": [{"id": "s1", "unit": "COMPUTE", "input": {"expr": "2+2"}},
                                      {"id": "s2", "unit": "ANSWER", "input": "#s1"}]})
    seen = []
    dec = LLMDecomposer(MockLLM(lambda p, s: seen.append(p) or plan_json), few_shot=False)
    d = dec.decompose("What is 2+2?", "seg001 [doc 0, pos 1/1] 2+2", 1, feedback="bad plan")
    assert d.errors == [] and len(d.plan) == 2
    assert "A previous plan failed: bad plan" in seen[0]
    assert build_decomposer_input("Q", "idx", 3).endswith("Plan:")
