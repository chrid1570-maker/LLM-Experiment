"""All prompt templates in one place, so they can be published with the results (design §8)."""

SUMMARY_PROMPT = """Summarise the following text in at most {n} tokens. Mention the main entities, numbers and topics so that a reader can tell whether the text is relevant to a question. Output only the summary.

Text:
{text}"""

# ---------------------------------------------------------------- unit prompts

READ_PROMPT = """You are given one segment of a longer document and a request.
Extract exactly the information the request asks for, using only this segment.
If the segment does not contain it, answer NONE.
Answer in the form "Answer: <value>" with no explanation.

Segment [{seg_id}]:
{segment}

Request: {query}"""

SUMMARISE_PROMPT = """Summarise the following segment, keeping only information relevant to: {focus}
Be concise. If nothing is relevant, answer NONE.

Segment [{seg_id}]:
{segment}

Summary:"""

LOCATE_PROMPT = """Below is an index of segments from a long document. Each line has a segment ID and a short summary.
Select the segments that are likely to contain information needed for the query.
Return the IDs as a comma-separated list (e.g. "seg003, seg017"), or NONE if no segment is relevant.

Query: {query}

Index:
{index}

Relevant IDs:"""

RETRIEVE_PROMPT = """Answer the following factual question from your own knowledge.
Answer in the form "Answer: <value>" with no explanation.

Question: {query}"""

COMPUTE_PROMPT = """Write a single arithmetic expression that computes the requested quantity.
Use only numbers, + - * / ** ( ) and the functions abs, min, max, round. Do not include units or text.
Answer in the form "Expression: <expression>".

Request: {expr}
Known values:
{values}"""

COMPARE_PROMPT = """Decide whether the relation holds. Answer "Answer: true" or "Answer: false".

a = {a}
b = {b}
Relation: a {rel} b"""

FILTER_PROMPT = """Does the item satisfy the condition? Answer "Answer: true" or "Answer: false".

Condition: {condition}
Item: {item}"""

AGGREGATE_PROMPT = """Combine the following items according to the instruction.
Answer in the form "Answer: <value>" with no explanation.

Instruction: {op}
Items:
{items}"""

INFER_PROMPT = """Using only the premises below, draw the single conclusion that answers the question.
Answer in the form "Answer: <conclusion>".

Premises:
{premises}

Question: {question}"""

VERIFY_PROMPT = """Is the claim supported by the evidence? Answer "Answer: true" or "Answer: false".

Claim: {claim}
Evidence:
{evidence}"""

ANSWER_PROMPT = """Answer the question using the intermediate results below. They were produced by earlier reasoning steps over the full input.
{format_hint}

Question: {question}

Intermediate results:
{values}

Give a short final answer in the form "Final answer: <answer>"."""

MC_FORMAT_HINT = "This is a multiple-choice question. Reply with the letter of the correct option only."

# ---------------------------------------------------------------- baselines

DIRECT_PROMPT = """{context}

{question}
{format_hint}
Give your answer in the form "Final answer: <answer>"."""

COT_PROMPT = """{context}

{question}
{format_hint}
Think step by step, then give your answer on the last line in the form "Final answer: <answer>"."""

COA_WORKER_PROMPT = """{chunk}

Here is the summary of the previous source text: {previous}
Question: {question}
You need to read the current source text and the summary of the previous source text (if any) and generate a summary to include them both. Later, this summary will be used for other agents to answer the Query, if any. So please write the summary that can include the evidence for answering the Query:"""

COA_MANAGER_PROMPT = """The following are given passages. However, the source text is too long and has been summarized. You need to answer based on the summary:
{summary}

Question: {question}
{format_hint}
Give your answer in the form "Final answer: <answer>"."""

L2M_DECOMPOSE_PROMPT = """To answer the question below, list the simpler sub-questions that must be answered first, from easiest to hardest, one per line. Do not answer them.

Question: {question}

Sub-questions:"""

SUBQ_ANSWER_PROMPT = """{context}

Previously answered sub-questions:
{history}

Answer this sub-question briefly in the form "Answer: <value>".
Sub-question: {subq}"""

FREEFORM_DECOMPOSE_PROMPT = """You will answer a question about a long input. Below is the question and an index of the input's segments.
Write the sub-questions that must be answered, one per line, in the order they should be answered. Do not answer them.

Question: {question}

Index:
{index}

Sub-questions:"""
