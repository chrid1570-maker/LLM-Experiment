"""Extracting final answers from model output."""

from __future__ import annotations

import re

from .units import parse_tagged


def extract_final(text: str) -> str:
    """Text after the last 'Final answer:' marker, else the last non-empty line."""
    if re.search(r"final answer\s*:", text, re.I):
        return parse_tagged(text, "Final answer").split("\n")[0].strip()
    if re.search(r"answer\s*:", text, re.I):
        return parse_tagged(text, "Answer").split("\n")[0].strip()
    lines = [x.strip() for x in text.strip().split("\n") if x.strip()]
    return lines[-1] if lines else ""


def extract_choice(text: str, n_choices: int = 4) -> str:
    """Return the option letter (A, B, ...) chosen in ``text``, or '' if none."""
    letters = "".join(chr(65 + i) for i in range(n_choices))
    t = extract_final(text) if "\n" in text or ":" in text else text
    m = re.search(rf"\(([{letters}])\)|\b([{letters}])\b", t)
    if m:
        return m.group(1) or m.group(2)
    m = re.search(rf"\b([{letters}])\b", text)
    return m.group(1) if m else ""
