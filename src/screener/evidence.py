"""Shared evidence checks used by every agent that quotes a source.

The rule everywhere: a fact taken from a study only counts if its quote can be
found in that study's title or abstract, and a number only counts if it appears
in its own quote.
"""
from __future__ import annotations

import re

from screener.models import Record

_NUMBER_WORDS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
    "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17,
    "eighteen": 18, "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}


def normalise(text: str) -> str:
    """Lower-case, unify dashes/quotes and collapse spaces, so tiny formatting
    differences do not make a real quote look invented."""
    text = text.lower().replace("–", "-").replace("—", "-")
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    return " ".join(text.split()).strip(" .,;:")


def quote_is_in_source(quote: str, record: Record) -> bool:
    q = normalise(quote)
    return bool(q) and q in normalise(f"{record.title} {record.abstract}")


def number_in_quote(value: int, quote: str) -> bool:
    """True if `value` appears in `quote` as digits ("80", "1,234") or a word ("Six")."""
    text = re.sub(r"(?<=\d),(?=\d{3})", "", quote).lower()
    if re.search(rf"(?<![\d.]){value}(?![\d.])", text):
        return True
    return any(n == value and re.search(rf"\b{w}\b", text) for w, n in _NUMBER_WORDS.items())
