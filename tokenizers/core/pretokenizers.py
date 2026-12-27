"""Lossless span boundaries for BPE tokenizer experiments."""

import re
from collections.abc import Iterable, Iterator
from unicodedata import category


def _character_kind(char: str) -> str:
    if char in "\r\n":
        return "newline"
    if char.isspace():
        return "space"
    letter_class = category(char)[0]
    if letter_class in {"L", "M"}:
        return "word"
    if letter_class == "N":
        return "number"
    return "symbol"


def pre_tokenize(text: str) -> list[str]:
    """Split into spans within which baseline BPE may learn merges."""
    spans = []
    start = 0
    while start < len(text):
        kind = _character_kind(text[start])
        end = start + 1
        if kind == "newline":
            if text[start:end + 1] == "\r\n":
                end += 1
        else:
            if text[start] == " " and end < len(text):
                following = _character_kind(text[end])
                # A single existing space can prefix a word, number, or symbol.
                if following not in {"space", "newline"}:
                    kind = following
                    end += 1
            while end < len(text) and _character_kind(text[end]) == kind:
                end += 1
        spans.append(text[start:end])
        start = end
    return spans


BOUNDARY_POLICIES = ("baseline", "single-digits", "right-triplets", "code-prefix", "hybrid")
ASCII_DIGITS = re.compile(r"[0-9]+")


def _digit_spans(span: str, width: int) -> Iterator[str]:
    """Split decimal runs at place-value boundaries while preserving other bytes."""
    start = 0
    for run in ASCII_DIGITS.finditer(span):
        if start < run.start():
            yield span[start:run.start()]
        first = len(run.group()) % width or width
        end = run.start() + first
        yield span[run.start():end]
        for offset in range(end, run.end(), width):
            yield span[offset:offset + width]
        start = run.end()
    if start < len(span):
        yield span[start:]


def _case_spans(span: str) -> Iterator[str]:
    """Recognize lower-to-upper and acronym-to-word transitions."""
    start = 0
    for pos in range(1, len(span)):
        previous, current = span[pos - 1:pos + 1]
        if current.isupper() and (
            previous.islower()
            or (previous.isupper() and pos + 1 < len(span) and span[pos + 1].islower())
        ):
            yield span[start:pos]
            start = pos
    if start < len(span):
        yield span[start:]


def pre_tokenize_with_policy(text: str, policy: str) -> Iterable[str]:
    """Apply a named set of lossless boundaries on top of the original scanner."""
    if policy not in BOUNDARY_POLICIES:
        raise ValueError(f"Unknown BPE boundary policy: {policy}")
    spans = pre_tokenize(text)
    index = 0
    while index < len(spans):
        span = spans[index]
        index += 1
        if (policy in ("code-prefix", "hybrid") and span in (".", "_", " .", " _")
                and index < len(spans) and _character_kind(spans[index][0]) == "word"):
            span += spans[index]
            index += 1
        if policy in ("single-digits", "right-triplets", "hybrid") and ASCII_DIGITS.search(span):
            yield from _digit_spans(span, 3 if policy == "right-triplets" else 1)
        elif policy == "hybrid":
            yield from _case_spans(span)
        else:
            yield span
