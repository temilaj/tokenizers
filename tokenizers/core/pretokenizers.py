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


_POLICY_FEATURES = {
    "baseline": (),
    "single-digits": ("digits",),
    "right-triplets": ("triplets",),
    "code-prefix": ("prefix",),
    "case-boundaries": ("case",),
    "prefix-digits": ("prefix", "digits"),
    "prefix-case": ("prefix", "case"),
    "case-digits": ("case", "digits"),
    "hybrid": ("prefix", "case", "digits"),
    "code-prefix-after-close": ("prefix", "after-close"),
    "code-prefix-after-close-triplets": ("prefix", "after-close", "triplets"),
    "code-prefix-contraction-suffix": ("prefix", "after-close", "contraction-suffix"),
    "code-prefix-contraction-whole": ("prefix", "after-close", "contraction-whole"),
    "code-prefix-contraction-whole-newlines": (
        "prefix", "after-close", "contraction-whole", "newline-runs",
    ),
}
BOUNDARY_POLICIES = tuple(_POLICY_FEATURES)
ASCII_DIGITS = re.compile(r"[0-9]+")
APOSTROPHES = ("'", "’")
CONTRACTION_ENDINGS = ("s", "t", "re", "ve", "m", "ll", "d")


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
    features = _POLICY_FEATURES[policy]
    digit_width = 3 if "triplets" in features else 1 if "digits" in features else 0
    spans = pre_tokenize(text)
    index = 0
    while index < len(spans):
        span = spans[index]
        index += 1
        if ("prefix" in features and span in (".", "_", " .", " _")
                and index < len(spans) and _character_kind(spans[index][0]) == "word"):
            span += spans[index]
            index += 1
        elif ("after-close" in features and span.endswith((").", "].", "}."))
                and index < len(spans) and _character_kind(spans[index][0]) == "word"):
            # Keep the closing punctuation while letting the dot prefix the attribute.
            yield span[:-1]
            span = "." + spans[index]
            index += 1
        if "contraction-suffix" in features or "contraction-whole" in features:
            # Require a preceding word and an entire suffix span to avoid matching 're in 'really.
            while (index + 1 < len(spans) and _character_kind(span[-1]) == "word"
                   and spans[index] in APOSTROPHES
                   and spans[index + 1].lower() in CONTRACTION_ENDINGS):
                suffix = spans[index] + spans[index + 1]
                if "contraction-suffix" in features:
                    yield span
                    span = suffix
                else:
                    span += suffix
                index += 2
        if "newline-runs" in features and span in ("\r", "\n", "\r\n"):
            end = index
            while end < len(spans) and spans[end] in ("\r", "\n", "\r\n"):
                end += 1
            span += "".join(spans[index:end])
            index = end
        if digit_width and ASCII_DIGITS.search(span):
            yield from _digit_spans(span, digit_width)
        elif "case" in features:
            yield from _case_spans(span)
        else:
            yield span
