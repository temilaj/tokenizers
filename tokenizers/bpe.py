"""Byte encoding and pre-tokenization for the from-scratch BPE baseline."""

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from unicodedata import category


BOS_ID = 0
EOS_ID = 1
BYTE_OFFSET = 2


def encode_bytes(data: bytes) -> list[int]:
    return [byte + BYTE_OFFSET for byte in data]


def decode_bytes(ids: list[int]) -> bytes:
    """Decode raw byte IDs. Reserved IDs and learned merge IDs are out of range."""
    return bytes(token_id - BYTE_OFFSET for token_id in ids)


def encode(text: str) -> list[int]:
    return encode_bytes(text.encode("utf-8"))


def decode(ids: list[int]) -> str:
    return decode_bytes(ids).decode("utf-8")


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


@dataclass(frozen=True)
class Merge:
    pair: tuple[int, int]
    token_id: int
    count: int


def _merge_pair(ids: tuple[int, ...], merge: Merge) -> tuple[int, ...]:
    result = []
    index = 0
    while index < len(ids):
        if ids[index:index + 2] == merge.pair:
            result.append(merge.token_id)
            index += 2
        else:
            result.append(ids[index])
            index += 1
    return tuple(result)


class BPE:
    """A deterministic BPE model trained on pre-tokenized byte spans."""

    def __init__(self, merges: Iterable[Merge] = ()):
        self.merges = tuple(merges)
        self.vocab = {byte + BYTE_OFFSET: bytes([byte]) for byte in range(256)}
        self._merges_by_pair = {}
        for merge in self.merges:
            left, right = merge.pair
            self.vocab[merge.token_id] = self.vocab[left] + self.vocab[right]
            self._merges_by_pair[merge.pair] = merge

    @classmethod
    def train(cls, documents: Iterable[str], merge_limit: int) -> "BPE":
        if merge_limit < 0:
            raise ValueError("merge_limit must be nonnegative")

        spans = Counter(
            tuple(encode(span))
            for document in documents
            for span in pre_tokenize(document)
        )
        merges = []
        for index in range(merge_limit):
            pair_counts = Counter()
            for span, frequency in spans.items():
                for pair in zip(span, span[1:]):
                    pair_counts[pair] += frequency
            if not pair_counts:
                break

            # Resolve frequency ties by the lexicographic order of the ID pair.
            pair, count = min(pair_counts.items(), key=lambda item: (-item[1], item[0]))
            merge = Merge(pair, BYTE_OFFSET + 256 + index, count)
            merges.append(merge)

            updated_spans = Counter()
            for span, frequency in spans.items():
                updated_spans[_merge_pair(span, merge)] += frequency
            spans = updated_spans
        return cls(merges)

    def _encode_span(self, span: str) -> tuple[int, ...]:
        ids = tuple(encode(span))
        while len(ids) > 1:
            candidates = (
                self._merges_by_pair[pair]
                for pair in zip(ids, ids[1:])
                if pair in self._merges_by_pair
            )
            merge = min(candidates, key=lambda rule: rule.token_id, default=None)
            if merge is None:
                break
            ids = _merge_pair(ids, merge)
        return ids

    def encode(self, text: str) -> list[int]:
        return [
            token_id
            for span in pre_tokenize(text)
            for token_id in self._encode_span(span)
        ]

    def decode(self, ids: Iterable[int]) -> str:
        return b"".join(self.vocab[token_id] for token_id in ids).decode("utf-8")
