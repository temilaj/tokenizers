"""Byte encoding and pre-tokenization for the from-scratch BPE baseline."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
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

        span_counts = Counter(
            tuple(encode(span))
            for document in documents
            for span in pre_tokenize(document)
        )
        # Stable span IDs let the index point only to spans containing a pair.
        spans = list(span_counts)
        frequencies = list(span_counts.values())
        pair_counts = Counter()
        pair_to_spans = defaultdict(set)
        for span_id, (span, frequency) in enumerate(span_counts.items()):
            for pair, count in Counter(zip(span, span[1:])).items():
                pair_counts[pair] += count * frequency
                pair_to_spans[pair].add(span_id)
        del span_counts

        # Heap entries use the same frequency and pair-ID tie break as the
        # reference trainer. Entries for earlier counts are discarded on pop.
        queue = [(-count, pair) for pair, count in pair_counts.items()]
        heapify(queue)
        merges = []
        for index in range(merge_limit):
            while queue:
                neg_count, pair = heappop(queue)
                if pair_counts[pair] == -neg_count:
                    break
            else:
                break

            merge = Merge(pair, BYTE_OFFSET + 256 + index, -neg_count)
            merges.append(merge)
            deltas = Counter()
            for span_id in tuple(pair_to_spans[pair]):
                before = spans[span_id]
                after = _merge_pair(before, merge)
                spans[span_id] = after
                old_pairs = Counter(zip(before, before[1:]))
                new_pairs = Counter(zip(after, after[1:]))

                for old in old_pairs.keys() - new_pairs.keys():
                    pair_to_spans[old].remove(span_id)
                for new in new_pairs.keys() - old_pairs.keys():
                    pair_to_spans[new].add(span_id)
                for old, count in old_pairs.items():
                    deltas[old] -= count * frequencies[span_id]
                for new, count in new_pairs.items():
                    deltas[new] += count * frequencies[span_id]

            for changed, delta in deltas.items():
                if delta == 0:
                    continue
                count = pair_counts[changed] + delta
                if count:
                    pair_counts[changed] = count
                    heappush(queue, (-count, changed))
                else:
                    del pair_counts[changed]
                    del pair_to_spans[changed]

            # Bound the number of stale heap entries on long training runs.
            if len(queue) > 2 * len(pair_counts) + 1024:
                queue = [(-count, pair) for pair, count in pair_counts.items()]
                heapify(queue)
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
