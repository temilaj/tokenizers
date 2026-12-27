"""Byte encoding and pre-tokenization for the from-scratch BPE baseline."""

import json
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from pathlib import Path
from pretokenizers import BOUNDARY_POLICIES, pre_tokenize, pre_tokenize_with_policy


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


@dataclass(frozen=True)
class Merge:
    pair: tuple[int, int]
    token_id: int
    count: int


def _merge_pair(ids: tuple[int, ...], merge: Merge) -> tuple[int, ...]:
    # Apply matches left to right without overlap. In aaa, aa counts twice
    # during training but can be replaced only once.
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


class _PairIndex:
    """Maintain a weighted pair heap and the spans affected by token changes."""

    def __init__(self, spans):
        span_counts = Counter(spans)
        self.spans = list(span_counts)
        self.frequencies = list(span_counts.values())
        self.counts = Counter()
        self.pair_to_spans = defaultdict(set)
        for span_id, (span, frequency) in enumerate(span_counts.items()):
            for pair, count in Counter(zip(span, span[1:])).items():
                self.counts[pair] += count * frequency
                self.pair_to_spans[pair].add(span_id)
        self.queue = [(-count, pair) for pair, count in self.counts.items()]
        heapify(self.queue)

    def best(self, min_pair_count):
        while self.queue:
            negative, pair = heappop(self.queue)
            if self.counts[pair] == -negative:
                if -negative >= min_pair_count:
                    return pair, -negative
                return None
        return None

    def replace(self, span_ids, transform, *, on_replace=None):
        deltas = Counter()
        # Replacing a span can mutate the index being traversed.
        for span_id in tuple(span_ids):
            before = self.spans[span_id]
            after = transform(before)
            self.spans[span_id] = after
            frequency = self.frequencies[span_id]
            old_pairs = Counter(zip(before, before[1:]))
            new_pairs = Counter(zip(after, after[1:]))
            for old in old_pairs.keys() - new_pairs.keys():
                self.pair_to_spans[old].remove(span_id)
            for new in new_pairs.keys() - old_pairs.keys():
                self.pair_to_spans[new].add(span_id)
            for old, count in old_pairs.items():
                deltas[old] -= count * frequency
            for new, count in new_pairs.items():
                deltas[new] += count * frequency
            if on_replace is not None:
                on_replace(span_id, before, after, frequency)
        for changed, delta in deltas.items():
            if not delta:
                continue
            count = self.counts[changed] + delta
            if count:
                self.counts[changed] = count
                heappush(self.queue, (-count, changed))
            else:
                del self.counts[changed]
                del self.pair_to_spans[changed]
        if len(self.queue) > 2 * len(self.counts) + 1024:
            self.queue = [(-count, pair) for pair, count in self.counts.items()]
            heapify(self.queue)


class BPE:
    """A deterministic BPE model trained on pre-tokenized byte spans."""

    artifact_format = "scratch-byte-bpe-v1"
    policy_artifact_format = "scratch-byte-bpe-policy-v1"

    def __init__(self, merges: Iterable[Merge] = (), *, boundary_policy: str = "baseline"):
        if boundary_policy not in BOUNDARY_POLICIES:
            raise ValueError(f"Unknown BPE boundary policy: {boundary_policy}")
        self.boundary_policy = boundary_policy
        self.merges = tuple(merges)
        self.vocab = {byte + BYTE_OFFSET: bytes([byte]) for byte in range(256)}
        self._merges_by_pair = {}
        for merge in self.merges:
            left, right = merge.pair
            self.vocab[merge.token_id] = self.vocab[left] + self.vocab[right]
            self._merges_by_pair[merge.pair] = merge

    @classmethod
    def train(
        cls, documents: Iterable[str], merge_limit: int, *, min_pair_count: int = 1,
        boundary_policy: str = "baseline",
    ) -> "BPE":
        """Learn up to merge_limit rules within the selected pre-tokenization spans.

        Stop when no adjacent pair meets min_pair_count.
        """
        if boundary_policy not in BOUNDARY_POLICIES:
            raise ValueError(f"Unknown BPE boundary policy: {boundary_policy}")
        spans = (tuple(encode(span)) for doc in documents
                 for span in pre_tokenize_with_policy(doc, boundary_policy))
        return cls._train_spans(spans, merge_limit, min_pair_count, boundary_policy=boundary_policy)

    @classmethod
    def _train_spans(
        cls,
        spans: Iterable[tuple[int, ...]],
        merge_limit: int,
        min_pair_count: int,
        initial_merges: Iterable[Merge] = (),
        *, boundary_policy: str = "baseline",
        on_merge: Callable[[int], None] | None = None,
    ) -> "BPE":
        """Extend an ordered merge table from spans encoded with its existing rules."""
        if merge_limit < 0:
            raise ValueError("merge_limit must be nonnegative")
        if min_pair_count < 1:
            raise ValueError("min_pair_count must be positive")

        index = _PairIndex(spans)
        merges = list(initial_merges)
        for _ in range(merge_limit):
            best = index.best(min_pair_count)
            if best is None:
                break
            pair, count = best
            merge = Merge(pair, BYTE_OFFSET + 256 + len(merges), count)
            merges.append(merge)
            index.replace(index.pair_to_spans[pair], lambda span: _merge_pair(span, merge))
            if on_merge is not None:
                on_merge(len(merges))
        return cls(merges, boundary_policy=boundary_policy)


    def save(self, path: Path) -> None:
        """Write a new artifact that preserves merge order and token IDs."""
        artifact = {
            "format": self.artifact_format,
            "reserved_ids": {"bos": BOS_ID, "eos": EOS_ID},
            "byte_offset": BYTE_OFFSET,
            # Row order determines the learned token IDs when loading.
            "merges": [[*rule.pair, rule.count] for rule in self.merges],
        }
        if self.boundary_policy != "baseline":
            artifact["format"] = self.policy_artifact_format
            artifact["boundary_policy"] = self.boundary_policy
        with path.open("x", encoding="utf-8") as stream:
            json.dump(artifact, stream, separators=(",", ":"))
            stream.write("\n")

    @classmethod
    def load(cls, path: Path) -> "BPE":
        """Load an artifact and validate its ID layout and ordered merge table."""
        artifact = json.loads(path.read_text(encoding="utf-8"))
        policy = artifact.get("boundary_policy", "baseline")
        expected_format = cls.artifact_format if policy == "baseline" else cls.policy_artifact_format
        if (
            artifact["format"] != expected_format
            or artifact["reserved_ids"] != {"bos": BOS_ID, "eos": EOS_ID}
            or artifact["byte_offset"] != BYTE_OFFSET
        ):
            raise ValueError("Unsupported BPE artifact configuration.")

        merges = []
        seen_pairs = set()
        for index, (left, right, count) in enumerate(artifact["merges"]):
            token_id = BYTE_OFFSET + 256 + index
            if (
                any(type(value) is not int for value in (left, right, count))
                or not BYTE_OFFSET <= left < token_id
                or not BYTE_OFFSET <= right < token_id
                or count < 1
                or (left, right) in seen_pairs
            ):
                raise ValueError(f"Invalid BPE merge at index {index}.")
            pair = (left, right)
            seen_pairs.add(pair)
            merges.append(Merge(pair, token_id, count))
        return cls(merges, boundary_policy=policy)

    def _encode_span(self, span: str) -> tuple[int, ...]:
        """Replay the learned merge ranks within one pre-tokenized span."""
        ids = tuple(encode(span))
        if len(ids) >= 32:
            return self._encode_long_span(ids)
        while len(ids) > 1:
            candidates = (
                self._merges_by_pair[pair]
                for pair in zip(ids, ids[1:])
                if pair in self._merges_by_pair
            )
            # Learned IDs increase with merge rank, so the earliest rule wins.
            merge = min(candidates, key=lambda rule: rule.token_id, default=None)
            if merge is None:
                break
            ids = _merge_pair(ids, merge)
        return ids


    def _encode_long_span(self, ids: tuple[int, ...]) -> tuple[int, ...]:
        """Replay merge ranks by updating only the neighbors of each replacement."""
        tokens = list(ids)
        length = len(tokens)
        previous = list(range(-1, length - 1))
        following = list(range(1, length + 1))
        queue = []

        def push(left: int) -> None:
            right = following[left]
            if right < length:
                merge = self._merges_by_pair.get((tokens[left], tokens[right]))
                if merge is not None:
                    heappush(queue, (merge.token_id, left, right, tokens[left], tokens[right]))

        for left in range(length - 1):
            push(left)
        while queue:
            rank, left, right, old_left, old_right = heappop(queue)
            if following[left] != right or tokens[left] != old_left or tokens[right] != old_right:
                continue
            tokens[left] = rank
            neighbor = following[right]
            following[left] = neighbor
            following[right] = length
            if neighbor < length:
                previous[neighbor] = left
            if previous[left] >= 0:
                push(previous[left])
            push(left)

        output = []
        index = 0
        while index < length:
            output.append(tokens[index])
            index = following[index]
        return tuple(output)

    def encode(self, text: str) -> list[int]:
        """Encode text without inserting document markers."""
        return [
            token_id
            for span in pre_tokenize_with_policy(text, self.boundary_policy)
            for token_id in self._encode_span(span)
        ]

    def encode_with_boundary(self, prefix: str, suffix: str) -> list[int]:
        """Encode both sides of an explicit cut, preserving the prefix token IDs.

        Use the regular encoding rules inside each side. Callers with cached
        prefix IDs can append encode(suffix) directly.
        """
        ids = self.encode(prefix)
        ids.extend(self.encode(suffix))
        return ids

    def decode(self, ids: Iterable[int]) -> str:
        """Decode text token IDs as UTF-8. Document markers are excluded."""
        return b"".join(self.vocab[token_id] for token_id in ids).decode("utf-8")
