"""Byte encoding and pre-tokenization for the from-scratch BPE baseline."""

import json
from collections import Counter, defaultdict
from collections.abc import Iterable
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


class BPE:
    """A deterministic BPE model trained on pre-tokenized byte spans."""

    artifact_format = "scratch-byte-bpe-v1"
    policy_artifact_format = "scratch-byte-bpe-policy-v1"

    def __init__(self, merges: Iterable[Merge] = (), *, boundary_policy: str = "baseline"):
        if boundary_policy not in BOUNDARY_POLICIES:
            raise ValueError(f"Unknown BPE boundary policy: {boundary_policy}")
        if boundary_policy != "baseline" and self.artifact_format != BPE.artifact_format:
            raise ValueError("Custom boundary policies are supported only for ordinary BPE.")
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
    ) -> "BPE":
        """Extend an ordered merge table from spans encoded with its existing rules."""
        if merge_limit < 0:
            raise ValueError("merge_limit must be nonnegative")
        if min_pair_count < 1:
            raise ValueError("min_pair_count must be positive")

        span_counts = Counter(spans)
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
        merges = list(initial_merges)
        for _ in range(merge_limit):
            while queue:
                neg_count, pair = heappop(queue)
                if pair_counts[pair] == -neg_count:
                    break
            else:
                break

            if -neg_count < min_pair_count:
                break

            merge = Merge(pair, BYTE_OFFSET + 256 + len(merges), -neg_count)
            merges.append(merge)
            deltas = Counter()
            # Snapshot the affected spans because updating the index mutates this set.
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
        expected_format = cls.artifact_format
        if policy != "baseline" and cls.artifact_format == BPE.artifact_format:
            expected_format = cls.policy_artifact_format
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

    def decode(self, ids: Iterable[int]) -> str:
        """Decode text token IDs as UTF-8. Document markers are excluded."""
        return b"".join(self.vocab[token_id] for token_id in ids).decode("utf-8")
