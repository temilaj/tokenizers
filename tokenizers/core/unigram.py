"""Byte-level Unigram segmentation for a fixed scored vocabulary."""

from collections.abc import Iterable, Sequence
from math import isfinite

from bpe import BYTE_OFFSET
from pretokenizers import BOUNDARY_POLICIES, pre_tokenize_with_policy


class Unigram:
    """Choose a maximum-score segmentation inside each pre-tokenized span."""

    def __init__(
        self, byte_scores: Sequence[float], pieces: Iterable[tuple[bytes, float]] = (),
        *, boundary_policy: str = "baseline", minimum_tokens: bool = False,
    ):
        if len(byte_scores) != 256:
            raise ValueError("Unigram requires scores for all 256 bytes.")

        if boundary_policy not in BOUNDARY_POLICIES:
            raise ValueError(f"Unknown Unigram boundary policy: {boundary_policy}")
        self.boundary_policy = boundary_policy
        self.minimum_tokens = minimum_tokens
        self.vocab: dict[int, bytes] = {}
        self._lookup: dict[bytes, tuple[int, float]] = {}
        base = ((bytes([byte]), score) for byte, score in enumerate(byte_scores))
        for entries in (base, pieces):
            for piece, score in entries:
                if not piece or piece in self._lookup:
                    raise ValueError("Each vocabulary piece must be nonempty and unique.")
                if not isfinite(score) or score > 0:
                    raise ValueError("Piece log scores must be finite and nonpositive.")
                token_id = BYTE_OFFSET + len(self.vocab)
                self.vocab[token_id] = piece
                self._lookup[piece] = (token_id, -score)
        self._lengths = sorted({len(piece) for piece in self._lookup})

    def _segment(self, data: bytes) -> list[int]:
        """Find the best suffix path under the selected segmentation objective."""
        size = len(data)
        costs = [0.0] * (size + 1)
        counts = [0] * (size + 1)
        first_ids = [0] * size
        next_positions = [0] * size

        minimum_tokens = self.minimum_tokens
        # Every path advances by at least a byte, so suffix optima are already known.
        for start in range(size - 1, -1, -1):
            best = (float("inf"), size + 1, 0)
            for length in self._lengths:
                end = start + length
                if end > size:
                    break
                match = self._lookup.get(data[start:end])
                if match is None:
                    continue
                token_id, cost = match
                score_cost, count = cost + costs[end], 1 + counts[end]
                candidate = ((count, score_cost, -length) if minimum_tokens
                             else (score_cost, count, token_id))
                if candidate < best:
                    best = candidate
                    costs[start], counts[start] = score_cost, count
                    first_ids[start], next_positions[start] = token_id, end

        ids = []
        position = 0
        while position < size:
            ids.append(first_ids[position])
            position = next_positions[position]
        return ids

    def encode(self, text: str) -> list[int]:
        """Segment UTF-8 text without inserting document markers."""
        return [
            token_id
            for span in pre_tokenize_with_policy(text, self.boundary_policy)
            for token_id in self._segment(span.encode("utf-8"))
        ]

    def encode_with_boundary(self, prefix: str, suffix: str) -> list[int]:
        """Encode each side of an explicit prompt cut independently."""
        return self.encode(prefix) + self.encode(suffix)

    def decode(self, ids: Iterable[int]) -> str:
        """Reconstruct text before decoding UTF-8, since pieces may split a character."""
        return b"".join(self.vocab[token_id] for token_id in ids).decode("utf-8")
