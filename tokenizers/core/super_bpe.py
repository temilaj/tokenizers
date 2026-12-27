"""Two-stage SuperBPE training using the scratch BPE merge engine."""

from collections.abc import Callable, Iterable

from bpe import BPE, pre_tokenize


def superword_spans(text: str) -> Iterable[str]:
    """Allow cross-word merges while preserving line, indentation, and number spans."""
    pending = []
    for span in pre_tokenize(text):
        if span.isspace() or span.lstrip(" ").isnumeric():
            if pending:
                yield "".join(pending)
                pending.clear()
            yield span
        else:
            pending.append(span)
    if pending:
        yield "".join(pending)


class SuperBPE(BPE):
    """Learn standard BPE merges, then continue using relaxed span boundaries."""

    artifact_format = "scratch-super-bpe-v1"

    @classmethod
    def train_two_stage(
        cls,
        documents: Callable[[], Iterable[str]],
        merge_limit: int,
        *,
        transition: int,
        min_pair_count: int = 1,
    ) -> "SuperBPE":
        """Fit both stages against fresh passes over the same corpus.

        The transition and limit count learned merges, excluding base IDs.
        """
        if not 0 < transition < merge_limit:
            raise ValueError("transition must be positive and below merge_limit")
        subwords = BPE.train(documents(), transition, min_pair_count=min_pair_count)
        if len(subwords.merges) != transition:
            raise ValueError("subword training stopped before the transition")
        return cls(subwords.merges).extend(documents(), merge_limit, min_pair_count=min_pair_count)

    def extend(
        self, documents: Iterable[str], merge_limit: int, *, min_pair_count: int = 1
    ) -> "SuperBPE":
        """Replay existing ranks on relaxed spans and learn up to a total merge count."""
        additional = merge_limit - len(self.merges)
        if additional < 1:
            raise ValueError("merge_limit must exceed the checkpoint's merge count")
        spans = (
            self._encode_span(span)
            for document in documents
            for span in superword_spans(document)
        )
        return self._train_spans(spans, additional, min_pair_count, self.merges)

    def encode(self, text: str) -> list[int]:
        """Apply learned merge ranks within the relaxed spans used in stage two."""
        return [
            token_id
            for span in superword_spans(text)
            for token_id in self._encode_span(span)
        ]
