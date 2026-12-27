"""Two-stage SuperBPE training using the scratch BPE merge engine."""

from collections.abc import Callable, Iterable

from unicodedata import category

from bpe import BPE
from pretokenizers import pre_tokenize_with_policy


def superword_spans(text: str, boundary_policy: str = "baseline") -> Iterable[str]:
    """Allow cross-word merges while protecting whitespace, numbers, and attached names."""
    pending = []
    for span in pre_tokenize_with_policy(text, boundary_policy):
        bare = span.lstrip(" ")
        # An attached attribute or identifier suffix stays reusable after a receiver.
        attached_name = (boundary_policy != "baseline" and len(bare) > 1
                         and bare[0] in "._" and category(bare[1])[0] in ("L", "M"))
        if span.isspace() or bare.isnumeric() or attached_name:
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
    policy_artifact_format = "scratch-super-bpe-policy-v1"

    @classmethod
    def train_two_stage(
        cls,
        documents: Callable[[], Iterable[str]],
        merge_limit: int,
        *,
        transition: int,
        min_pair_count: int = 1,
        boundary_policy: str = "baseline",
        on_merge: Callable[[int], None] | None = None,
    ) -> "SuperBPE":
        """Fit both stages against fresh passes over the same corpus.

        The transition and limit count learned merges, excluding base IDs.
        """
        if not 0 < transition < merge_limit:
            raise ValueError("transition must be positive and below merge_limit")
        subwords = BPE.train(documents(), transition, min_pair_count=min_pair_count,
                             boundary_policy=boundary_policy)
        if len(subwords.merges) != transition:
            raise ValueError("subword training stopped before the transition")
        model = cls(subwords.merges, boundary_policy=boundary_policy)
        return model.extend(documents(), merge_limit, min_pair_count=min_pair_count,
                            on_merge=on_merge)

    def extend(
        self, documents: Iterable[str], merge_limit: int, *, min_pair_count: int = 1,
        on_merge: Callable[[int], None] | None = None,
    ) -> "SuperBPE":
        """Replay existing ranks on relaxed spans and learn up to a total merge count."""
        additional = merge_limit - len(self.merges)
        if additional < 1:
            raise ValueError("merge_limit must exceed the checkpoint's merge count")
        spans = (
            self._encode_span(span)
            for document in documents
            for span in superword_spans(document, self.boundary_policy)
        )
        return self._train_spans(spans, additional, min_pair_count, self.merges,
                                 boundary_policy=self.boundary_policy, on_merge=on_merge)

    def encode(self, text: str) -> list[int]:
        """Apply learned merge ranks within the relaxed spans used in stage two."""
        return [
            token_id
            for span in superword_spans(text, self.boundary_policy)
            for token_id in self._encode_span(span)
        ]
