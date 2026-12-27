"""Verify byte coverage and inspect BPE pre-token boundaries before training."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))

from bpe import BPE, BOS_ID, BYTE_OFFSET, EOS_ID, decode, decode_bytes, encode, encode_bytes, pre_tokenize


FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "bpe_contract.json"


def inspect_merges(fixture, merge_limit):
    documents = [example["text"] for example in fixture["training_documents"]]
    model = BPE.train(documents, merge_limit)
    for index, merge in enumerate(model.merges, start=1):
        left, right = (model.vocab[token_id] for token_id in merge.pair)
        print(f"{index:2}: {left!r} + {right!r} -> {model.vocab[merge.token_id]!r}"
              f"  (count {merge.count}, ID {merge.token_id})")

    examples = fixture["training_documents"] + fixture["round_trip_cases"]
    for example in examples:
        source = example["text"]
        ids = model.encode(source)
        assert model.decode(ids) == source, f'{example["id"]}: trained model round trip failed'
        assert not {BOS_ID, EOS_ID}.intersection(ids), f'{example["id"]}: emitted a marker ID'
    print(f"Verified {len(examples)} exact round trips after {len(model.merges)} merges.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--show-spans", action="store_true", help="Print fixture pre-token boundaries."
    )
    parser.add_argument("--merges", type=int, help="Train this many merges on the fixture.")
    args = parser.parse_args()
    if args.merges is not None and args.merges < 0:
        parser.error("--merges must be nonnegative")

    all_bytes = bytes(range(256))
    byte_ids = encode_bytes(all_bytes)
    assert byte_ids == list(range(BYTE_OFFSET, BYTE_OFFSET + 256))
    assert decode_bytes(byte_ids) == all_bytes
    assert (BOS_ID, EOS_ID) == (0, 1)

    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    examples = fixture["training_documents"] + fixture["round_trip_cases"]
    for example in examples:
        name, source = example["id"], example["text"]
        ids = encode(source)
        assert len(ids) == len(source.encode("utf-8")), f"{name}: expected one ID per byte"
        assert not {BOS_ID, EOS_ID}.intersection(ids), f"{name}: emitted a marker ID"
        assert decode(ids) == source, f"{name}: round trip changed the input"

        spans = pre_tokenize(source)
        assert "".join(spans) == source, f"{name}: spans did not cover the input"
        span_ids = [token_id for span in spans for token_id in encode(span)]
        assert span_ids == ids, f"{name}: splitting changed the byte IDs"
        if args.show_spans:
            print(f"{name}: {spans!r}")

    print(f"Verified all 256 bytes, 2 reserved IDs, and {len(examples)} exact round trips.")
    if args.merges is not None:
        inspect_merges(fixture, args.merges)


if __name__ == "__main__":
    main()
