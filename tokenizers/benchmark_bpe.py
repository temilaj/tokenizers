"""Measure scratch BPE checkpoints against a frozen pilot corpus."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from math import ceil
from pathlib import Path
from statistics import median
from time import perf_counter

from bpe import BPE, BOS_ID, BYTE_OFFSET, EOS_ID


def read_documents(path):
    with path.open(encoding="utf-8") as stream:
        yield from map(json.loads, stream)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def summarize(lengths):
    byte_count = sum(byte_count for byte_count, _ in lengths)
    token_count = sum(token_count for _, token_count in lengths)
    ratios = sorted(tokens / size for size, tokens in lengths)
    return {
        "documents": len(lengths),
        "bytes": byte_count,
        "tokens": token_count,
        "tokens_per_byte": token_count / byte_count,
        "median_document_tokens_per_byte": median(ratios),
        "p95_document_tokens_per_byte": ratios[ceil(0.95 * len(ratios)) - 1],
    }


def evaluate(model, documents):
    lengths = defaultdict(list)
    usage = Counter()
    encode_seconds = 0.0
    for document in documents:
        text = document["text"]
        size = len(text.encode("utf-8"))
        started = perf_counter()
        ids = model.encode(text)
        encode_seconds += perf_counter() - started
        if model.decode(ids) != text or BOS_ID in ids or EOS_ID in ids:
            raise ValueError(f"{document['id']}: exact round-trip or reserved-ID check failed")
        lengths[document["source"]].append((size, len(ids)))
        usage.update(ids)

    overall = summarize([length for group in lengths.values() for length in group])
    learned_counts = [usage[merge.token_id] for merge in model.merges]
    return {
        "overall": overall,
        "by_source": {source: summarize(rows) for source, rows in sorted(lengths.items())},
        "exact_round_trips": overall["documents"],
        "encode_seconds": encode_seconds,
        "encode_bytes_per_second": overall["bytes"] / encode_seconds,
        "learned_token_usage": {
            "used": sum(count > 0 for count in learned_counts),
            "unused": learned_counts.count(0),
            "used_once": learned_counts.count(1),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--merges", nargs="+", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if any(limit < 0 for limit in args.merges) or args.output.exists():
        parser.error("Use nonnegative merge limits and a new output path.")

    train_path = args.pilot / "train.jsonl"
    eval_path = args.pilot / "heldout.jsonl"
    inputs = {path.name: file_hash(path) for path in (train_path, eval_path)}
    documents = list(read_documents(eval_path))
    if not documents or any(not document["text"] for document in documents):
        parser.error("The holdout must contain nonempty documents.")

    runs = []
    for limit in args.merges:
        print(f"Training up to {limit} merges", flush=True)
        started = perf_counter()
        model = BPE.train((row["text"] for row in read_documents(train_path)), limit)
        train_seconds = perf_counter() - started
        result = evaluate(model, documents)
        runs.append({
            "requested_merges": limit,
            "learned_merges": len(model.merges),
            "vocabulary_entries_including_reserved": BYTE_OFFSET + len(model.vocab),
            "train_seconds": train_seconds,
            **result,
        })
        print(
            f"{len(model.merges)} merges in {train_seconds:.2f}s, "
            f"{result['overall']['tokens_per_byte']:.4f} held-out tokens/byte",
            flush=True,
        )

    report = {"input_sha256": inputs, "runs": runs}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
