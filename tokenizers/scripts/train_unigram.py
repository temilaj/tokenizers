"""Fit and score Unigram at the vocabulary sizes in the checkpoint graph."""

import argparse
import json
import sys
from pathlib import Path
from math import ceil
from time import perf_counter

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "core"))
sys.path.insert(0, str(root / "experiments"))
from benchmark_bpe import evaluate, file_hash, read_documents, reference_holdout
from bpe import BPE, BYTE_OFFSET
from pretokenizers import BOUNDARY_POLICIES, pre_tokenize_with_policy
from unigram_training import train_mingram, train_unigram_checkpoints


BASE = BYTE_OFFSET + 256
CHECKPOINTS = (266, 322, 514, 1282, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)


def seed_candidates(path, target, *, boundary_policy="baseline"):
    def documents():
        return (row["text"] for row in read_documents(path))

    seed = BPE.train(documents(), target - BASE, boundary_policy=boundary_policy)
    pieces = {piece for piece in seed.vocab.values() if len(piece) > 1}
    # A small corpus can exhaust BPE merges before providing enough distinct seeds.
    # Top up with substrings of its own pre-tokenized spans.
    if len(pieces) < target - BASE:
        needed = target - BASE
        for text in documents():
            for span in pre_tokenize_with_policy(text, boundary_policy):
                data = span.encode("utf-8")
                for width in range(2, min(16, len(data)) + 1):
                    for start in range(len(data) - width + 1):
                        pieces.add(data[start:start + width])
                        if len(pieces) == needed:
                            return pieces, "bpe_and_span_substrings"
        raise ValueError("Too few unique candidate pieces in the training corpus.")
    return pieces, "bpe"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--method", choices=("unigram", "mingram"), default="unigram")
    parser.add_argument("--seed-bpe", type=Path, help="Use a verified BPE prefix for MinGram.")
    parser.add_argument("--boundary-policy", choices=BOUNDARY_POLICIES, default="baseline")
    parser.add_argument("--reference-report", type=Path, help="Reuse the report's held-out sample.")
    parser.add_argument("--checkpoints", nargs="+", type=int, default=CHECKPOINTS)

    args = parser.parse_args()
    if args.report.exists():
        parser.error("Choose a new report file.")

    train_path = args.pilot / "train.jsonl"
    heldout_path = args.pilot / "heldout.jsonl"
    hashes = {path.name: file_hash(path) for path in (train_path, heldout_path)}
    if any(size < BASE or size > 327680 for size in args.checkpoints):
        parser.error(f"Checkpoint sizes must be between {BASE} and 327680.")
    sample_ids = None
    if args.reference_report:
        reference = json.loads(args.reference_report.read_text(encoding="utf-8"))
        rows, sample_ids = reference_holdout(heldout_path, hashes, reference)
    else:
        baseline = json.loads((args.pilot / "bpe-64k-evaluation.json").read_text())
        if hashes != baseline["input_sha256"]:
            raise ValueError("Corpus files differ from the existing BPE comparison.")
        rows = list(read_documents(heldout_path))

    started = perf_counter()
    if args.method == "mingram":
        if not args.seed_bpe or not args.reference_report or len(args.checkpoints) != 1:
            parser.error("MinGram requires --seed-bpe, --reference-report, and one checkpoint.")
        target = args.checkpoints[0]
        source = reference.get("runs", {}).get(args.boundary_policy)
        if source is None:
            raise ValueError("The reference must contain a BPE run for the selected policy.")
        seed_hash = file_hash(args.seed_bpe)
        if seed_hash != source["artifact_sha256"]:
            raise ValueError("The BPE seed artifact does not match its reference hash.")
        ordinary = BPE.load(args.seed_bpe)
        seed_size = ceil(1.15 * target)
        if ordinary.boundary_policy != args.boundary_policy or len(ordinary.merges) < seed_size - BASE:
            raise ValueError("The saved BPE seed does not cover the requested policy and size.")
        seed = BPE(ordinary.merges[:seed_size - BASE], boundary_policy=args.boundary_policy)
        print(f"Training MinGram from {seed_size:,} verified BPE seed entries.", flush=True)
        model = train_mingram((row["text"] for row in read_documents(train_path)), seed, target)
        from compare_pretokenizers import receiver_attributes, score_model
        python_rows = [row for row in rows if row["source"] == "python"]
        metrics = score_model(model, rows, python_rows, list(receiver_attributes(python_rows)))
        report = {
            "method": "mingram",
            "boundary_policy": args.boundary_policy,
            "input_sha256": hashes,
            "holdout_sample_ids": sample_ids,
            "seed_artifact_sha256": seed_hash,
            "candidate_entries_including_reserved": seed_size,
            "em_steps": 2,
            "elapsed_seconds_including_evaluation": perf_counter() - started,
            "checkpoints": [{"vocabulary_entries_including_reserved": target, **metrics}],
        }
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        print(f"{target:,} entries: {metrics['compression']['overall']['tokens_per_byte']:.6f} tokens/byte",
              flush=True)
        return

    if args.seed_bpe:
        parser.error("--seed-bpe is available with --method mingram.")
    pieces, seed_method = seed_candidates(train_path, 327680, boundary_policy=args.boundary_policy)
    print(f"Seeded {len(pieces):,} multi-byte candidates in {perf_counter()-started:.1f}s.", flush=True)
    documents = (row["text"] for row in read_documents(train_path))
    results = []
    models = train_unigram_checkpoints(documents, pieces, args.checkpoints, em_steps=1,
                                       boundary_policy=args.boundary_policy)
    for size, model in models:
        metrics = evaluate(model, rows)
        results.append({"vocabulary_entries_including_reserved": size, **metrics})
        print(f"{size:>7,} entries: {metrics['overall']['tokens_per_byte']:.6f} tokens/byte",
              flush=True)

    report = {
        "input_sha256": hashes,
        "candidate_method": seed_method,
        "boundary_policy": args.boundary_policy,
        "candidate_entries_including_reserved": len(pieces) + BASE,
        "em_steps_per_prune_round": 1,
        "em_steps_at_reported_checkpoints": 2,
        "elapsed_seconds_including_evaluation": perf_counter() - started,
        "checkpoints": sorted(results, key=lambda row: row["vocabulary_entries_including_reserved"]),
    }
    if sample_ids is not None:
        report["holdout_sample_ids"] = sample_ids
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
