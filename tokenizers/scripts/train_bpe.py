"""Train, export, and evaluate scratch BPE on the frozen pilot."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from benchmark_bpe import evaluate, file_hash, read_documents
from bpe import BPE, BYTE_OFFSET


BASE_ENTRIES = BYTE_OFFSET + 256


def original_holdout_prefix(pilot, heldout_path, heldout):
    manifest_path = pilot / "manifest.json"
    if not manifest_path.exists():
        return []
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if "base" not in manifest:
        return []
    prefix = manifest["base"]["prefixes"]["heldout"]
    with heldout_path.open("rb") as stream:
        data = stream.read(prefix["file_bytes"])
    if (
        hashlib.sha256(data).hexdigest() != prefix["sha256"]
        or data.count(b"\n") != prefix["documents"]
    ):
        raise ValueError("The original holdout prefix does not match the manifest.")
    return heldout[:prefix["documents"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--vocab-cap", type=int, default=16384)
    parser.add_argument("--min-pair-count", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True, help="New model JSON file.")
    parser.add_argument("--report", type=Path, required=True, help="New evaluation JSON file.")
    args = parser.parse_args()
    if args.vocab_cap < BASE_ENTRIES or args.min_pair_count < 1:
        parser.error(f"Use a vocabulary cap of at least {BASE_ENTRIES} and a positive count floor.")
    if args.output.resolve() == args.report.resolve() or args.output.exists() or args.report.exists():
        parser.error("Use two distinct, new output files.")

    train_path = args.pilot / "train.jsonl"
    heldout_path = args.pilot / "heldout.jsonl"
    inputs = {path.name: file_hash(path) for path in (train_path, heldout_path)}
    heldout = list(read_documents(heldout_path))
    if not heldout or any(not doc["text"] for doc in heldout):
        parser.error("The held-out split must contain nonempty documents.")

    original_holdout = original_holdout_prefix(args.pilot, heldout_path, heldout)

    started = perf_counter()
    model = BPE.train(
        (doc["text"] for doc in read_documents(train_path)),
        args.vocab_cap - BASE_ENTRIES,
        min_pair_count=args.min_pair_count,
    )
    elapsed = perf_counter() - started
    size = BASE_ENTRIES + len(model.merges)
    print(f"Trained {len(model.merges):,} merges in {elapsed:.2f}s", flush=True)

    model.save(args.output)
    restored = BPE.load(args.output)
    if model.merges != restored.merges:
        raise ValueError("Reload changed the merge table.")
    for doc in heldout:
        if model.encode(doc["text"]) != restored.encode(doc["text"]):
            raise ValueError(f"Reload changed token IDs for {doc['id']}.")

    targets = []
    target = 2048
    while target < size:
        targets.append(target)
        target *= 2
    targets.append(size)

    checkpoints = []
    for target in targets:
        candidate = restored if target == size else BPE(restored.merges[:target - BASE_ENTRIES])
        evaluation = evaluate(candidate, heldout)
        checkpoint = {
            "vocabulary_entries_including_reserved": target,
            "learned_merges": len(candidate.merges),
            "last_pair_count": candidate.merges[-1].count if candidate.merges else None,
            **evaluation,
        }
        if original_holdout:
            checkpoint["original_holdout"] = evaluate(candidate, original_holdout)
        checkpoints.append(checkpoint)
        ratio = evaluation["overall"]["tokens_per_byte"]
        print(f"{target:,} entries: {ratio:.4f} held-out tokens/byte", flush=True)

    report = {
        "input_sha256": inputs,
        "model_sha256": file_hash(args.output),
        "vocabulary_cap": args.vocab_cap,
        "min_pair_count": args.min_pair_count,
        "stop_reason": "vocabulary_cap" if size == args.vocab_cap else "no_eligible_pair",
        "train_seconds": elapsed,
        "verified_reload_documents": len(heldout),
        "checkpoints": checkpoints,
    }
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
