"""Train, export, and evaluate scratch BPE on the frozen pilot."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))

from benchmark_bpe import evaluate, file_hash, read_documents, reference_holdout
from bpe import BPE, BYTE_OFFSET, Merge
from picky_bpe import PickyBPE
from pretokenizers import BOUNDARY_POLICIES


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
    parser.add_argument("--boundary-policy", choices=BOUNDARY_POLICIES, default="baseline")
    parser.add_argument("--reference-report", type=Path, help="Reuse a verified held-out sample.")
    parser.add_argument("--picky-threshold", type=float, help="Train PickyBPE with this IoS threshold.")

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
    sample_ids = None
    if args.reference_report:
        reference = json.loads(args.reference_report.read_text(encoding="utf-8"))
        heldout, sample_ids = reference_holdout(heldout_path, inputs, reference)
    else:
        heldout = list(read_documents(heldout_path))
    if not heldout or any(not doc["text"] for doc in heldout):
        parser.error("The held-out split must contain nonempty documents.")

    original_holdout = ([] if sample_ids is not None
                        else original_holdout_prefix(args.pilot, heldout_path, heldout))

    if args.picky_threshold is not None and not 0 < args.picky_threshold <= 1:
        parser.error("--picky-threshold must be greater than zero and at most one.")
    trainer = BPE if args.picky_threshold is None else PickyBPE
    options = {"min_pair_count": args.min_pair_count, "boundary_policy": args.boundary_policy}
    if trainer is PickyBPE:
        options["threshold"] = args.picky_threshold
    print(f"Training {trainer.__name__} to {args.vocab_cap:,} vocabulary entries.", flush=True)
    started = perf_counter()
    model = trainer.train(
        (doc["text"] for doc in read_documents(train_path)),
        args.vocab_cap - BASE_ENTRIES,
        **options,
    )
    elapsed = perf_counter() - started
    size = BYTE_OFFSET + len(model.vocab)
    print(f"Reached {size:,} live entries in {elapsed:.2f}s", flush=True)

    model.save(args.output)
    restored = trainer.load(args.output)
    if restored.boundary_policy != model.boundary_policy or restored.vocab != model.vocab:
        raise ValueError("Reload changed the policy or live vocabulary.")
    if trainer is BPE and restored.merges != model.merges:
        raise ValueError("Reload changed the merge table.")
    if trainer is PickyBPE and restored.events != model.events:
        raise ValueError("Reload changed the event order.")
    for doc in heldout:
        if model.encode(doc["text"]) != restored.encode(doc["text"]):
            raise ValueError(f"Reload changed token IDs for {doc['id']}.")

    if trainer is PickyBPE:
        from compare_pretokenizers import receiver_attributes, score_model
        python = [row for row in heldout if row["source"] == "python"]
        metrics = score_model(restored, heldout, python, list(receiver_attributes(python)))
        merges = sum(isinstance(event, Merge) for event in restored.events)
        report = {
            "method": "picky-bpe",
            "input_sha256": inputs,
            "holdout_sample_ids": sample_ids,
            "model_sha256": file_hash(args.output),
            "vocabulary_cap": args.vocab_cap,
            "boundary_policy": restored.boundary_policy,
            "min_pair_count": args.min_pair_count,
            "ios_threshold": args.picky_threshold,
            "merge_events": merges,
            "removal_events": len(restored.events) - merges,
            "stop_reason": "vocabulary_cap" if size == args.vocab_cap else "no_eligible_pair",
            "train_seconds": elapsed,
            "checkpoints": [{"vocabulary_entries_including_reserved": size, **metrics}],
        }
        with args.report.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
        print(f"{size:,} entries: {metrics['compression']['overall']['tokens_per_byte']:.6f} tokens/byte",
              flush=True)
        return

    targets = []
    target = 2048
    while target < size:
        targets.append(target)
        target *= 2
    targets.append(size)

    checkpoints = []
    for target in targets:
        candidate = restored if target == size else BPE(
            restored.merges[:target - BASE_ENTRIES], boundary_policy=args.boundary_policy
        )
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
        "boundary_policy": args.boundary_policy,
        "checkpoints": checkpoints,
    }
    if sample_ids is not None:
        report["holdout_sample_ids"] = sample_ids
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
