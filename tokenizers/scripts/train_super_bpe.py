"""Fit, extend, and evaluate a scratch SuperBPE tokenizer."""

import argparse
import json
import sys
from pathlib import Path
from time import perf_counter

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "core"))
sys.path.insert(0, str(root / "experiments"))

from benchmark_bpe import evaluate, file_hash, read_documents, reference_holdout
from bpe import BPE, BYTE_OFFSET
from compare_tokenizers import measure_context
from super_bpe import SuperBPE
from pretokenizers import BOUNDARY_POLICIES


BASE_ENTRIES = BYTE_OFFSET + 256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--vocab-cap", type=int, required=True)
    parser.add_argument("--min-pair-count", type=int, default=2)
    start = parser.add_mutually_exclusive_group(required=True)
    start.add_argument("--switch-after", type=int, help="Number of ordinary BPE merges before stage two.")
    start.add_argument("--resume", type=Path, help="Existing SuperBPE artifact to extend.")
    parser.add_argument("--boundary-policy", choices=BOUNDARY_POLICIES,
                        help="Use this pre-tokenizer in both stages; defaults to baseline.")
    parser.add_argument("--reference-report", type=Path, help="Reuse the report's held-out sample.")
    parser.add_argument("--stage-one-bpe", type=Path,
                        help="Reuse a hash-verified ordinary BPE prefix at --switch-after.")
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.vocab_cap <= BASE_ENTRIES or args.min_pair_count < 1:
        parser.error("Use a cap above the base vocabulary and a positive pair-count floor.")
    if args.output.exists() or args.report.exists() or args.output.resolve() == args.report.resolve():
        parser.error("Use distinct, new output and report files.")
    limit = args.vocab_cap - BASE_ENTRIES
    if args.switch_after is not None and not 0 < args.switch_after < limit:
        parser.error("--switch-after must be positive and below the learned merge budget.")

    checkpoint = SuperBPE.load(args.resume) if args.resume else None
    if checkpoint and args.boundary_policy and args.boundary_policy != checkpoint.boundary_policy:
        parser.error("A resumed artifact must keep its boundary policy.")
    policy = checkpoint.boundary_policy if checkpoint else args.boundary_policy or "baseline"
    prefix_size = BASE_ENTRIES + len(checkpoint.merges) if checkpoint else None
    if prefix_size is not None and prefix_size >= args.vocab_cap:
        parser.error("The cap must exceed the resumed vocabulary size.")
    lower = prefix_size if prefix_size is not None else BASE_ENTRIES
    if any(not lower <= size <= args.vocab_cap for size in args.checkpoints):
        parser.error("Checkpoints must fall within the vocabulary sizes covered by this run.")

    train = args.pilot / "train.jsonl"
    heldout = args.pilot / "heldout.jsonl"
    hashes = {path.name: file_hash(path) for path in (train, heldout)}
    sample_ids = None
    reference = None
    if args.reference_report:
        reference = json.loads(args.reference_report.read_text(encoding="utf-8"))
        rows, sample_ids = reference_holdout(heldout, hashes, reference)
    else:
        rows = list(read_documents(heldout))
    stage_one = None
    if args.stage_one_bpe:
        if args.switch_after is None or reference is None:
            parser.error("--stage-one-bpe requires --switch-after and --reference-report.")
        stage_one_hash = file_hash(args.stage_one_bpe)
        expected_hash = reference.get("model_sha256")
        if "runs" in reference:
            expected_hash = reference["runs"].get(policy, {}).get("artifact_sha256")
        if (stage_one_hash != expected_hash
                or args.min_pair_count != reference.get("min_pair_count")):
            raise ValueError("Stage-one BPE artifact or pair floor differs from the reference.")
        ordinary = BPE.load(args.stage_one_bpe)
        if ordinary.boundary_policy != policy or len(ordinary.merges) < args.switch_after:
            raise ValueError("Stage-one BPE must provide the requested policy and merge prefix.")
        stage_one = SuperBPE(ordinary.merges[:args.switch_after], boundary_policy=policy)
    if not rows or any(not row["text"] for row in rows):
        parser.error("The holdout must contain nonempty documents.")
    python_rows = [row for row in rows if row["source"] == "python"]

    def documents():
        return (row["text"] for row in read_documents(train))

    milestones = set(args.checkpoints) | {args.vocab_cap}

    def report_milestone(learned_merges):
        size = BASE_ENTRIES + learned_merges
        if size in milestones:
            print(f"Training reached {size:,} entries; evaluation follows the fit.", flush=True)

    started = perf_counter()
    if stage_one is not None:
        print(f"Continuing from {args.switch_after:,} verified stage-one merges", flush=True)
        model = stage_one.extend(documents(), limit, min_pair_count=args.min_pair_count,
                                 on_merge=report_milestone)
    elif checkpoint is None:
        model = SuperBPE.train_two_stage(documents, limit, transition=args.switch_after,
                                        min_pair_count=args.min_pair_count, boundary_policy=policy,
                                        on_merge=report_milestone)
    else:
        model = checkpoint.extend(documents(), limit, min_pair_count=args.min_pair_count,
                                  on_merge=report_milestone)
    seconds = perf_counter() - started
    size = BASE_ENTRIES + len(model.merges)
    print(f"Reached {size:,} vocabulary entries in {seconds:.2f}s", flush=True)

    model.save(args.output)
    restored = SuperBPE.load(args.output)
    if model.merges != restored.merges or model.boundary_policy != restored.boundary_policy:
        raise ValueError("The merge table changed on reload.")

    results = []
    for target in sorted({size, *(n for n in args.checkpoints if n <= size)}):
        merges = restored.merges[:target - BASE_ENTRIES]
        # Prefixes before the initial switch still use ordinary BPE boundaries.
        token_type = BPE if args.switch_after is not None and len(merges) <= args.switch_after else SuperBPE
        candidate = restored if target == size else token_type(merges, boundary_policy=policy)
        metrics = evaluate(candidate, rows)
        results.append({"vocabulary_entries_including_reserved": target, **metrics,
                        "python_context": measure_context(candidate, python_rows)})
        print(f"{target:,} entries: {metrics['overall']['tokens_per_byte']:.6f} tokens/byte", flush=True)

    report = {
        "input_sha256": hashes,
        "artifact_sha256": file_hash(args.output),
        "resumed_artifact_sha256": file_hash(args.resume) if args.resume else None,
        "continued_from_entries": prefix_size,
        "switch_after": args.switch_after,
        "boundary_policy": policy,
        "min_pair_count": args.min_pair_count,
        "vocabulary_cap": args.vocab_cap,
        "stop_reason": "vocabulary_cap" if size == args.vocab_cap else "no_eligible_pair",
        "train_seconds": seconds,
        "unreached_checkpoints": sorted({n for n in args.checkpoints if n > size}),
        "checkpoints": results,
    }
    if sample_ids is not None:
        report["holdout_sample_ids"] = sample_ids
    if stage_one is not None:
        report["stage_one_artifact_sha256"] = stage_one_hash
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
