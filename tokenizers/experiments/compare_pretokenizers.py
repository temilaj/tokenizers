"""Compare lossless BPE pre-tokenization policies at the same vocabulary size."""

import argparse
import ast
import json
import re
from collections import Counter
from itertools import accumulate
from pathlib import Path
from random import Random
from time import perf_counter

from compare_tokenizers import inspect_structure, measure_context, python_repos
from benchmark_bpe import evaluate, file_hash, read_documents
from bpe import BPE, BYTE_OFFSET
from pretokenizers import BOUNDARY_POLICIES


def digit_probes(model):
    """Score exact right-triplet and single-digit segmentations by number length."""
    rng = Random(42)
    results = {}
    for length in range(1, 13):
        scores = Counter()
        for _ in range(64):
            first = str(rng.randrange(1, 10))
            value = first + "".join(str(rng.randrange(10)) for _ in range(length - 1))
            pieces = [model.vocab[token_id] for token_id in model.encode(value)]
            split_points = list(accumulate(map(len, pieces)))[:-1]
            scores["examples"] += 1
            scores["tokens"] += len(pieces)
            scores["exact_right_triplets"] += split_points == list(range(length % 3 or 3, length, 3))
            scores["all_single_digit"] += split_points == list(range(1, length))
        results[length] = scores
    return results


def operator_probes(model):
    """Check whether a compound operator has exactly its own token."""
    snippets = [
        ("x != y", "!="), ("x ** y", "**"), ("x <<= y", "<<="),
        ("x //= y", "//="), ("x := y", ":="), ("x <= y", "<="),
        ("x += y", "+="), ("x == y", "=="), ("x -> y", "->"),
    ]
    return {
        operator: operator.encode("ascii") in [model.vocab[i] for i in model.encode(text)]
        for text, operator in snippets
    }


def receiver_attributes(rows):
    """Collect same-line attribute expressions after closing delimiters."""
    for row in rows:
        text = row["text"]
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute) or node.lineno != node.end_lineno:
                continue
            expression = ast.get_source_segment(text, node)
            if expression is None:
                continue
            receiver, _, name = expression.rpartition(".")
            if receiver.endswith((")", "]", "}")) and name.isidentifier():
                yield expression, len(receiver.encode("utf-8")), name


def attribute_suffix(model, expression, receiver_bytes):
    """Return the attribute pieces when no token crosses the receiver boundary."""
    pieces = [model.vocab[token_id] for token_id in model.encode(expression)]
    for index, offset in enumerate(accumulate(map(len, pieces), initial=0)):
        if offset == receiver_bytes:
            return pieces[index:]
        if offset > receiver_bytes:
            break
    return None


def attribute_probes(model, cases):
    """Measure whether attribute spelling reuses the pieces of a simple receiver."""
    counts = Counter(examples=len(cases), boundary=0, matches_simple_receiver=0,
                     whole_attribute=0, tokens=0)
    for expression, receiver_bytes, name in cases:
        counts["tokens"] += len(model.encode(expression))
        suffix = attribute_suffix(model, expression, receiver_bytes)
        if suffix is not None:
            counts["boundary"] += 1
            counts["matches_simple_receiver"] += suffix == attribute_suffix(model, f"obj.{name}", 3)
            counts["whole_attribute"] += len(suffix) == 1
    return counts


CONTRACTIONS = re.compile(
    r"(?<!\w)[^\W\d_]+(?P<suffix>['’](?:re|ve|ll|s|t|m|d))(?!\w)", re.IGNORECASE
)


def contraction_probes(model, rows):
    """Measure exact suffix and whole-word token coverage on held-out English text."""
    totals = {}
    for row in rows:
        if row["source"] == "python":
            continue
        for match in CONTRACTIONS.finditer(row["text"]):
            word = match.group()
            suffix = match["suffix"]
            kind = "straight" if suffix.startswith("'") else "curly"
            if suffix[1:].lower() in ("s", "d"):
                kind += "_s_or_d"
            counts = totals.setdefault(kind, Counter(examples=0, suffix_token=0, whole_word=0, tokens=0))
            # Exercise the optional leading space used by the word scanner.
            if match.start() and row["text"][match.start() - 1] == " ":
                word = " " + word
            pieces = [model.vocab[token_id] for token_id in model.encode(word)]
            counts["examples"] += 1
            counts["suffix_token"] += pieces[-1] == suffix.encode("utf-8")
            counts["whole_word"] += len(pieces) == 1
            counts["tokens"] += len(pieces)
    snippets = (
        "don't", "can't", "won't", "I'd've", "WE'RE", "don’t",
        "Alice's", "dogs' toys", "'really'", "rock'n'roll",
        "s = 'hello'", "s = 't'", "s = \"don't\"", r"s = 'don\'t'",
        "obj().get_name",
    )
    return {"heldout": totals, "examples": {
        text: [model.vocab[token_id].decode("utf-8", errors="backslashreplace")
               for token_id in model.encode(text)] for text in snippets
    }}


def newline_probes(model):
    """Test compression and prompt stability around consecutive line endings."""
    runs = ("\n", "\n\n", "\n\n\n", "\r\n", "\r\n\r\n")
    cuts = {
        "after_header": ("def f():", "\n    pass"),
        "before_indentation": ("def f():\n", "    pass"),
        "before_second_lf": ("paragraph\n", "\nnext"),
        "before_second_crlf": ("paragraph\r\n", "\r\nnext"),
    }
    stability = {}
    boundary_stability = {}
    for name, (prefix, suffix) in cuts.items():
        prefix_ids = model.encode(prefix)
        stability[name] = model.encode(prefix + suffix)[:len(prefix_ids)] == prefix_ids
        protected = model.encode_with_boundary(prefix, suffix)
        if model.decode(protected) != prefix + suffix:
            raise ValueError(f"Explicit boundary changed the text for {name}.")
        boundary_stability[name] = protected[:len(prefix_ids)] == prefix_ids
    return {"run_tokens": {repr(run): len(model.encode(run)) for run in runs},
            "prompt_prefix_stable": stability,
            "explicit_boundary_prefix_stable": boundary_stability}


def score_model(model, rows, python, attributes):
    """Apply the same intrinsic measurements at every vocabulary size."""
    return {
        "actual_vocab": len(model.vocab) + BYTE_OFFSET,
        "compression": evaluate(model, rows),
        "attribute_probes": attribute_probes(model, attributes),
        "python_context": measure_context(model, python),
        "structure": inspect_structure(model, rows),
        "digit_probes": digit_probes(model),
        "operator_probes": operator_probes(model),
        "newline_probes": newline_probes(model),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--baseline-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--reuse-report", type=Path, help="Verified results from a previous sweep.")
    parser.add_argument("--contraction-control", choices=BOUNDARY_POLICIES,
                        help="Compare contraction probes for this control and the selected policies.")

    parser.add_argument("--policies", nargs="+", choices=BOUNDARY_POLICIES[1:],
                        default=BOUNDARY_POLICIES[1:])
    parser.add_argument("--checkpoints", nargs="+", type=int, default=(),
                        help="Exact vocabulary sizes to score from the trained merge table.")
    parser.add_argument("--reference-fresh-holdout", action="store_true",
                        help="Reuse held-out document IDs recorded in the baseline report.")
    args = parser.parse_args()

    train_path, heldout_path = (args.pilot / f"{split}.jsonl" for split in ("train", "heldout"))
    hashes = {path.name: file_hash(path) for path in (train_path, heldout_path)}
    baseline_report = json.loads(args.baseline_report.read_text(encoding="utf-8"))
    baseline_hash = file_hash(args.baseline)
    if "model_sha256" in baseline_report:
        reference_hash = baseline_report["model_sha256"]
        if baseline_report["min_pair_count"] != 2:
            raise ValueError("Expected a baseline trained with a minimum pair count of two.")
    else:
        reference_hash = baseline_report["runs"]["bpe"]["artifact_sha256"]
    reference_hashes = baseline_report["input_sha256"]
    if "train" in reference_hashes and "holdout" in reference_hashes:
        reference_hashes = {"train.jsonl": reference_hashes["train"],
                            "heldout.jsonl": reference_hashes["holdout"]}
    if hashes != reference_hashes or baseline_hash != reference_hash:
        raise ValueError("Baseline and corpus do not match the reference comparison.")

    baseline = BPE.load(args.baseline)
    if baseline.boundary_policy != "baseline":
        raise ValueError("Expected a BPE artifact using the baseline policy.")
    vocabulary = len(baseline.vocab) + BYTE_OFFSET
    base_entries = vocabulary - len(baseline.merges)
    checkpoints = sorted(set(args.checkpoints))
    if any(target < base_entries or target > vocabulary for target in checkpoints):
        parser.error(f"Checkpoints must be between {base_entries} and {vocabulary}.")
    size = f"{vocabulary // 1024}k" if vocabulary % 1024 == 0 else str(vocabulary)
    artifact_prefix = f"bpe-{size}-pretok-"
    paths = {name: args.report.parent / f"{artifact_prefix}{name}.json" for name in args.policies}
    if args.report.exists() or any(path.exists() for path in paths.values()):
        parser.error("Choose new report and model paths.")
    sample_ids = None
    if args.reference_fresh_holdout:
        sample_ids = set(baseline_report.get("fresh_sample_ids", ()))
        if not sample_ids:
            parser.error("The baseline report does not contain fresh holdout IDs.")
    rows = [row for row in read_documents(heldout_path)
            if sample_ids is None or row["id"] in sample_ids]
    if sample_ids is not None and (len(rows) != len(sample_ids)
                                   or {row["id"] for row in rows} != sample_ids):
        raise ValueError("The held-out sample differs from the baseline reference.")
    sample_manifest = sorted(sample_ids) if sample_ids is not None else None
    python = [row for row in rows if row["source"] == "python"]
    repositories = python_repos(python)
    if not repositories or repositories & python_repos(read_documents(train_path)):
        raise ValueError("The Python holdout must be repository-disjoint.")

    attributes = list(receiver_attributes(python))
    runs = {}
    if args.reuse_report:
        previous = json.loads(args.reuse_report.read_text(encoding="utf-8"))
        if (previous["input_sha256"] != hashes or previous["vocab"] != vocabulary
                or previous["min_pair_count"] != 2
                or previous.get("holdout_sample_ids") != sample_manifest
                or previous.get("requested_checkpoints", []) != checkpoints):
            raise ValueError("Reused results must have the same corpus, holdout, checkpoints, and pair floor.")
        runs = previous["runs"]
        for policy, run in runs.items():
            prior_artifact = (args.baseline if policy == "baseline"
                              else args.reuse_report.parent / f"{artifact_prefix}{policy}.json")
            if file_hash(prior_artifact) != run["artifact_sha256"]:
                raise ValueError(f"Saved artifact does not match reused metrics for {policy}.")
    for policy in ("baseline", *paths):
        if policy in runs:
            continue
        elapsed = None
        if policy == "baseline":
            model = baseline
            artifact_hash = baseline_hash
        else:
            print(f"Training {policy} to {vocabulary} entries", flush=True)
            start = perf_counter()
            model = BPE.train((row["text"] for row in read_documents(train_path)),
                              len(baseline.merges), min_pair_count=2, boundary_policy=policy)
            elapsed = perf_counter() - start
            model.save(paths[policy])
            restored = BPE.load(paths[policy])
            if restored.boundary_policy != model.boundary_policy or restored.merges != model.merges:
                raise ValueError("Reload changed the rules or merge table.")
            model = restored
            artifact_hash = file_hash(paths[policy])
        scores = score_model(model, rows, python, attributes)
        actual = scores["actual_vocab"]
        runs[policy] = {"artifact_sha256": artifact_hash, "train_seconds": elapsed, **scores}
        print(policy, f"{actual} entries",
              f"{scores['compression']['overall']['tokens_per_byte']:.6f} tokens/byte overall", flush=True)
        if checkpoints:
            runs[policy]["checkpoints"] = {}
            for target in checkpoints:
                if target > actual:
                    continue
                checkpoint_scores = scores
                if target < actual:
                    checkpoint = BPE(model.merges[:target - base_entries], boundary_policy=policy)
                    checkpoint_scores = score_model(checkpoint, rows, python, attributes)
                runs[policy]["checkpoints"][str(target)] = checkpoint_scores
                print(f"Scored {policy} at {target} entries", flush=True)

    report = {"input_sha256": hashes, "vocab": vocabulary, "min_pair_count": 2,
              "python_repositories": len(repositories), "runs": runs}
    if sample_manifest is not None:
        report["holdout_sample_ids"] = sample_manifest
    if checkpoints:
        report["requested_checkpoints"] = checkpoints
    if args.contraction_control:
        report["contraction_probes"] = {}
        for policy in dict.fromkeys((args.contraction_control, *paths)):
            if policy not in runs:
                raise ValueError(f"No run available for contraction probe policy {policy!r}.")
            if policy == "baseline":
                path = args.baseline
            elif policy in paths:
                path = paths[policy]
            else:
                path = args.reuse_report.parent / f"{artifact_prefix}{policy}.json"
            report["contraction_probes"][policy] = contraction_probes(BPE.load(path), rows)
    with args.report.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
