"""Build a bounded English/Python corpus for tokenizer experiments."""

import argparse
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from random import Random
from urllib.request import urlopen


# name: (byte weight, Hub dataset, config)
SOURCES = {
    "web": (35, "HuggingFaceFW/fineweb-edu", "sample-10BT"),
    "reference": (15, "allenai/dolmino-mix-1124", "wiki"),
    "papers": (10, "allenai/dolmino-mix-1124", "pes2o"),
    "qa": (10, "allenai/dolmino-mix-1124", "stackexchange"),
    "math": (10, "open-web-math/open-web-math", "default"),
    "python": (20, "codeparrot/codeparrot-clean-train", "default"),
}
CODE_BLOCKS = re.compile(r"(?ms)^[ \t]*(?:\x60{3,}|~{3,}).*?^[ \t]*(?:\x60{3,}|~{3,})[ \t]*$|(?i:<pre\b[^>]*>.*?</pre\s*>)")
PYTHON_LICENSES = {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "isc", "unlicense"}


def validate_row(source, row):
    text = row.get("content" if source == "python" else "text")
    if not isinstance(text, str) or not text.strip():
        return None, "empty_or_missing_text"
    if source == "python":
        path, repo, license_name = (row.get(key) for key in ("path", "repo_name", "license"))
        if not isinstance(repo, str) or not repo.strip():
            return None, "missing_repository"
        if not isinstance(path, str) or not path.endswith(".py"):
            return None, "not_python_file"
        if license_name not in PYTHON_LICENSES:
            return None, "license_outside_pilot_allowlist"
        return text, None

    if row.get("language") not in (None, "", "en", "eng", "English"):
        return None, "non_english_metadata"
    text = CODE_BLOCKS.sub("\n", text)
    if not text.strip():
        return None, "empty_after_filtering"
    return text, None


def local_rows(path):
    with path.open(encoding="utf-8") as stream:
        for index, line in enumerate(stream, start=1):
            if line.strip():
                try:
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        raise ValueError("expected a JSON object")
                except ValueError as error:
                    raise ValueError(f"{path}:{index}: {error}") from error
                yield index, row


def public_python_rows(dataset, revision, filenames):
    for filename in filenames:
        url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{filename}"
        with urlopen(url, timeout=60) as response, gzip.GzipFile(fileobj=response) as stream:
            for line_number, line in enumerate(stream, start=1):
                if line.strip():
                    yield f"{filename}:{line_number}", json.loads(line)


def sources_for_run(input_dir, seed):
    if input_dir is not None:
        paths = {name: input_dir / f"{name}.jsonl" for name in SOURCES}
        for name, path in paths.items():
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            yield name, {"path": str(path), "sha256": digest}, local_rows(path)
        return

    try:
        from datasets import load_dataset
        from huggingface_hub import HfApi
    except ImportError as error:
        raise SystemExit(
            "Public streaming needs uv run --with datasets. "
            "For local JSONL use --input-dir; it needs only the standard library."
        ) from error

    api = HfApi()
    revisions = {}
    for name, (_, dataset, config) in SOURCES.items():
        if dataset not in revisions:
            revisions[dataset] = api.dataset_info(dataset).sha
        revision = revisions[dataset]
        origin = {"dataset": dataset, "config": config, "revision": revision}
        if name == "python":
            filenames = sorted(
                path for path in api.list_repo_files(dataset, repo_type="dataset", revision=revision)
                if path.endswith(".json.gz")
            )
            if not filenames:
                raise ValueError(f"No compressed JSONL shards found for {dataset}@{revision}")
            Random(seed).shuffle(filenames)
            yield name, origin, public_python_rows(dataset, revision, filenames)
        else:
            stream = load_dataset(dataset, config, split="train", revision=revision, streaming=True)
            stream = stream.shuffle(seed=seed, buffer_size=128)
            yield name, origin, enumerate(stream)


def choose_split(source, row, digest, seed):
    group = row["repo_name"].strip().casefold() if source == "python" else digest
    key = f"{seed}:{source}:{group}".encode()
    bucket = int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % 100
    return "heldout" if bucket < 10 else "train"


def collect(source, rows, byte_target, seed, row_limit, seen, english_check=None):
    heldout_target = byte_target // 10
    targets = {"train": byte_target - heldout_target, "heldout": heldout_target}
    selected = {"train": [], "heldout": []}
    totals = Counter()
    skipped = Counter()
    scanned = 0
    for row_index, row in rows:
        scanned += 1
        text, reason = validate_row(source, row)
        if reason is not None:
            skipped[reason] += 1
        else:
            encoded = text.encode("utf-8")
            digest = hashlib.sha256(encoded).hexdigest()
            split = choose_split(source, row, digest, seed)
            if digest in seen:
                skipped["exact_duplicate"] += 1
            elif totals[split] + len(encoded) > targets[split]:
                skipped[f"{split}_quota_or_document_too_large"] += 1
            elif source != "python" and english_check is not None and not english_check(text):
                skipped["language_check_not_english"] += 1
            else:
                seen.add(digest)
                totals[split] += len(encoded)
                selected[split].append({
                    "id": f"{source}:{row_index}",
                    "source": source,
                    "sha256": digest,
                    "text": text,
                    "metadata": {key: row[key] for key in (
                        "id", "url", "repo_name", "path", "license", "language",
                    ) if isinstance(row.get(key), str)},
                })
        if scanned >= row_limit or all(totals[s] == targets[s] for s in targets):
            break
    return selected, {
        "rows_scanned": scanned,
        "skipped": dict(skipped),
        "splits": {
            split: {
                "target_bytes": targets[split],
                "actual_bytes": totals[split],
                "documents": len(selected[split]),
            } for split in targets
        },
    }


def load_english_check(seed):
    try:
        from langdetect import DetectorFactory, LangDetectException, detect
    except ImportError as error:
        raise SystemExit("--english-only needs langdetect==1.0.9") from error

    DetectorFactory.seed = seed

    def is_english(text):
        try:
            return detect(text[:4000]) == "en"
        except LangDetectException:
            return False

    return is_english


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, help="Read one raw <source>.jsonl per source.")
    parser.add_argument("--output", type=Path, required=True, help="New output directory.")
    parser.add_argument("--bytes", type=int, default=32 * 1024 * 1024, help="Total byte budget.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--row-limit", type=int, default=5000, help="Maximum inspected rows per source.")
    parser.add_argument("--english-only", action="store_true", help="Check the language of prose documents.")
    args = parser.parse_args()
    if args.bytes < 100 or args.row_limit < 1:
        parser.error("--bytes must be at least 100 and --row-limit must be positive")
    if args.output.exists():
        parser.error("--output must be a new directory")

    english_check = load_english_check(args.seed) if args.english_only else None
    manifest = {"version": 1, "language_check": "langdetect==1.0.9" if english_check else None, "seed": args.seed, "target_bytes": args.bytes,
                "row_limit": args.row_limit, "sources": {}}
    selected = {"train": [], "heldout": []}
    seen = set()
    for name, origin, rows in sources_for_run(args.input_dir, args.seed):
        weight = SOURCES[name][0]
        docs, report = collect(name, rows, args.bytes * weight // 100, args.seed, args.row_limit, seen, english_check)
        manifest["sources"][name] = {"origin": origin, "weight_percent": weight, **report}
        for split in selected:
            selected[split].extend(docs[split])
        print(f"{name}: {len(docs['train'])} train, {len(docs['heldout'])} held-out documents", flush=True)

    args.output.mkdir(parents=True)
    for split, documents in selected.items():
        with (args.output / f"{split}.jsonl").open("x", encoding="utf-8") as stream:
            for document in documents:
                stream.write(json.dumps(document, ensure_ascii=False) + "\n")
    manifest["actual_bytes"] = {
        split: sum(len(document["text"].encode()) for document in documents)
        for split, documents in selected.items()
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
