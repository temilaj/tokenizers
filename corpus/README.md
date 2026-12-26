# Pilot corpus sampler

Run against raw local exports with Python 3.11 or newer:

```sh
python3 -B corpus/sample_pilot.py --input-dir path/to/raw-jsonl --output path/to/pilot
```

Use files named `web.jsonl`, `reference.jsonl`, `papers.jsonl`, `qa.jsonl`, `math.jsonl`, and `python.jsonl`. English sources supply `text`. Python supplies `content`, `repo_name`, `path`, and `license`. Alternatively, stream the public sources through `uv run --with datasets python corpus/sample_pilot.py --output path/to/pilot`. The downloader's optional dataset libraries are separate from the tokenizer, which uses only the Python standard library.

The sampler writes `train.jsonl`, `heldout.jsonl`, and `manifest.json`. The default pilot budget is 32 MiB across both splits. It keeps whole documents, assigns Python repositories to one split, checks exact text duplicates across all accepted documents, and reports actual bytes and rejected rows. Review source or split shortfalls before training. The code does not fill them with data from a different source.

The first filter uses source language metadata where available, removes recognizable fenced and HTML code blocks from prose, and limits Python to selected licenses and .py files. This is a preliminary filter. Review samples for language, incidental non-Python code, formatting, licensing provenance, and near-duplicates before treating any output as a frozen pilot.

For an English-filtered public pilot, use `uv run --with datasets --with langdetect==1.0.9 python corpus/sample_pilot.py --english-only --row-limit 12000 --output data/pilot-v2`. The seeded check classifies up to the first 4,000 characters of each candidate prose document. It can miss mixed-language passages and does not classify Python comments.
