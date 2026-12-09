# Phase 2 dataset preparation

Run from repository root:

```powershell
python -m outrixlm.dataset --manifest data/examples/sources.json --output data/processed/demo
python -m pytest -q
```

The example is synthetic demonstration data, not a useful training corpus. For real data, place UTF-8 JSONL (one object with a text string per line) or TXT (one document per file) under data/raw. Create a JSON source manifest following examples/sources.json; paths are relative to the manifest. Each source needs unique id, path, license (allowlisted SPDX identifier), origin, attribution and reviewed=true. Review actual rights, privacy, attribution and redistribution conditions before setting reviewed. The allowlist is not legal verification; preserve original license notices separately where required. No automatic downloads are performed.

The pipeline normalizes Unicode and line endings, preserves code indentation, rejects short, malformed, oversized and common sensitive records, deduplicates exact cleaned documents using SQLite, and assigns splits by seeded SHA-256. Default target ratios are 90/5/5, approximate rather than guaranteed; small corpora may have empty splits. Near duplicates and related documents are not grouped. Privacy regexes are incomplete and can reject benign numbers or code; manually review outputs before training. Input records are capped at 2 MB; memory scales with the largest allowed record and source manifest, not corpus size. SQLite and outputs need disk space. Output directories must not exist; use a new name for reruns. Outputs include train.jsonl, validation.jsonl, test.jsonl and manifest.json with counts, source attribution and file hashes. Raw and processed directories are ignored by Git. Never commit private data.
