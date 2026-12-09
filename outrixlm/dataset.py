"""Streaming, local-only dataset preparation."""
import argparse
import hashlib
import json
import re
import sqlite3
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

LICENSES = {"CC0-1.0", "CC-BY-4.0", "MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "0BSD", "Unlicense"}
MAX_BYTES = 2_000_000
PRIVACY = [
    re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
    re.compile(r"(?<!\w)(?:\+?\d[\d ().-]{8,}\d)(?!\w)"),
    re.compile(r"(?i)\b(?:api[_ -]?key|password|secret|access[_ -]?token)\s*[:=]\s*['\"]?[^\s'\"]{4,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    re.compile(r"\b(?:sk-[A-Za-z0-9_-]{12,}|gh[pousr]_[A-Za-z0-9]{20,}|AKIA[A-Z0-9]{16})\b"),
]

def clean(text):
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = "".join(c for c in text if c in "\n\t" or unicodedata.category(c) != "Cc")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip("\n ")

def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def split_for(key, seed="outrix-v1"):
    bucket = int(digest(seed + ":" + key)[:16], 16) / 2**64
    return "train" if bucket < .90 else "validation" if bucket < .95 else "test"

def records(path):
    if path.suffix.lower() == ".txt":
        with path.open("rb") as stream:
            raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            yield None, "oversized"
        else:
            try:
                yield {"text": raw.decode("utf-8")}, None
            except UnicodeError:
                yield None, "invalid"
        return
    if path.suffix.lower() != ".jsonl":
        raise ValueError("Only .txt and .jsonl inputs are supported")
    with path.open("rb") as stream:
        while True:
            raw = stream.readline(MAX_BYTES + 1)
            if not raw:
                break
            if len(raw) > MAX_BYTES:
                while raw and not raw.endswith(b"\n"):
                    raw = stream.readline(MAX_BYTES + 1)
                yield None, "oversized"
                continue
            try:
                row = json.loads(raw.decode("utf-8"))
                if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                    raise ValueError("Expected text field")
                yield row, None
            except (ValueError, UnicodeError, RecursionError):
                yield None, "invalid"

def prepare(manifest, output, seed="outrix-v1"):
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    sources = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(sources, list) or not sources:
        raise ValueError("Manifest must be a nonempty source list")
    ids = set()
    for source in sources:
        if not isinstance(source, dict) or any(not isinstance(source.get(k), str) or not source[k].strip()
               for k in ("id", "path", "license", "origin", "attribution")):
            raise ValueError("Each source needs id, path, license, origin and attribution")
        if source["id"] in ids or source["license"] not in LICENSES or source.get("reviewed") is not True:
            raise ValueError("Source IDs must be unique and licenses reviewed and allowlisted")
        ids.add(source["id"])
        path = (manifest.parent / source["path"]).resolve()
        if not path.is_file() or path.suffix.lower() not in {".txt", ".jsonl"}:
            raise ValueError("Source must be an existing .txt or .jsonl file")
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    split_counts = Counter()
    characters = Counter()
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".dataset-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        with sqlite3.connect(Path(tmp) / "seen.sqlite") as db:
            db.execute("CREATE TABLE seen (hash TEXT PRIMARY KEY)")
            from contextlib import ExitStack
            with ExitStack() as stack:
                files = {s: stack.enter_context((stage / (s + ".jsonl")).open("w", encoding="utf-8", newline="\n"))
                         for s in ("train", "validation", "test")}
                for source in sources:
                    for row, error in records((manifest.parent / source["path"]).resolve()):
                        counts["read"] += 1
                        if error:
                            counts[error] += 1
                            continue
                        text = clean(row["text"])
                        if len(text) < 20:
                            counts["too_short"] += 1
                            continue
                        if any(pattern.search(text) for pattern in PRIVACY):
                            counts["privacy_rejected"] += 1
                            continue
                        key = digest(text)
                        if db.execute("INSERT OR IGNORE INTO seen VALUES (?)", (key,)).rowcount == 0:
                            counts["duplicate"] += 1
                            continue
                        split = split_for(key, seed)
                        record = {"id": key, "text": text, "source_id": source["id"],
                                  "license": source["license"]}
                        files[split].write(json.dumps(record, ensure_ascii=False) + "\n")
                        counts["accepted"] += 1
                        split_counts[split] += 1
                        characters[split] += len(text)
                        if counts["accepted"] % 1000 == 0:
                            db.commit()
            db.commit()
        # Explicitly close SQLite before temporary directory cleanup on Windows.
        db.close()
        if not counts["accepted"]:
            raise ValueError("No accepted documents")
        hashes = {}
        for split in ("train", "validation", "test"):
            with (stage / (split + ".jsonl")).open("rb") as stream:
                hashes[split] = hashlib.file_digest(stream, "sha256").hexdigest()
        report = {"schema_version": 1, "seed": seed, "target_ratios": [0.9, 0.05, 0.05],
                  "counts": dict(counts), "splits": {s: split_counts[s] for s in hashes},
                  "characters": {s: characters[s] for s in hashes}, "sha256": hashes,
                  "sources": [{k: source[k] for k in ("id", "license", "origin", "attribution")} for source in sources]}
        (stage / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        stage.rename(output)
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", default="outrix-v1")
    args = parser.parse_args()
    print(json.dumps(prepare(args.manifest, args.output, args.seed), indent=2))

if __name__ == "__main__":
    main()
