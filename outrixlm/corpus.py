"""Phase 7: audited, streaming ingestion of locally acquired English and code."""
import argparse
from collections import Counter
from contextlib import ExitStack, closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3
import tempfile
import unicodedata

from outrixlm.dataset import LICENSES, MAX_BYTES, PRIVACY, digest, records, split_for
from outrixlm.storage import publish_directory

SPLITS = ("train", "validation", "test")
CATEGORIES = ("english", "programming")
MAX_SOURCES = 64
WORD = re.compile(r"\w+", re.UNICODE)


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_sources(manifest):
    manifest = Path(manifest).resolve()
    if manifest.stat().st_size > 1_000_000:
        raise ValueError("Source manifest exceeds 1 MB")
    payload = json.loads(manifest.read_text(encoding="utf-8-sig"))
    if not isinstance(payload, list) or not 1 <= len(payload) <= MAX_SOURCES:
        raise ValueError(f"Source manifest must contain 1–{MAX_SOURCES} sources")
    required = ("id", "path", "license", "origin", "attribution",
                "license_evidence", "category", "language", "sha256")
    seen = set()
    for item in payload:
        if (not isinstance(item, dict) or
                any(not isinstance(item.get(k), str) or not item[k].strip()
                    or len(item[k]) > 2048 for k in required)):
            raise ValueError("Source metadata missing or invalid")
        if (item["id"] in seen or item["license"] not in LICENSES
                or item.get("reviewed") is not True):
            raise ValueError("Source IDs must be unique and licenses reviewed and allowlisted")
        if item["category"] not in CATEGORIES or item["language"] != "en":
            raise ValueError("Use category english/programming and language en")
        if not re.fullmatch(r"[a-fA-F0-9]{64}", item["sha256"]):
            raise ValueError("Source sha256 must be a SHA-256 hex digest")
        path = (manifest.parent / item["path"]).resolve()
        if not path.is_file() or path.suffix.lower() not in (".txt", ".jsonl"):
            raise ValueError("Source must be an existing .txt or .jsonl file")
        if file_hash(path) != item["sha256"].lower():
            raise ValueError(f"Source hash mismatch: {item['id']}")
        if item.get("split_by", "content") not in ("content", "file"):
            raise ValueError("Unknown split policy")
        if "license_notice" in item or "license_notice_sha256" in item:
            notice_files(manifest.parent, item)
        seen.add(item["id"])
        yield item, path


def notice_files(root, item):
    """Validate a bounded, source-specific license notice (never arbitrary paths)."""
    source_id = item["id"]
    expected = f"licenses/{source_id}.txt"
    digest_hex = item.get("license_notice_sha256")
    if (not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", source_id)
            or item.get("license_notice") != expected
            or not isinstance(digest_hex, str)
            or not re.fullmatch(r"[a-f0-9]{64}", digest_hex)):
        raise ValueError("Invalid source license notice metadata")
    path = root / expected
    if not path.is_file() or path.stat().st_size > 65536 or file_hash(path) != digest_hex:
        raise ValueError(f"License notice missing or hash mismatch: {source_id}")
    return path


def file_group(row, source_id):
    path = row.get("source_path")
    if (not isinstance(path, str) or not path or len(path) > 1024
            or "\\" in path or path.startswith("/")
            or any(p in ("", ".", "..") or ":" in p for p in path.split("/"))):
        raise ValueError("File-grouped sources require safe source_path metadata")
    return path, digest(source_id + ":" + path)


def normalize(text, category):
    text = unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = "".join(c for c in text if c in "\n\t" or unicodedata.category(c) not in {"Cc", "Cs"})
    # Preserve meaningful leading whitespace and case in programming records.
    if category == "programming":
        return text.strip("\n")
    return "\n".join(line.rstrip() for line in text.split("\n")).strip()


def quality(text, category, min_chars, max_chars):
    if len(text.strip()) < min_chars:
        return "too_short"
    if len(text) > max_chars:
        return "too_long"
    if any(pattern.search(text) for pattern in PRIVACY):
        return "privacy_rejected"
    if category == "english":
        words = WORD.findall(text.casefold())
        if not words or sum(c.isalpha() for c in text) / len(text) < 0.35:
            return "low_text_quality"
        if len(words) >= 20:
            frequencies = Counter(words)
            if len(frequencies) < 4 or frequencies.most_common(1)[0][1] / len(words) > 0.5:
                return "repetitive"
    return None


def prepare(manifest, output, seed="outrix-corpus-v1", min_chars=40, max_chars=65536):
    """Write an immutable Phase-2-compatible split set plus audit information."""
    if (type(min_chars) is not int or type(max_chars) is not int
            or not 1 <= min_chars <= max_chars <= MAX_BYTES):
        raise ValueError("Invalid document length limits")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Choose a new output directory")
    manifest = Path(manifest).resolve()
    manifest_hash = file_hash(manifest)
    sources = list(read_sources(manifest))
    output.parent.mkdir(parents=True, exist_ok=True)
    counts, split_counts, chars, byte_counts = Counter(), Counter(), Counter(), Counter()
    by_source = {item["id"]: Counter() for item, _ in sources}
    by_category = {category: Counter() for category in CATEGORIES}
    source_splits = {item["id"]: Counter() for item, _ in sources}
    category_splits = {category: Counter() for category in CATEGORIES}
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".corpus-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        for item, _ in sources:
            if "license_notice" in item:
                notice = notice_files(manifest.parent, item)
                destination = stage / item["license_notice"]
                destination.parent.mkdir(exist_ok=True)
                raw = notice.read_bytes()
                if hashlib.sha256(raw).hexdigest() != item["license_notice_sha256"]:
                    raise ValueError("License notice changed during preparation")
                destination.write_bytes(raw)
        with closing(sqlite3.connect(Path(tmp) / "seen.sqlite")) as db, ExitStack() as stack:
            db.execute("PRAGMA cache_size = -8192")  # SQLite page cache ~8 MiB
            db.execute("CREATE TABLE seen (exact TEXT PRIMARY KEY, prose TEXT UNIQUE)")
            files = {s: stack.enter_context((stage / f"{s}.jsonl").open(
                "w", encoding="utf-8", newline="\n")) for s in SPLITS}
            # Interleave source records, rather than always consuming all English
            # records first. Each iterator retains only its current bounded row.
            active = [(item, path, records(path)) for item, path in sources]
            for _, _, iterator in active:
                stack.callback(iterator.close)
            while active:
                remaining = []
                for item, path, iterator in active:
                    try:
                        row, reason = next(iterator)
                    except StopIteration:
                        if file_hash(path) != item["sha256"].lower():
                            raise ValueError(f"Source changed during ingestion: {item['id']}")
                        continue
                    remaining.append((item, path, iterator))
                    source_id, category = item["id"], item["category"]
                    counters = (counts, by_source[source_id], by_category[category])
                    for counter in counters:
                        counter["read"] += 1
                    if reason is None:
                        text = normalize(row["text"], category)
                        reason = quality(text, category, min_chars, max_chars)
                    if reason is None:
                        key = digest(text)
                        prose = digest(" ".join(text.casefold().split())) if category == "english" else None
                        if db.execute("INSERT OR IGNORE INTO seen VALUES (?, ?)",
                                      (key, prose)).rowcount == 0:
                            reason = "duplicate"
                    if reason is None:
                        group_path, group = (file_group(row, source_id)
                                             if item.get("split_by") == "file" else (None, None))
                        split = split_for(group or prose or key, seed)
                        record = {"id": key, "text": text, "source_id": source_id,
                                  "license": item["license"], "category": category, "language": "en"}
                        if group_path is not None:
                            record.update(source_path=group_path, group_id=group)
                        files[split].write(json.dumps(record, ensure_ascii=False) + "\n")
                        split_counts[split] += 1
                        source_splits[source_id][split] += 1
                        category_splits[category][split] += 1
                        chars[split] += len(text)
                        byte_counts[split] += len(text.encode("utf-8"))
                        reason = "accepted"
                    for counter in counters:
                        counter[reason] += 1
                    if counts["read"] % 1000 == 0:
                        db.commit()
                active = remaining
            db.commit()
        if file_hash(manifest) != manifest_hash:
            raise ValueError("Source manifest changed during ingestion")
        if any(not split_counts[s] for s in SPLITS):
            raise ValueError("Train, validation and test must all contain documents; add diverse sources")
        report = {
            "schema_version": 1, "seed": seed, "target_ratios": [0.9, 0.05, 0.05],
            "counts": dict(counts), "splits": {s: split_counts[s] for s in SPLITS},
            "characters": {s: chars[s] for s in SPLITS},
            "utf8_bytes": {s: byte_counts[s] for s in SPLITS},
            "sha256": {s: file_hash(stage / f"{s}.jsonl") for s in SPLITS},
            "sources": [{k: item[k] for k in ("id", "license", "origin", "attribution",
                         "license_evidence", "category", "language", "sha256", "reviewed",
                         "split_by", "license_notice", "license_notice_sha256") if k in item}
                        for item, _ in sources],
            "quality": {
                "source_manifest_sha256": manifest_hash,
                "min_chars": min_chars, "max_chars": max_chars,
                "deduplication": "exact NFC text; English casefold + whitespace",
                "split_policy": "source file group when declared; otherwise content hash",
                "acceptance_rate": counts["accepted"] / counts["read"],
                "by_source": {k: dict(v) for k, v in by_source.items()},
                "by_category": {k: dict(v) for k, v in by_category.items()},
                "source_splits": {k: dict(v) for k, v in source_splits.items()},
                "category_splits": {k: dict(v) for k, v in category_splits.items()},
            },
        }
        (stage / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (stage / "quality.json").write_text(json.dumps(report["quality"], indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError("Choose a new output directory")
        publish_directory(stage, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", default="outrix-corpus-v1")
    parser.add_argument("--min-chars", type=int, default=40)
    parser.add_argument("--max-chars", type=int, default=65536)
    args = parser.parse_args()
    try:
        report = prepare(args.manifest, args.output, args.seed, args.min_chars, args.max_chars)
        print(json.dumps(report, indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"Corpus preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
