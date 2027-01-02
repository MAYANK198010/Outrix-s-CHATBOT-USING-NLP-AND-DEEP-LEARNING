"""Build a balanced, hash-pinned curriculum without altering previous datasets."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import re
from fractions import Fraction
import tempfile

from outrixlm.dataset import PRIVACY, digest
from outrixlm.instruction_data import (SPLITS, encode_example, prepare, source_metadata,
                                       source_rows)
from outrixlm.storage import publish_directory
from outrixlm.tokenizer import ByteBPE
from outrixlm.training_data import sha256

CATEGORIES = ("general", "python", "c_cpp", "dsa", "cs", "math",
              "conversation", "english", "dbms", "os", "network")
DEFAULT_MANIFEST = "data/instruction_curriculum/sources.json"
MAX_INPUT_ROWS = 20_000
MAX_INPUT_BYTES = 64 * 1024**2


def arithmetic_check(row):
    """Check a narrow set of explicitly recognized arithmetic questions.

    No eval or execution. Unrecognized natural language is not verified.
    """
    if row.get("category") != "math":
        return False
    question = row["user"].strip()
    rules = (
        (r"Calculate (-?\d{1,6}) \+ (-?\d{1,6})\.", lambda a, b: a + b),
        (r"Calculate (-?\d{1,6}) - (-?\d{1,6})\.", lambda a, b: a - b),
        (r"Multiply (-?\d{1,6}) by (-?\d{1,6})\.", lambda a, b: a * b),
        (r"What is the remainder of (\d{1,6}) divided by (\d{1,6})\?", lambda a, b: a % b),
        (r"Find (\d{1,6}) percent of (\d{1,6})\.", lambda a, b: Fraction(a * b, 100)),
        (r"Solve x \+ (-?\d{1,6}) = (-?\d{1,6})\.", lambda a, b: b - a),
        (r"What is the mean of (-?\d{1,6}), (-?\d{1,6}) and (-?\d{1,6})\?",
         lambda a, b, c: Fraction(a + b + c, 3)),
        (r"Find the area of a rectangle with sides (\d{1,6}) and (\d{1,6})\.", lambda a, b: a * b),
    )
    for pattern, operation in rules:
        match = re.fullmatch(pattern, question, re.I)
        if match:
            try:
                expected = operation(*map(int, match.groups()))
                answer = row["assistant"].strip()
                # Bound parsing and require a plain rational number.
                if not re.fullmatch(r"-?\d{1,20}(?:[./]\d{1,20})?", answer):
                    raise ValueError("Expected plain numeric answer")
                if Fraction(answer) != expected:
                    raise ValueError("Wrong arithmetic answer")
            except (ValueError, ZeroDivisionError) as exc:
                raise ValueError(f"Arithmetic check failed in group {row['group']}") from exc
            return True
    return False


def mix(manifests, output, tokenizer_path, sequence_length=192, seed=42, caps=None):
    """Uniform example counts per category per split, with strict preflight.

    Each source keeps its licensing and provenance; only selected rows are
    republished. Explicit semantic groups remain in a single split.
    """
    if type(sequence_length) is not int or not 1 <= sequence_length <= 256:
        raise ValueError("Use a sequence length in [1, 256] for Nano v2")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("Seed must be a uint32")
    caps = {} if caps is None else caps
    if set(caps) - set(SPLITS) or any(type(n) is not int or n < 1 for n in caps.values()):
        raise ValueError("Category caps must be positive integer split counts")
    if not manifests:
        raise ValueError("Supply at least one licensed manifest")
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Choose a new instruction dataset directory")
    tokenizer_hash = sha256(tokenizer_path)
    tokenizer = ByteBPE.load(tokenizer_path)
    if sha256(tokenizer_path) != tokenizer_hash:
        raise ValueError("Tokenizer changed during loading")
    pools = defaultdict(list)
    groups, prompts, sources = {}, {}, {}
    counts, available = Counter(), {s: Counter() for s in SPLITS}
    input_bytes = 0
    for manifest in manifests:
        for meta, path in source_metadata(manifest):
            if meta["id"] in sources or len(sources) >= 64:
                raise ValueError("Source IDs must be globally unique; at most 64 sources")
            sources[meta["id"]] = meta
            input_bytes += path.stat().st_size
            if input_bytes > MAX_INPUT_BYTES:
                raise ValueError("Instruction sources exceed the 64 MiB review limit")
            for row, error in source_rows(path):
                counts["read"] += 1
                if counts["read"] > MAX_INPUT_ROWS:
                    raise ValueError("Instruction sources exceed 20,000 rows")
                if error:
                    raise ValueError(f"{meta['id']}: malformed or oversized row")
                category, split, group = row.get("category"), row["split"], row["group"]
                if category not in CATEGORIES:
                    raise ValueError("Every instruction requires a recognized category")
                if any(p.search(row[k]) for p in PRIVACY for k in ("user", "assistant")):
                    raise ValueError("Possible private data in source; review before mixing")
                prior_group = groups.setdefault(group, (split, category))
                if prior_group != (split, category):
                    raise ValueError("Instruction group crosses splits or categories")
                key = digest(" ".join(row["user"].casefold().split()))
                answer = digest(row["assistant"])
                prior = prompts.get(key)
                if prior is not None:
                    if prior != (split, category, answer):
                        raise ValueError("Duplicate instruction crosses splits/categories or conflicts")
                    counts["duplicate"] += 1
                    continue
                prompts[key] = (split, category, answer)
                counts["arithmetic_checked"] += int(arithmetic_check(row))
                encoded = encode_example(tokenizer, row, sequence_length)
                if encoded is None:
                    raise ValueError(f"Overlength instruction in group {group}; shorten or increase sequence length")
                pools[split, category].append((meta["id"], row, encoded[2]))
                available[split][category] += 1
            if sha256(path) != meta["sha256"]:
                raise ValueError("Source changed during review")
    # Balance by examples, not by answer tokens; report token imbalance too.
    selected = defaultdict(list)
    selected_counts = {s: Counter() for s in SPLITS}
    target_counts = {s: Counter() for s in SPLITS}
    rng = random.Random(seed)
    for split in SPLITS:
        n = min(len(pools[split, c]) for c in CATEGORIES)
        if not n:
            raise ValueError(f"Every category needs an eligible {split} example")
        n = min(n, caps.get(split, n))
        for category in CATEGORIES:
            items = pools[split, category]
            rng.shuffle(items)
            for source, row, tokens in items[:n]:
                selected[source].append(row)
                selected_counts[split][category] += 1
                target_counts[split][category] += tokens
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".curriculum-", dir=output.parent) as temp:
        stage = Path(temp)
        filtered_sources = []
        for i, (source, rows) in enumerate(selected.items()):
            path = stage / f"source-{i}.jsonl"
            with path.open("w", encoding="utf-8", newline="\n") as out:
                for row in rows:
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
            filtered_sources.append({**sources[source], "path": path.name,
                                     "sha256": sha256(path), "reviewed": True})
        manifest = stage / "sources.json"
        manifest.write_text(json.dumps(filtered_sources, indent=2), encoding="utf-8")
        prepared = stage / "prepared"
        report = prepare(manifest, prepared)
        total = sum(sum(c.values()) for c in selected_counts.values())
        if report["counts"]["accepted"] != total or report["counts"]["read"] != total:
            raise ValueError("Prepared data differs from reviewed selection")
        if report["category_counts"] != {s: dict(selected_counts[s]) for s in SPLITS}:
            raise ValueError("Prepared category distribution differs from selection")
        report["mix"] = {
            "version": 1, "seed": seed, "sequence_length": sequence_length,
            "tokenizer_sha256": tokenizer_hash, "input_counts": dict(counts),
            "available_by_category": {s: dict(available[s]) for s in SPLITS},
            "selected_answer_targets": {s: dict(target_counts[s]) for s in SPLITS},
            "dropped_for_balance": sum(sum(c.values()) for c in available.values()) - total,
            "original_sources": list(sources.values()),
            "note": "Uniform example counts, not equal target-token weights. "
                    "Exact/group deduplication and heuristics are not factual or semantic verification."
        }
        (prepared / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        publish_directory(prepared, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", action="append", help="Reviewed local source manifest (repeatable)")
    parser.add_argument("--output", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--sequence-length", type=int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    for split in SPLITS:
        parser.add_argument(f"--{split}-per-category", type=int)
    parser.add_argument("--accept-reviewed-sources", action="store_true")
    args = parser.parse_args()
    if not args.accept_reviewed_sources:
        parser.error("Review the sources and docs/phase8.5.md before accepting")
    caps = {s: getattr(args, f"{s}_per_category") for s in SPLITS
            if getattr(args, f"{s}_per_category") is not None}
    try:
        print(json.dumps(mix(args.manifest or [DEFAULT_MANIFEST], args.output, args.tokenizer,
                             args.sequence_length, args.seed, caps), indent=2))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"Curriculum preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
