"""Reviewed single-turn instruction data and disk-backed response-only batches."""
import hashlib
import json
import re
import sqlite3
import tempfile
from collections import Counter
from contextlib import ExitStack, closing
from pathlib import Path

import numpy as np
import torch

from outrixlm.dataset import LICENSES, PRIVACY, clean, digest
from outrixlm.storage import publish_directory
from outrixlm.tokenizer import PAD
from outrixlm.training_data import IGNORE, sha256

SPLITS = ("train", "validation", "test")
OBJECTIVE = "assistant-only-v1"
TEMPLATE = "user-outrixlm-v1"
MAX_ROW = 65536
MAX_FIELD = 4096
MASK = 65535


def read_json(path, limit=1_000_000):
    with Path(path).open("rb") as stream:
        raw = stream.read(limit + 1)
    if len(raw) > limit:
        raise ValueError("Instruction manifest exceeds size limit")
    return json.loads(raw.decode("utf-8-sig"))


def prompt_text(user):
    # The answer is encoded separately, so BPE cannot merge across the boundary.
    if not isinstance(user, str) or not user.strip() or len(user.encode("utf-8")) > MAX_FIELD:
        raise ValueError("Instruction must be nonempty and at most 4096 UTF-8 bytes")
    if re.search(r"(?im)^\s*(?:user|outrixlm):", user):
        raise ValueError("Reserved role marker in instruction")
    return f"User: {user}\nOutrixLM: "


def normalized_row(row):
    if not isinstance(row, dict):
        raise ValueError("Expected instruction object")
    if row.get("split") not in SPLITS or not isinstance(row.get("group"), str):
        raise ValueError("Expected explicit split and group")
    group = row["group"]
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", group):
        raise ValueError("Invalid instruction group")
    texts = {}
    for key in ("user", "assistant"):
        value = row.get(key)
        if not isinstance(value, str):
            raise ValueError("Expected user and assistant text")
        value = clean(value)
        if not value.strip() or len(value.encode("utf-8")) > MAX_FIELD:
            raise ValueError("Empty or oversized instruction field")
        if re.search(r"(?im)^\s*(?:user|outrixlm):", value):
            raise ValueError("Reserved role marker")
        texts[key] = value
    result = {"split": row["split"], "group": group, **texts}
    # Optional, backwards-compatible Phase 8.5 metadata.
    if "category" in row:
        category = row["category"]
        if not isinstance(category, str) or not re.fullmatch(r"[a-z][a-z0-9_]{0,39}", category):
            raise ValueError("Invalid instruction category")
        result["category"] = category
    return result


def source_rows(path):
    with Path(path).open("rb") as stream:
        while raw := stream.readline(MAX_ROW + 1):
            if len(raw) > MAX_ROW:
                while raw and not raw.endswith(b"\n"):
                    raw = stream.readline(MAX_ROW + 1)
                yield None, "oversized"
                continue
            try:
                yield normalized_row(json.loads(raw)), None
            except (ValueError, TypeError, UnicodeError, RecursionError):
                yield None, "invalid"


def source_metadata(manifest):
    manifest = Path(manifest).resolve()
    items = read_json(manifest)
    if not isinstance(items, list) or not 1 <= len(items) <= 64:
        raise ValueError("Expected 1–64 reviewed instruction sources")
    seen = set()
    for item in items:
        fields = ("id", "path", "license", "origin", "attribution", "license_evidence", "sha256")
        if (not isinstance(item, dict) or any(not isinstance(item.get(k), str)
                or not item[k].strip() or len(item[k]) > 2048 for k in fields)):
            raise ValueError("Missing instruction source metadata")
        if (item["id"] in seen or item["license"] not in LICENSES or
                item.get("reviewed") is not True or not re.fullmatch("[a-f0-9]{64}", item["sha256"])):
            raise ValueError("Instruction source must be unique, reviewed, licensed and hash-pinned")
        path = (manifest.parent / item["path"]).resolve()
        if not path.is_file() or path.suffix.lower() != ".jsonl" or sha256(path) != item["sha256"]:
            raise ValueError("Instruction source hash or file mismatch")
        seen.add(item["id"])
        yield {k: item[k] for k in fields if k != "path"}, path


def prepare(manifest, output):
    """Publish immutable, explicit split sets; exact/group leakage fails closed."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Choose a new instruction dataset directory")
    sources = list(source_metadata(manifest))
    output.parent.mkdir(parents=True, exist_ok=True)
    counts, split_counts = Counter(), Counter()
    category_counts = {s: Counter() for s in SPLITS}
    with tempfile.TemporaryDirectory(prefix=".instruction-", dir=output.parent) as temp:
        stage = Path(temp) / "result"
        stage.mkdir()
        with closing(sqlite3.connect(Path(temp) / "seen.sqlite")) as db, ExitStack() as stack:
            db.execute("CREATE TABLE groups (name TEXT PRIMARY KEY, split TEXT NOT NULL)")
            db.execute("CREATE TABLE prompts (hash TEXT PRIMARY KEY, split TEXT NOT NULL, answer TEXT NOT NULL)")
            files = {s: stack.enter_context((stage / f"{s}.jsonl").open("w", encoding="utf-8", newline="\n"))
                     for s in SPLITS}
            for meta, path in sources:
                for row, error in source_rows(path):
                    counts["read"] += 1
                    if error:
                        counts[error] += 1
                        continue
                    if any(pattern.search(row[key]) for pattern in PRIVACY for key in ("user", "assistant")):
                        counts["privacy_rejected"] += 1
                        continue
                    split, group = row["split"], row["group"]
                    prior = db.execute("SELECT split FROM groups WHERE name=?", (group,)).fetchone()
                    if prior is not None and prior[0] != split:
                        raise ValueError("Instruction group crosses splits")
                    db.execute("INSERT OR IGNORE INTO groups VALUES (?,?)", (group, split))
                    key = digest(" ".join(row["user"].casefold().split()))
                    answer = digest(row["assistant"])
                    prior = db.execute("SELECT split, answer FROM prompts WHERE hash=?", (key,)).fetchone()
                    if prior is not None:
                        if prior != (split, answer):
                            raise ValueError("Duplicate instruction crosses splits or has conflicting answers")
                        counts["duplicate"] += 1
                        continue
                    db.execute("INSERT INTO prompts VALUES (?,?,?)", (key, split, answer))
                    files[split].write(json.dumps({**row, "id": key, "source_id": meta["id"],
                                                   "license": meta["license"]}, ensure_ascii=False) + "\n")
                    split_counts[split] += 1
                    if "category" in row:
                        category_counts[split][row["category"]] += 1
                    counts["accepted"] += 1
                    if counts["accepted"] % 1000 == 0:
                        db.commit()
                if sha256(path) != meta["sha256"]:
                    raise ValueError("Instruction source changed during preparation")
        if any(not split_counts[s] for s in SPLITS):
            raise ValueError("Each instruction split needs at least one accepted example")
        report = {"schema_version": 1, "objective": OBJECTIVE, "template": TEMPLATE,
                  "counts": dict(counts), "splits": {s: split_counts[s] for s in SPLITS},
                  "sha256": {s: sha256(stage / f"{s}.jsonl") for s in SPLITS},
                  "sources": [meta for meta, _ in sources]}
        if any(category_counts.values()):
            report["category_counts"] = {s: dict(sorted(category_counts[s].items())) for s in SPLITS}
        (stage / "manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        publish_directory(stage, output)
    return report


def manifest_info(directory):
    path = Path(directory) / "manifest.json"
    # Parse and fingerprint the same bytes (bounded).
    with path.open("rb") as stream:
        raw = stream.read(1_000_001)
    if len(raw) > 1_000_000:
        raise ValueError("Instruction manifest exceeds limit")
    data = json.loads(raw)
    if (not isinstance(data, dict) or data.get("schema_version") != 1 or
            data.get("objective") != OBJECTIVE or data.get("template") != TEMPLATE):
        raise ValueError("Unsupported instruction dataset/template")
    if any(type(data["splits"][s]) is not int or data["splits"][s] < 1 or
           not re.fullmatch("[a-f0-9]{64}", data["sha256"][s]) for s in SPLITS):
        raise ValueError("Invalid instruction split metadata")
    if len(set(data["sha256"][s] for s in SPLITS)) != 3:
        raise ValueError("Instruction splits must differ")
    return data, hashlib.sha256(raw).hexdigest()


def encode_example(tokenizer, row, length):
    """Right-pad one example; only assistant continuation and EOS are targets."""
    prefix = tokenizer.encode(prompt_text(row["user"]), bos=True)
    response = tokenizer.encode(row["assistant"], eos=True)
    ids = prefix + response
    if len(ids) - 1 > length:
        return None
    x = np.full(length, PAD, dtype="<u2")
    y = np.full(length, MASK, dtype="<u2")
    x[:len(ids)-1] = ids[:-1]
    y[len(prefix)-1:len(ids)-1] = response
    return x, y, len(response)


def tokenize_instructions(directory, split, tokenizer, length, output, *, allow_test=False):
    if split not in ("train", "validation") and not (split == "test" and allow_test):
        raise ValueError("Fine-tuning cannot access test data")
    if type(length) is not int or not 1 <= length <= 4096 or tokenizer.vocab_size >= MASK:
        raise ValueError("Invalid instruction sequence length or vocabulary")
    manifest, manifest_hash = manifest_info(directory)
    count = targets = examples = skipped = 0
    digestor = hashlib.sha256()
    with (Path(directory) / f"{split}.jsonl").open("rb") as source, Path(output).open("xb") as target:
        while raw := source.readline(MAX_ROW + 1):
            if len(raw) > MAX_ROW:
                raise ValueError("Oversized prepared instruction")
            digestor.update(raw)
            row = normalized_row(json.loads(raw))
            if row["split"] != split:
                raise ValueError("Instruction split mismatch")
            count += 1
            pair = encode_example(tokenizer, row, length)
            if pair is None:
                skipped += 1
                continue
            x, y, n = pair
            target.write(n.to_bytes(2, "little"))
            target.write(x.tobytes())
            target.write(y.tobytes())
            examples += 1
            targets += n
    if digestor.hexdigest() != manifest["sha256"][split] or count != manifest["splits"][split]:
        raise ValueError("Instruction split hash/count mismatch")
    if not examples:
        raise ValueError("No examples fit the sequence length; use a larger profile or shorter examples")
    return {"sha256": digestor.hexdigest(), "documents": count, "examples": examples,
            "skipped_overlength": skipped, "tokens": targets, "manifest_sha256": manifest_hash}


class InstructionBlocks:
    """Fixed-size disk records; sample only the requested microbatch."""
    def __init__(self, path, sequence_length):
        self.length = sequence_length
        self.record_size = 2 + 4 * sequence_length
        size = Path(path).stat().st_size
        if sequence_length < 1 or size == 0 or size % self.record_size:
            raise ValueError("Invalid instruction token file")
        self.count = size // self.record_size
        self.stream = Path(path).open("rb")

    def __len__(self):
        return self.count

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stream.close()

    def seek(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        self.stream.seek(index * self.record_size)

    def valid_count(self, index):
        self.seek(index)
        raw = self.stream.read(2)
        n = int.from_bytes(raw, "little")
        if len(raw) != 2 or not 1 <= n <= self.length:
            raise ValueError("Invalid instruction target count")
        return n

    def block(self, index):
        n = self.valid_count(index)
        raw = self.stream.read(self.record_size - 2)
        if len(raw) != self.record_size - 2:
            raise ValueError("Truncated instruction token file")
        values = np.frombuffer(raw, dtype="<u2").astype(np.int64)
        x, y = torch.from_numpy(values[:self.length]), torch.from_numpy(values[self.length:])
        y[y == MASK] = IGNORE
        if int((y != IGNORE).sum()) != n:
            raise ValueError("Instruction mask count mismatch")
        return x, y

    def batch(self, indices, device):
        x, y = zip(*(self.block(i) for i in indices))
        return torch.stack(x).to(device), torch.stack(y).to(device)
