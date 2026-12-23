"""Bounded-memory tokenization and disk-backed next-token batches."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from outrixlm.dataset import MAX_BYTES
from outrixlm.tokenizer import PAD

IGNORE = -100
# A processed JSON row may contain escaped characters from the bounded raw record.
MAX_ROW = 6 * MAX_BYTES + 4096


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tokenize_split(directory, split, tokenizer, output, *, allow_test=False):
    """Verify the Phase 2 manifest; test access requires explicit evaluation opt-in."""
    if split not in ("train", "validation") and not (split == "test" and allow_test):
        raise ValueError("Training accepts only train and validation splits")
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported dataset manifest")
    path = directory / f"{split}.jsonl"
    count = docs = 0
    digest = hashlib.sha256()
    with path.open("rb") as source, Path(output).open("xb") as target:
        while raw := source.readline(MAX_ROW + 1):
            if len(raw) > MAX_ROW:
                raise ValueError(f"Oversized {split} record")
            digest.update(raw)
            row = json.loads(raw)
            if not isinstance(row, dict) or not isinstance(row.get("text"), str) or not row["text"]:
                raise ValueError(f"Invalid {split} text record")
            ids = tokenizer.encode(row["text"], bos=True, eos=True)
            target.write(np.asarray(ids, dtype="<u2").tobytes())
            count += len(ids)
            docs += 1
        if digest.hexdigest() != manifest["sha256"][split] or docs != manifest["splits"][split]:
            raise ValueError(f"{split} split hash or record count mismatch")
    if count < 2:
        raise ValueError(f"{split} split is empty; prepare a larger dataset")
    return {"sha256": digest.hexdigest(), "documents": docs, "tokens": count}


class TokenBlocks:
    """Read a single packed block at a time; only the final block is padded.

    Adjacent blocks share one boundary token so every next-token target is
    counted exactly once in a full pass. Documents are separated by BOS/EOS.
    """
    def __init__(self, path, sequence_length):
        self.path = Path(path)
        self.sequence_length = sequence_length
        size = self.path.stat().st_size
        if size < 4 or size % 2 or sequence_length < 1:
            raise ValueError("Invalid token stream or sequence length")
        self.tokens = size // 2
        self.blocks = (self.tokens - 1 + sequence_length - 1) // sequence_length
        self.stream = self.path.open("rb")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stream.close()

    def __len__(self):
        return self.blocks

    def valid_count(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        return min(self.sequence_length, self.tokens - 1 - index * self.sequence_length)

    def block(self, index):
        count = self.valid_count(index)
        self.stream.seek(index * self.sequence_length * 2)
        raw = self.stream.read((count + 1) * 2)
        if len(raw) != (count + 1) * 2:
            raise ValueError("Token stream truncated")
        ids = torch.from_numpy(np.frombuffer(raw, dtype="<u2").astype(np.int64))
        x = torch.full((self.sequence_length,), PAD, dtype=torch.long)
        y = torch.full((self.sequence_length,), IGNORE, dtype=torch.long)
        x[:count], y[:count] = ids[:-1], ids[1:]
        return x, y

    def batch(self, indices, device):
        pairs = [self.block(i) for i in indices]
        x, y = zip(*pairs)
        return torch.stack(x).to(device), torch.stack(y).to(device)
