"""Deterministic byte-level BPE, implemented using the standard library."""
import argparse
import hashlib
import heapq
import json
import re
from collections import Counter
from pathlib import Path

PAD, BOS, EOS, UNK = range(256, 260)
SPECIAL = {"PAD": PAD, "BOS": BOS, "EOS": EOS, "UNK": UNK}
BASE = 260
# Preserve all whitespace; bound merges to lexical chunks.
CHUNKS = re.compile(r"\s+|\w+|[^\w\s]+")
CHUNK_BYTES = 256

def chunks(text):
    for match in CHUNKS.finditer(text):
        raw = match.group().encode("utf-8")
        for i in range(0, len(raw), CHUNK_BYTES):
            yield raw[i:i + CHUNK_BYTES]

def merge(seq, pair, token):
    result = []
    i = 0
    while i < len(seq):
        if i + 1 < len(seq) and (seq[i], seq[i + 1]) == pair:
            result.append(token)
            i += 2
        else:
            result.append(seq[i])
            i += 1
    return tuple(result)

class ByteBPE:
    def __init__(self, merges=()):
        self.merges = []
        self.vocab = {i: bytes([i]) for i in range(256)}
        self.ranks = {}
        for pair in merges:
            if not isinstance(pair, (tuple, list)) or len(pair) != 2 or any(type(x) is not int or x not in self.vocab for x in pair):
                raise ValueError("Invalid merge references")
            pair = tuple(pair)
            if pair in self.ranks:
                raise ValueError("Duplicate merge")
            token = BASE + len(self.merges)
            value = self.vocab[pair[0]] + self.vocab[pair[1]]
            if len(value) > CHUNK_BYTES:
                raise ValueError("Merge exceeds byte chunk limit")
            self.vocab[token] = value
            self.ranks[pair] = token
            self.merges.append(pair)

    @property
    def vocab_size(self):
        return BASE + len(self.merges)

    def encode(self, text, bos=False, eos=False):
        ids = [BOS] if bos else []
        for raw in chunks(text):
            seq = tuple(raw)
            while len(seq) > 1:
                pairs = zip(seq, seq[1:])
                pair = min((p for p in pairs if p in self.ranks),
                           key=self.ranks.__getitem__, default=None)
                if pair is None:
                    break
                seq = merge(seq, pair, self.ranks[pair])
            ids.extend(seq)
        if eos:
            ids.append(EOS)
        return ids

    def decode(self, ids, skip_special=True):
        parts = []
        for token in ids:
            if type(token) is not int:
                raise ValueError("Token IDs must be integers")
            if token in self.vocab:
                parts.append(self.vocab[token])
            elif token in SPECIAL.values():
                if not skip_special:
                    parts.append(("<" + next(k for k,v in SPECIAL.items() if v == token) + ">").encode())
            else:
                raise ValueError("Unknown token ID")
        return b"".join(parts).decode("utf-8", errors="replace")

    def save(self, path, stats=None):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "algorithm": "byte-bpe", "special": SPECIAL,
                   "chunk_bytes": CHUNK_BYTES, "merges": self.merges,
                   "vocab_size": self.vocab_size, "stats": stats or {}}
        with path.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
            stream.write("\n")

    @classmethod
    def load(cls, path):
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict):
            raise ValueError("Expected a tokenizer object")
        if (data.get("version"), data.get("algorithm"), data.get("special"), data.get("chunk_bytes")) != (1, "byte-bpe", SPECIAL, CHUNK_BYTES):
            raise ValueError("Unsupported tokenizer format")
        if not isinstance(data.get("merges"), list) or len(data["merges"]) > 32768 - BASE:
            raise ValueError("Invalid merge list")
        obj = cls(data["merges"])
        if obj.vocab_size != data.get("vocab_size"):
            raise ValueError("Vocabulary size mismatch")
        return obj

def train(texts, vocab_size=4096, min_frequency=2, max_bytes=1_000_000):
    if not BASE <= vocab_size <= 32768 or min_frequency < 2 or max_bytes < 1:
        raise ValueError("Invalid training limits")
    words = Counter()
    used = documents = 0
    for text in texts:
        documents += 1
        for raw in chunks(text):
            if used + len(raw) > max_bytes:
                break
            words[tuple(raw)] += 1
            used += len(raw)
        else:
            continue
        break
    if not used:
        raise ValueError("Empty training corpus")
    merges, token_count = indexed_merges(words, vocab_size, min_frequency)
    obj = ByteBPE(merges)
    return obj, {"documents_seen": documents, "training_bytes": used,
                 "target_vocab_size": vocab_size, "actual_vocab_size": obj.vocab_size,
                 "min_frequency": min_frequency, "max_bytes": max_bytes,
                 "training_tokens": token_count}


def indexed_merges(words, vocab_size, min_frequency):
    """Weighted pair index: only revisit chunks containing the chosen pair.

    Same tie-break and non-overlapping merge semantics as the original trainer.
    Periodically compact the lazy heap to bound stale entries.
    """
    sequences = list(words)
    weights = list(words.values())
    counts = Counter()
    owners = {}
    for index, seq in enumerate(sequences):
        for pair, multiplicity in Counter(zip(seq, seq[1:])).items():
            counts[pair] += multiplicity * weights[index]
            owners.setdefault(pair, set()).add(index)
    heap = [(-count, pair) for pair, count in counts.items()]
    heapq.heapify(heap)
    merges = []
    while heap and BASE + len(merges) < vocab_size:
        negative, pair = heapq.heappop(heap)
        if counts.get(pair, 0) != -negative:
            continue
        if -negative < min_frequency:
            break
        token = BASE + len(merges)
        changed = set()
        for index in list(owners[pair]):
            old = sequences[index]
            new = merge(old, pair, token)
            sequences[index] = new
            before = Counter(zip(old, old[1:]))
            after = Counter(zip(new, new[1:]))
            for affected in before.keys() | after.keys():
                delta = after[affected] - before[affected]
                if not delta:
                    continue
                changed.add(affected)
                counts[affected] += delta * weights[index]
                if not before[affected]:
                    owners.setdefault(affected, set()).add(index)
                elif not after[affected]:
                    owners[affected].remove(index)
                if counts[affected] == 0:
                    del counts[affected]
                    del owners[affected]
        merges.append(pair)
        for affected in changed:
            if affected in counts:
                heapq.heappush(heap, (-counts[affected], affected))
        if len(heap) > 4 * len(counts) + 1024:
            heap = [(-count, p) for p, count in counts.items()]
            heapq.heapify(heap)
    return merges, sum(len(seq) * count for seq, count in zip(sequences, weights))


def training_texts(directory, category=None):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    path = directory / "train.jsonl"
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != manifest["sha256"]["train"]:
            raise ValueError("Training split hash mismatch")
        stream.seek(0)
        while line := stream.readline(12_004_097):
            if len(line) > 12_004_096:
                raise ValueError("Oversized training record")
            row = json.loads(line)
            if not isinstance(row.get("text"), str):
                raise ValueError("Invalid training record")
            if category is None or row.get("category") == category:
                yield row["text"]


def balanced_training_texts(directory):
    """Interleave English/programming documents with bounded memory, train only."""
    streams = [training_texts(directory, category) for category in ("english", "programming")]
    try:
        first = [next(stream, None) for stream in streams]
        if any(text is None for text in first):
            raise ValueError("Balanced tokenizer fitting requires both corpus categories in train")
        yield from first
        active = streams[:]
        while active:
            remaining = []
            for stream in active:
                text = next(stream, None)
                if text is not None:
                    yield text
                    remaining.append(stream)
            active = remaining
    finally:
        for stream in streams:
            stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--dataset", required=True)
    fit.add_argument("--output", required=True)
    fit.add_argument("--vocab-size", type=int, default=4096)
    fit.add_argument("--min-frequency", type=int, default=2)
    fit.add_argument("--max-bytes", type=int, default=1_000_000)
    fit.add_argument("--balanced", action="store_true", help="Interleave English and programming training documents")
    enc = sub.add_parser("encode")
    enc.add_argument("--tokenizer", required=True)
    enc.add_argument("--text", required=True)
    enc.add_argument("--bos", action="store_true")
    enc.add_argument("--eos", action="store_true")
    dec = sub.add_parser("decode")
    dec.add_argument("--tokenizer", required=True)
    dec.add_argument("--ids", nargs="+", type=int, required=True)
    args = parser.parse_args()
    if args.command == "train":
        dataset = Path(args.dataset)
        manifest = json.loads((dataset / "manifest.json").read_text(encoding="utf-8"))
        texts = balanced_training_texts(dataset) if args.balanced else training_texts(dataset)
        try:
            obj, stats = train(texts, args.vocab_size, args.min_frequency, args.max_bytes)
        finally:
            texts.close()
        if args.balanced:
            stats["sampling"] = "category-round-robin-v1"
        with (dataset / "train.jsonl").open("rb") as stream:
            verified = hashlib.file_digest(stream, "sha256").hexdigest()
        if verified != manifest["sha256"]["train"]:
            raise ValueError("Training split changed during tokenizer fitting")
        stats["training_split_sha256"] = verified
        obj.save(args.output, stats)
        print(json.dumps(stats, indent=2))
    elif args.command == "encode":
        print(json.dumps(ByteBPE.load(args.tokenizer).encode(args.text, args.bos, args.eos)))
    else:
        print(ByteBPE.load(args.tokenizer).decode(args.ids))

if __name__ == "__main__":
    main()
