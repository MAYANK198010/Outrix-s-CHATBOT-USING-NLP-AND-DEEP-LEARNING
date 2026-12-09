# Custom byte-level BPE

Train on a Phase 2 processed directory (only train.jsonl is read, and its SHA-256 is verified):

```powershell
python -m outrixlm.tokenizer train --dataset data/processed/demo --output tokenizer/artifacts/demo.json --vocab-size 4096
python -m outrixlm.tokenizer encode --tokenizer tokenizer/artifacts/demo.json --text "Hello world!" --bos --eos
python -m outrixlm.tokenizer decode --tokenizer tokenizer/artifacts/demo.json --ids 257 72 105 258
```

IDs 0–255 represent UTF-8 bytes; PAD=256, BOS=257, EOS=258, UNK=259. UNK is reserved and is not needed for valid Unicode input. Learned merges start at 260. All valid Unicode strings round-trip; arbitrary generated invalid UTF-8 is decoded with replacement characters. Whitespace is preserved; merges do not cross regex lexical chunks or 256-byte chunk boundaries. Ties use lexicographic pair order. JSON artifacts contain ordered merges, special IDs, actual vocabulary size and training statistics. Existing artifacts are not overwritten.

Training streams input and aggregates repeated chunks, with a default 1 MB prefix budget (--max-bytes). The budget bounds sampled bytes, not exact RAM; Python counters have overhead. Each merge rescans the aggregated sequences, so this reference implementation is CPU-oriented and not optimized for huge corpora. Target vocabulary is a ceiling; training stops when no pair reaches --min-frequency (default 2). Use the actual vocabulary size when configuring the future model, or explicitly reserve unused embedding IDs. Demo data is not a real training corpus. Do not fit on validation/test data. For a real corpus, review sampling representativeness and benchmark before increasing the byte budget.
