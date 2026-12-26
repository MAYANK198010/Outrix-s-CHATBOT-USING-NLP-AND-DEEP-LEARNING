# Phase 7 — Dataset expansion and large-corpus pretraining

Phase 7 extends the existing Phase 2–6 pipeline without changing the checkpoint
format, replacing the tokenizer artifact format, adding mandatory dependencies,
or modifying existing environments or generated artifacts.

## Pipeline

1. Acquire source files locally from rights-cleared sources. Record the exact
   source revision, attribution, license evidence and SHA-256.
2. Ingest with outrixlm.corpus. It validates the manifest, streams bounded JSONL
   rows, normalizes text, rejects short/long, invalid, obvious private/secret and
   low-quality English records, deduplicates using SQLite, and interleaves
   sources. English case/whitespace variants are deduplicated; programming
   whitespace and case are retained. Source IDs must be unique.
3. Read manifest.json and quality.json. Check counts, rejection reasons, UTF-8
   bytes, category/source coverage, and split hashes. Splits are fixed seeded
   content-hash buckets targeting 90/5/5, not an exact quota. All three must be
   nonempty. Do not revise splits in response to test performance.
4. Train a larger custom byte-level BPE **only on train.jsonl**. The indexed
   weighted pair trainer updates affected chunks and preserves original
   deterministic merge semantics. The tokenizer records the input split hash.
5. Cache train and validation tokens as compact little-endian uint16 streams.
   Each contains BOS/EOS boundaries. Cache creation is staged; a cache is reused
   only when source split, tokenizer and cached-stream SHA-256 and lengths
   match. Test is neither read nor cached in training and planning.
6. Use outrixlm.pretrain plan to estimate the parameter count, workload, and
   disk/FP32 tensor storage. Train via the existing AdamW, warmup/cosine,
   accumulation, clipping, validation/perplexity, memory guard, ETA and atomic
   best/latest checkpoint engine. Use the same profile, device, tokenizer,
   dataset and PyTorch build on resume. Cached and uncached data identities are
   identical; the cache is optional, and older checkpoints remain supported.

## Windows: non-destructive starter smoke run

From the existing repository folder in PowerShell:

```powershell
git pull --ff-only origin main
$cpu = ".\.venv\Scripts\python.exe"
$xpu = ".\.venv-xpu\Scripts\python.exe"
& $cpu -m pip check
& $xpu -m pip check
& $cpu -m pytest -q
& $xpu -m pytest -q
& $xpu -m outrixlm.hardware report

& $cpu -m outrixlm.corpus --manifest data/corpus_examples/sources.json --seed outrix-corpus-starter --output data/processed/phase7-starter
& $cpu -m outrixlm.tokenizer train --dataset data/processed/phase7-starter --output tokenizer/artifacts/phase7-starter.json --vocab-size 4096 --max-bytes 1000000
& $cpu -m outrixlm.pretrain cache --dataset data/processed/phase7-starter --tokenizer tokenizer/artifacts/phase7-starter.json --output data/processed/phase7-starter-cache
& $cpu -m outrixlm.pretrain plan --dataset data/processed/phase7-starter --tokenizer tokenizer/artifacts/phase7-starter.json --token-cache data/processed/phase7-starter-cache --config configs/nano-corpus.yaml --profile configs/training/smoke.yaml
& $cpu -m outrixlm.train --dataset data/processed/phase7-starter --tokenizer tokenizer/artifacts/phase7-starter.json --token-cache data/processed/phase7-starter-cache --config configs/nano-corpus.yaml --profile configs/training/smoke.yaml --run-dir checkpoints/phase7-starter-cpu --device cpu --stop-after 2
& $cpu -m outrixlm.train --dataset data/processed/phase7-starter --tokenizer tokenizer/artifacts/phase7-starter.json --token-cache data/processed/phase7-starter-cache --config configs/nano-corpus.yaml --profile configs/training/smoke.yaml --run-dir checkpoints/phase7-starter-cpu --device cpu --resume
& $cpu -m outrixlm.inference evaluate --checkpoint checkpoints/phase7-starter-cpu/best.pt --tokenizer tokenizer/artifacts/phase7-starter.json --dataset data/processed/phase7-starter --device cpu --threads 8
```

These names are intentionally distinct from demo artifacts. If they exist,
choose a fresh suffix for a fresh run; use --resume only for an existing run
with the same identity. No environment recreation or PyTorch reinstall is
required if both environments are healthy. If RAM monitoring is missing:
`& $xpu -m pip install -r requirements-hardware.txt`.

## Real corpus: licensing, format, and preparation

The repository ships a tiny original CC0 fixture for tests, not a bulk external
dataset. Acquire diverse English prose and programming documentation/examples
with confirmed permission to train, retain all relevant license notices, and
do not ingest private messages, credentials, personal records, restricted
material, unlicensed scraped web pages or proprietary code. A repository's
source-code license is not necessarily the license of its documentation,
examples, third-party assets or data. Review each source separately. Supported
license labels are CC0-1.0, CC-BY-4.0, MIT, Apache-2.0, BSD-2-Clause,
BSD-3-Clause, 0BSD and Unlicense; allowlisting is **not** legal clearance.
Store attribution and any required notices/evidence alongside the local
source. The program checks metadata, not legal ownership or license compliance.

Each UTF-8 JSONL line is one independent document, e.g.
`{"text":"An original explanation of a programming concept."}`. Encode code
newlines as JSON escapes. .txt represents one document (not one large book or
repository). Split large documents into meaningful sections before ingestion;
a record above the raw 2 MB cap is rejected. The default quality cap is
65,536 characters; don't split near-identical related texts across sources.
The English check is a simple text/repetition heuristic, not a language model.
Language and category are source declarations. Review the output for personal
information, unsafe content, erroneous text, license contamination and related
document overlap; regex privacy filtering and normalized exact deduplication
do not guarantee removal of all such data. Related documents or differently
formatted code may still overlap semantically across splits.

Create the input directory and template once; copy your reviewed source
files into it before computing hashes. In PowerShell:

```powershell
New-Item -ItemType Directory -Force data/raw/phase7 | Out-Null
Copy-Item data/corpus_examples/sources.template.json data/raw/phase7/sources.json
# Place your reviewed real english.jsonl and programming.jsonl in data/raw/phase7 first.
(Get-FileHash data/raw/phase7/english.jsonl -Algorithm SHA256).Hash.ToLowerInvariant()
(Get-FileHash data/raw/phase7/programming.jsonl -Algorithm SHA256).Hash.ToLowerInvariant()
notepad data/raw/phase7/sources.json
```

Fill in the exact hashes, SPDX licenses, source URLs/revisions, attribution
and evidence. Set reviewed to true only after verifying those rights. Add more
source entries as needed (up to 64 per ingestion run). All inputs are explicitly
local; no downloads, scraping, credentials or network access are needed by the
ingestion tool. Treat data files and generated token streams as private local
artifacts, not as Git-tracked project code.

A reasonable first target is 100,000–1,000,000 **actual corpus tokens** after
deduplication, not repeated copies of short examples. Increase diversity and
size gradually. Prepare and inspect a dataset before committing a training budget:

```powershell
& $cpu -m outrixlm.corpus --manifest data/raw/phase7/sources.json --output data/processed/corpus-v1
Get-Content data/processed/corpus-v1/quality.json
& $cpu -m outrixlm.tokenizer train --dataset data/processed/corpus-v1 --output tokenizer/artifacts/corpus-v1.json --vocab-size 4096 --max-bytes 1000000 --min-frequency 2
& $cpu -m outrixlm.pretrain cache --dataset data/processed/corpus-v1 --tokenizer tokenizer/artifacts/corpus-v1.json --output data/processed/corpus-v1-cache
& $cpu -m outrixlm.pretrain plan --dataset data/processed/corpus-v1 --tokenizer tokenizer/artifacts/corpus-v1.json --token-cache data/processed/corpus-v1-cache --config configs/nano-corpus.yaml --profile configs/training/corpus-xpu.yaml
```

Tokenizer sampling is capped by --max-bytes and uses the interleaved prefix of
the training data, not a uniform random sample. Interleaving balances record
order, not byte count. Inspect actual vocabulary size; a small corpus may stop
well before 4096. Try 8192 and a 2 MB cap only after a diverse 4096-vocabulary
run fits comfortably. The inverted index consumes additional RAM proportional
to unique sampled chunks and their adjacent pairs. Keep the initial byte cap
low and monitor memory. Disk-backed ingestion, caching and batch loading do
not load the entire large corpus into RAM. Cache verification still streams
the files each start; it skips the slow re-encoding pass.

## Laptop training profiles (16 GB shared RAM)

| Model | Training profile | Microbatch | Sequence | Accumulation | Steps | Nominal targets |
|---|---|---:|---:|---:|---:|---:|
| nano-corpus | corpus-cpu | 1 | 64 | 4 | 1000 | 256,000 |
| nano-corpus | corpus-xpu | 1 | 128 | 8 | 1000 | 1,024,000 |
| mini-corpus | corpus-mini-xpu | 1 | 64 | 4 | 2000 | 512,000 |

Nano uses four layers, width 128 and max context 256 (~1.35M parameters at
4096 vocabulary); optional Mini uses six layers, width 192, context 256 and
8192 maximum desired vocabulary (~4.29M parameters). Actual model vocabulary
matches the trained tokenizer. These are modest starting configurations,
not measured capacity limits. FP32 is the baseline, use supported BF16 only
in a **new run** after verifying the backend. XPU profile uses nondeterministic
backend operations, so exact bitwise GPU resume is not promised. Same-device
CPU deterministic resume is tested.

The following starts a longer schedule but pauses at 25 steps for diagnostics.
Do not run simultaneous CPU and XPU jobs on shared RAM. Close memory-heavy
applications, check RAM, temperature and disk space; if the guard pauses,
close apps before resuming. The guard measures available system RAM, not
the ability of the driver to allocate every future tensor. Checkpoints contain
model and optimizer state; allow extra space for atomic temporary writes.
The sampled-target budget is not a count of unique data seen; training
samples with replacement. Validation monitors a bounded prefix, and test
evaluation is separate.

```powershell
$dataset = "data/processed/corpus-v1"
$tok = "tokenizer/artifacts/corpus-v1.json"
$cache = "data/processed/corpus-v1-cache"
$run = "checkpoints/corpus-v1-xpu"
& $xpu -m outrixlm.train --device xpu --dataset $dataset --tokenizer $tok --token-cache $cache --config configs/nano-corpus.yaml --profile configs/training/corpus-xpu.yaml --run-dir $run --stop-after 25
Get-Content "$run/metrics.jsonl" -Tail 4
& $xpu -m outrixlm.train --device xpu --dataset $dataset --tokenizer $tok --token-cache $cache --config configs/nano-corpus.yaml --profile configs/training/corpus-xpu.yaml --run-dir $run --resume
& $xpu -m outrixlm.inference evaluate --checkpoint "$run/best.pt" --tokenizer $tok --dataset $dataset --device xpu --threads 8
```

The first scheduled validation is step 50; best.pt may not yet exist at step
25. Use latest.pt for a smoke inference before the first validation. Resume
uses the original 1000-step schedule; do not change max_steps, device, profile,
data or tokenizer in a run. An independent CPU run (not an XPU resume):

```powershell
& $cpu -m outrixlm.train --device cpu --dataset $dataset --tokenizer $tok --token-cache $cache --config configs/nano-corpus.yaml --profile configs/training/corpus-cpu.yaml --run-dir checkpoints/corpus-v1-cpu --stop-after 25
& $cpu -m outrixlm.train --device cpu --dataset $dataset --tokenizer $tok --token-cache $cache --config configs/nano-corpus.yaml --profile configs/training/corpus-cpu.yaml --run-dir checkpoints/corpus-v1-cpu --resume
```

Do not compare perplexity from different tokenizers as if directly
equivalent. Examine results on the same held-out corpus, with the same
tokenizer and evaluation settings. A pretrained next-token model is not
yet an instruction-following or reliable factual chatbot. Larger reviewed
corpora, downstream instruction tuning and safety evaluation are still needed.

## Phase 7.1 update

The manual source template is still available for your own reviewed material. For the built-in pinned dataset downloader, automatic manifest creation and low-memory XPU profile, follow [Phase 7.1](phase7.1.md).
