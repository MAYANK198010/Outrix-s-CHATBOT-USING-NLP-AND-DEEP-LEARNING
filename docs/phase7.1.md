# Phase 7.1 — Automated corpus acquisition and low-memory XPU

Phase 7.1 removes the manual placeholder manifest problem. It adds an
opt-in, standard-library-only downloader for a small fixed registry of
reviewed sources, immutable raw JSONL output, license notices, SHA-256
fingerprints, file-grouped splits, and a separate Intel Arc training profile.

## Reviewed sources

The built-in registry records exact Git revisions, original source URLs,
attribution and the SHA-256 of each pinned LICENSE.md. Review date:
2026-12-26. Use `python -m outrixlm.acquire --list` for the complete pinned
provenance and license links.

| Source | Content | License / status |
|---|---|---|
| [Jane Austen, Pride and Prejudice (1813)](https://github.com/standardebooks/jane-austen_pride-and-prejudice/tree/91ffbebc833e7e4d06730afbb81a6024dc92e7cc) | Chapter prose only | Original text public domain; Standard Ebooks edition contributions CC0-1.0 |
| [Charles Dickens, A Christmas Carol (1843)](https://github.com/standardebooks/charles-dickens_a-christmas-carol/tree/c869b75c7c9c89bb5dcc26cfea1f819dd57709f2) | Chapter prose only | Original text public domain; Standard Ebooks edition contributions CC0-1.0 |
| [TheAlgorithms/Python](https://github.com/TheAlgorithms/Python/tree/9059f70e80e3be3c987b9e7c20d63f5053b0d440) | Selected educational Python algorithms | MIT; copyright and permission notice retained |

Standard Ebooks' [public domain policy](https://standardebooks.org/about/standard-ebooks-and-the-public-domain)
and the pinned repository notices describe the public-domain source text
and CC0 dedication of edition work. The code repository's pinned
[MIT notice](https://github.com/TheAlgorithms/Python/blob/9059f70e80e3be3c987b9e7c20d63f5053b0d440/LICENSE.md)
is automatically preserved. No images, cover art, front/back matter, tests,
ciphers, networking, finance folders or external links are ingested.
Programming files are selected only from sorts, searches, data_structures,
maths, strings, dynamic_programming and graphs, interleaved by topic.
Conflicting explicit SPDX labels are skipped; this is not an exhaustive
file-by-file licensing or content safety audit. Review actual source
content, copyright status in your jurisdiction, third-party notices and
privacy risks before training or redistribution. The two novels are
historical literary English, not a modern factual knowledge corpus.

No dataset text from third-party sources or model checkpoints is committed.
Raw and processed data stay in the existing ignored directories.

## PowerShell: exact local execution (existing environments)

Run each command separately from the repository root. No recreation of
virtual environments, PyTorch reinstall, or overwriting of the existing
Phase 7 starter artifacts is needed.

```powershell
git pull --ff-only origin main
$cpu = ".\.venv\Scripts\python.exe"
$xpu = ".\.venv-xpu\Scripts\python.exe"
& $cpu -m pip check
& $cpu -m pytest -q
& $xpu -m pytest -q

& $cpu -m outrixlm.acquire --list
```

After reviewing the registry and notices, acquire a modest first corpus:

```powershell
& $cpu -m outrixlm.acquire --output data/raw/phase71-acquired-v1 --max-bytes-per-category 500000 --accept-reviewed-sources
```

The acknowledgment is required; it does not certify legality, content
accuracy or remove the need for review. Network access to
codeload.github.com is required. The fixed HTTPS URLs pin the source
revisions; redirects are rejected. The download is streamed to a staging
directory (32 MiB compressed, 256 MiB aggregate declared expanded size,
20,000 files and 1 MiB per selected member). Files are read, not executed
or extracted to arbitrary paths. The exact archive SHA-256 is recorded,
and the included license file must match the reviewed SHA-256 before
publication. If the download fails, the staging directory is cleaned and
no partial output is published. Retry the same command; if the final
output already exists, choose another name instead.

The category cap measures **UTF-8 text bytes**, not download size or
token count. The CLI default is 1,000,000 bytes per category; 500,000
is recommended initially. The limit applies separately to English and
programming. Sources are traversed deterministically; a budget selects
a subset rather than a uniformly random sample. The longer Austen text
can use up to three quarters of the English budget, with remaining space
reserved for Dickens; code topics are interleaved. Actual source
availability and filtering may produce fewer bytes.

Generated files:

```text
data/raw/phase71-acquired-v1/
  austen-pride-prejudice.jsonl
  dickens-christmas-carol.jsonl
  algorithms-python.jsonl
  licenses/
  sources.json
  acquisition.json
```

No manual hashes or placeholder manifest fields need editing.

Inspect reports and prepare the new corpus:

```powershell
Get-Content data/raw/phase71-acquired-v1/acquisition.json
Get-Content data/raw/phase71-acquired-v1/sources.json

& $cpu -m outrixlm.corpus --manifest data/raw/phase71-acquired-v1/sources.json --output data/processed/phase71-v1

Get-Content data/processed/phase71-v1/quality.json

& $cpu -m outrixlm.tokenizer train --dataset data/processed/phase71-v1 --output tokenizer/artifacts/phase71-v1.json --vocab-size 4096 --max-bytes 1000000

& $cpu -m outrixlm.pretrain cache --dataset data/processed/phase71-v1 --tokenizer tokenizer/artifacts/phase71-v1.json --output data/processed/phase71-v1-cache

& $cpu -m outrixlm.pretrain plan --dataset data/processed/phase71-v1 --tokenizer tokenizer/artifacts/phase71-v1.json --token-cache data/processed/phase71-v1-cache --config configs/nano-corpus.yaml --profile configs/training/corpus-xpu-low-memory.yaml
```

The new manifest declares file-grouped splitting. All accepted chunks
from a given book chapter share a group ID and stay in the same split.
Python source files are separate records. Old manifests still use
content-hash splitting. Exact/normalized deduplication remains active,
but related algorithms or adjacent chapters can still share concepts;
the pipeline does not guarantee semantic isolation. Ratios are targets,
not exact quotas. The corpus copies and verifies the source license
notices, and retains provenance in each acquired record. Keep these
notices with raw/processed data and comply with upstream conditions.

## Train on the 16 GB Intel Arc laptop

Following the measured tight RAM margin at sequence length 128, the
new profile uses FP32, one microbatch, sequence length 64,
gradient accumulation 4, 4 CPU threads, 1 GiB available-system-RAM
guard, 1,000 steps, validation every 50 and checkpoints every 25.
This lowers per-microbatch activation requirements but cannot guarantee
driver/runtime memory reductions. Do not disable memory protection.
Close unnecessary applications before training and check available RAM.

Use a **new run directory**: the previous Phase 7 starter checkpoint
has a different training identity (dataset, tokenizer and profile).

```powershell
$dataset = "data/processed/phase71-v1"
$tok = "tokenizer/artifacts/phase71-v1.json"
$cache = "data/processed/phase71-v1-cache"
$run = "checkpoints/phase71-v1-xpu"

& $xpu -m outrixlm.hardware report

& $xpu -m outrixlm.train --device xpu --dataset $dataset --tokenizer $tok --token-cache $cache --config configs/nano-corpus.yaml --profile configs/training/corpus-xpu-low-memory.yaml --run-dir $run --stop-after 25

Get-Content "$run/metrics.jsonl" -Tail 5
```

If the 25-step test succeeds and the memory margin is comfortable,
resume the same plan, first to 50 steps (first validation):

```powershell
& $xpu -m outrixlm.train --device xpu --dataset $dataset --tokenizer $tok --token-cache $cache --config configs/nano-corpus.yaml --profile configs/training/corpus-xpu-low-memory.yaml --run-dir $run --resume --stop-after 50
```

Then continue to the planned 1,000 steps if suitable:

```powershell
& $xpu -m outrixlm.train --device xpu --dataset $dataset --tokenizer $tok --token-cache $cache --config configs/nano-corpus.yaml --profile configs/training/corpus-xpu-low-memory.yaml --run-dir $run --resume

& $cpu -m outrixlm.inference evaluate --checkpoint "$run/best.pt" --tokenizer $tok --dataset $dataset --device cpu --threads 4
```

Run the CPU inference evaluator in the CPU environment; checkpoint
inference does not require the same training device. If XPU training
pauses due to low memory, close other applications and use resume
with identical arguments; do not change the training identity.
Alternatively start a separate CPU run using `configs/training/corpus-cpu.yaml`
and a new run directory. The final run's nominal sampled budget is 256,000
targets; actual counts exclude padding. This is small-scale language-model
research, not a production chatbot or guarantee of factual accuracy.

## Verification

CI verifies the registry listing, mocked ZIP acquisition, license
and integrity failures, size/path safety, source grouping, topic
selection, backward compatibility and previous end-to-end training
tests without depending on external download uptime. Live acquisition
is a separate opt-in network operation. Test code uses only synthetic
fixtures. The full low-memory XPU run must be verified on the target laptop.

## Windows temporary directory locks

If a Windows scanner, indexer or another process briefly holds an output
directory open during the final rename, the ingestion/acquisition/token cache
publishers now retry the recognized Windows access/sharing/lock errors
(WinError 5, 32, 33) with bounded backoff (at most nine attempts, about
4.55 seconds of waiting). A permanent permission error is still reported;
existing output directories are never deliberately replaced. This is not
a reason to disable antivirus, use administrator rights, or delete trained
checkpoints.

If tests still fail under the system temporary directory, try a fresh
test-only temporary directory inside the ignored data/raw folder:

```powershell
$cpu = ".\.venv\Scripts\python.exe"
$xpu = ".\.venv-xpu\Scripts\python.exe"
$stamp = Get-Date -Format "yyyyMMdd-HHmmss-fff"
& $cpu -m pytest -q --basetemp "data/raw/pytest-cpu-$stamp"
& $xpu -m pytest -q --basetemp "data/raw/pytest-xpu-$stamp"
```

Use a fresh path for each pytest base temp: pytest may clear an existing
base temp directory. Do not point it to a dataset, cache or checkpoint.
