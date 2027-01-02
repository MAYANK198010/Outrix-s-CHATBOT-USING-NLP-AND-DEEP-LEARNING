# Phase 5 — Training OutrixLM

The decoder-only model learns next-token prediction from the Phase 2 dataset
and Phase 3 byte BPE tokenizer. Model vocabulary is automatically set to the
actual tokenizer size (405 for the demo). No hosted API, downloaded model, or
NPU training is required.

## Prepare and verify (Windows PowerShell)

Run from the existing repository root. **Do not recreate or upgrade your virtual
environments.** Use the interpreter corresponding to the installed PyTorch build
(`.venv` or your actual CPU venv name, and `.venv-xpu` for Intel Arc).

```powershell
git pull origin main
$cpu = ".\.venv\Scripts\python.exe"
$xpu = ".\.venv-xpu\Scripts\python.exe"
& $cpu -m pip install -r requirements-hardware.txt
& $xpu -m pip install -r requirements-hardware.txt
& $cpu -m pip check
& $xpu -m pip check
& $cpu -m pytest -q
& $xpu -m pytest -q
```

If the demo dataset and tokenizer do not yet exist, prepare them once:
```powershell
if (!(Test-Path data/processed/demo/manifest.json)) {
    & $cpu -m outrixlm.dataset --manifest data/examples/sources.json --output data/processed/demo
}
if (!(Test-Path tokenizer/artifacts/demo.json)) {
    & $cpu -m outrixlm.tokenizer train --dataset data/processed/demo --output tokenizer/artifacts/demo.json --vocab-size 4096
}
```

## First real optimizer steps (CPU)

```powershell
& $cpu -m outrixlm.train --device cpu --dataset data/processed/demo --tokenizer tokenizer/artifacts/demo.json --profile configs/training/smoke.yaml --run-dir checkpoints/demo-smoke --stop-after 2
& $cpu -m outrixlm.train --device cpu --dataset data/processed/demo --tokenizer tokenizer/artifacts/demo.json --profile configs/training/smoke.yaml --run-dir checkpoints/demo-smoke --resume
```

The six-step smoke run trains weights, pauses at step 2, and resumes to step 6.
Use a fresh run directory when repeating it. Inspect its metrics and checkpoints:

```powershell
Get-ChildItem checkpoints/demo-smoke
Get-Content checkpoints/demo-smoke/metrics.jsonl -Tail 8
```

## Intel Arc XPU (separate environment)

Update and verify the driver using [hardware instructions](../docs/hardware.md).
The Intel Core Ultra 5 125H laptop has 16 GB of **shared system RAM**; close
unneeded apps, and run only one trainer at a time. The Phase 4.1 GPU compute
probe is not proof that every AMP or training operation works.

```powershell
& $xpu -m outrixlm.hardware report
& $xpu -m outrixlm.train --device xpu --dataset data/processed/demo --tokenizer tokenizer/artifacts/demo.json --profile configs/training/xpu.yaml --run-dir checkpoints/demo-xpu --stop-after 6
& $xpu -m outrixlm.train --device xpu --dataset data/processed/demo --tokenizer tokenizer/artifacts/demo.json --profile configs/training/xpu.yaml --run-dir checkpoints/demo-xpu --resume
```

The XPU profile plans 100 updates and starts with 6. The second command finishes
the remaining updates. For CPU-only real training, use the CPU profile and a
new run directory. CUDA users can choose `--device cuda --profile configs/training/cuda.yaml`
from an environment with CUDA PyTorch.

`--device auto` probes CUDA, XPU, then CPU. `--fallback` permits explicit
unavailable CUDA/XPU requests to fall back to CPU at startup. It does not
silently change device or precision during a training run. If an accelerator
fails later, the last complete checkpoint is retained. Resume on the same
backend; starting a new CPU run is supported, cross-backend exact resume is not.

## Laptop profiles

| Profile | Microbatch | Sequence | Accumulation | Max updates | Precision |
| --- | ---: | ---: | ---: | ---: | --- |
| smoke | 1 | 32 | 2 | 6 | FP32 |
| cpu | 1 | 64 | 4 | 100 | FP32 |
| xpu | 1 | 128 | 8 | 100 | FP32 |
| cuda | 2 | 128 | 4 | 100 | FP32 |

The CPU and XPU profiles use 8 CPU threads and a 512 MiB free-system-memory
guard. The smoke profile uses 2 threads and disables the guard for CI.
Actual GPU allocations and driver overhead may be much larger than parameter
memory. Prefer FP32 first; increase sequence length or microbatch only after
monitoring. Copy a profile to customize it **before** starting a new run.
Model context must be at least the configured sequence length.

`--precision bf16` enables autocast on supported CPU/CUDA/XPU backends. On Windows, CPU BF16 first runs an isolated small Transformer forward/backward probe; if native kernels fail (including illegal-instruction faults) or the probe times out, the command reports that FP32 is required. This guards the tested shapes, not every possible kernel or model size. FP32 and accelerator precision selection are unchanged.
`--precision fp16` enables autocast and gradient scaling on compatible
CUDA/XPU only. CPU FP16 is rejected. Availability is checked where PyTorch
exposes it; unsupported operations or non-finite gradients stop the run rather
than silently changing precision. Actual mixed-precision support depends on
the driver, PyTorch build and operators. The default profiles are FP32.
A precision override must also be supplied when resuming that run.

## Data and optimization

- Verify train and validation JSONL hashes and document counts against the
  Phase 2 manifest. The test split is never opened.
- Encode one document at a time, add BOS/EOS, and write little-endian 16-bit
  token IDs to temporary files (2 bytes per token). Only one document and the
  current batch need to be in memory; no corpus-wide tensor or worker processes.
  Files are packed across document boundaries, so the model can attend across
  those boundaries; BOS/EOS delimit documents. The token cache is rebuilt on
  resume and deleted on clean exit. Ensure disk space for both streams.
- Read adjacent fixed-length blocks with one shared boundary token. Pad the
  last block; ignore padded targets in cross-entropy. Sample training blocks
  uniformly with replacement using a dedicated seeded CPU generator. A step
  is not an epoch. Validation uses the first configured number of batches
  in deterministic order, no sampling or dropout.
- Use AdamW (FP32 parameters), linear warmup and cosine decay to 10% of peak
  learning rate by default. The optimizer clock advances once per completed
  accumulated update. Scale each microbatch loss by its valid token count;
  clip global gradient norm after accumulation and AMP unscale.
- Log train loss, learning rate, pre-clipping gradient norm, validation loss,
  token-weighted perplexity (exp(loss)), actual target tokens, cumulative
  throughput and ETA (including validation/checkpoint overhead), RSS and
  available RAM; accelerator allocated/reserved/peak bytes where supported.
  Validation is capped by eval_batches; perplexity is null on numerical
  overflow. Low memory stops at an update boundary with a saved checkpoint
  and exit code 2. This is a guard, not an out-of-memory guarantee.

## Checkpoints and resume

Each run has `latest.pt`, `best.pt` (once validation runs), and
`metrics.jsonl`. Checkpoints are atomically replaced, not appended, to bound
storage. They hold the model, AdamW state, AMP scaler, completed step,
best validation loss, token counter, full profile and model config,
dataset/tokenizer identity, backend/PyTorch version, and Python, Torch,
accelerator and sampler RNG states. The scheduler is a deterministic function
of the stored step and unchanged profile. No partial accumulated update is
saved. Loads use weights-only mode.

Resume using the same run directory, dataset, tokenizer, model config, profile,
precision, backend and PyTorch version. Use `--stop-after N` to pause at an
absolute optimizer step while retaining the planned schedule; do not edit
max_steps to extend an existing run. Deterministic CPU resume is tested
bit-for-bit with dropout enabled. GPU profiles restore RNG state but may use
nondeterministic kernels; set deterministic: true before a new run to request
strict deterministic algorithms (unsupported kernels will error).
Exact numerical reproducibility is not promised across devices, OS,
CPU models or PyTorch releases. After a crash, log steps beyond the saved
checkpoint may repeat; a resume event marks the restart. Ctrl+C leaves the
last saved checkpoint; resume may repeat work since that point.

The synthetic demo is repetitive (91 training, 5 validation, 4 test records).
It verifies the pipeline only. For meaningful language learning, prepare a
larger reviewed/licensed corpus, train its tokenizer on the training split
only, and use a fresh run directory. Do not publish private raw data,
token streams or checkpoints; model weights may memorize training material.
Phase 6 implements [trained-weight inference and model evaluation](../inference/README.md).
