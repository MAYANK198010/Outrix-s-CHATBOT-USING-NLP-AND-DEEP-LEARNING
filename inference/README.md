# Phase 6 — Trained model inference and evaluation

Use your own Phase 5 `best.pt` or `latest.pt` with the exact tokenizer used
during training. No API key, network request, pretrained external model,
new dependency, retraining or virtual environment recreation is required.
`main.py` remains the Phase 4 architecture smoke test; use the new inference CLI
to load real trained weights.

## Windows PowerShell

From your existing repository root (do not delete or recreate environments):

```powershell
git pull origin main
$cpu = ".\.venv\Scripts\python.exe"
$xpu = ".\.venv-xpu\Scripts\python.exe"
& $cpu -c "import torch; print(torch.__version__)"
& $xpu -c "import torch; print(torch.__version__); print(torch.xpu.is_available())"
& $cpu -m pip check
& $xpu -m pip check
& $cpu -m pytest -q
& $xpu -m pytest -q
```

Use the same trained XPU checkpoint on both CPU and XPU. Explicit interpreter
paths work regardless of the activated shell environment. Set both variables
to your existing files; for the six-step CPU run use
`checkpoints/demo-smoke/best.pt` instead, if desired.

```powershell
$ckpt = "checkpoints/demo-xpu/best.pt"
$tok = "tokenizer/artifacts/demo.json"
$data = "data/processed/demo"

Get-Item $ckpt, $tok
```

### Generate text (CPU and XPU)

```powershell
& $cpu -m outrixlm.inference generate --checkpoint $ckpt --tokenizer $tok --device cpu --prompt "A Python function" --max-new-tokens 48 --temperature 0.8 --top-k 40 --top-p 0.95 --repetition-penalty 1.1 --seed 42

& $xpu -m outrixlm.inference generate --checkpoint $ckpt --tokenizer $tok --device xpu --prompt "A Python function" --max-new-tokens 48 --temperature 0.8 --top-k 40 --top-p 0.95 --repetition-penalty 1.1 --seed 42
```

The JSON result contains **continuation only**, generated token IDs, actual
device, checkpoint and tokenizer hashes, stop reason, prompt size/truncation,
time to first token and generation throughput. Use `--temperature 0` for
greedy decoding. See CLI help:

```powershell
& $cpu -m outrixlm.inference generate --help
```

### Interactive terminal demo

```powershell
& $xpu -m outrixlm.inference chat --checkpoint $ckpt --tokenizer $tok --device xpu --max-new-tokens 64
```

Use `/reset` to clear in-memory context and reset the sampling seed,
`/exit` or Ctrl+C to exit. History is not saved, and generated control
characters are escaped rather than executed by the terminal. This is a
base-model text completion demo, not an instruction-tuned assistant.
Outputs may be repetitive, meaningless, misleading or include replacement
characters due to incomplete byte sequences. Do not rely on its answers.
If console encoding is an issue, set `$env:PYTHONUTF8 = "1"` before launching.

### Held-out test evaluation

```powershell
& $cpu -m outrixlm.inference evaluate --checkpoint $ckpt --tokenizer $tok --dataset $data --device cpu --batch-size 1

& $xpu -m outrixlm.inference evaluate --checkpoint $ckpt --tokenizer $tok --dataset $data --device xpu --batch-size 1
```

The engine verifies the train/validation file hashes and document counts
against the checkpoint's saved provenance and the prepared dataset manifest.
It verifies the test file hash and count against that manifest. Phase 2
deduplicates documents before splitting; keep the original reviewed manifest
and held-out test file. Phase 5 did not record the original test hash in the
checkpoint, so this cannot independently prove that a changed test manifest
is truly unseen. Do not edit or tune on the test split.

Evaluation packs the test split into temporary 16-bit token files, reads
only one batch at a time and deletes the temporary files afterward. Every
valid next-token target is evaluated once; padding is ignored. The score is
token-weighted cross entropy, perplexity (exp(loss); null on overflow) and
next-token accuracy (fraction of correct token predictions), **not** factual
answer accuracy. Sequence length defaults to the checkpoint's training
sequence length; use the same length, batch size and checkpoint when comparing
devices. Results contain document count, token count, elapsed time, and
evaluation throughput. Test evaluation never updates or saves weights.

### Comparable CPU / XPU generation benchmarks

```powershell
$prompt = "A Python function accepts arguments and returns a result."

& $cpu -m outrixlm.inference benchmark --checkpoint $ckpt --tokenizer $tok --device cpu --prompt $prompt --max-new-tokens 32 --temperature 0 --threads 8 --warmup 1 --repeats 3

& $xpu -m outrixlm.inference benchmark --checkpoint $ckpt --tokenizer $tok --device xpu --prompt $prompt --max-new-tokens 32 --temperature 0 --threads 8 --warmup 1 --repeats 3
```

Run sequentially, using the same prompt, settings and checkpoint hash. Warmup
runs are excluded. EOS is suppressed in benchmark mode to produce exactly
32 tokens per repeat. Reported throughput includes model forward passes,
CPU sampling, transfer/synchronization and generation bookkeeping, but
excludes checkpoint loading and initial prompt tokenization. Median time to
first token includes the first forward pass and sampling; median request time
includes full generation. System RSS and available RAM are sampled before
and after, and accelerator allocator counters are reported where supported.
These are not whole-driver memory measurements or guarantees of peak system
RAM. CPU can be faster for short prompts on a tiny model; measure rather
than assume GPU acceleration.

## Sampling and context

| Option | Default | Meaning |
| --- | ---: | --- |
| max-new-tokens | 64 | Token budget, 1–2048 |
| temperature | 0.8 | 0 is greedy; positive values control randomness |
| top-k | 40 | Keep k highest logits; 0 disables |
| top-p | 0.95 | Keep smallest probability mass covering p; 1 disables |
| repetition-penalty | 1.1 | Sign-aware penalty on previously seen token IDs; 1 disables |
| repetition-window | 64 | Consider recent token IDs; 0 disables |
| seed | 42 | Private CPU sampling RNG |

Apply repetition penalty, mask PAD/BOS/UNK, then temperature, top-k and
top-p. Greedy ignores top-k/top-p. EOS stops normal generation; benchmark
suppresses it. Sampling is local CPU-based (including XPU/CUDA) to avoid
backend-specific multinomial support issues. A fixed seed is repeatable on
the same environment, not necessarily across backends. Each step uses only
the last model context window (256 tokens for Nano); no KV cache yet.
Prompt size is limited to 64 KiB. Chat keeps a bounded recent token history.

## Security, model compatibility and laptop memory

- Only load **trusted local** Phase 5 checkpoints. The loader explicitly uses
  `torch.load(..., map_location="cpu", weights_only=True)` and never retries
  with unsafe pickle. Weights-only loading reduces arbitrary code execution
  risk but cannot guarantee safety from malicious files, parser bugs or
  resource exhaustion. Hashes establish file identity, not authenticity.
- Require version 1, a completed optimizer update, matching tokenizer SHA-256
  and vocabulary, valid architecture, exactly matching finite FP32 tensor
  shapes/keys, and consistent tied weights. The saved training architecture
  is authoritative. The original device and Torch build need not match
  for inference (unlike exact training resume).
- Checkpoint files are capped at 2 GiB, tokenizers at 16 MiB, and models at
  150 million estimated parameters and 4096 context tokens. These are
  rejection limits, not assurances that a particular model fits in RAM.
  Optimizer/scaler/RNG state is not restored and is discarded before
  constructing the inference model. Loading full training files still
  temporarily requires CPU memory for their stored tensors.
- FP32 is the inference default and only precision in this phase.
  Model weights are frozen, evaluation mode disables dropout, and inference
  mode disables gradient tracking. No checkpoint or dataset is overwritten.
- For 16 GB shared RAM, use Nano, batch size 1, small context and 32–64
  generated tokens. Evaluation logits have a conservative size limit.
  Avoid concurrent training/inference; only use a larger model after measuring
  available memory. `--device auto` uses the existing compute probe;
  `--fallback` permits CPU fallback at selection only, not mid-generation.
- CPU CI exercises generation, evaluation, chat and benchmark. The optional
  XPU/CUDA tests load a CPU-trained fixture onto the selected accelerator;
  real-hardware results depend on the installed driver and PyTorch wheel.

The demonstration corpus (91 train, 5 validation, 4 test documents) is for
pipeline verification only. Large-scale training, instruction tuning,
quantization and a richer assistant interface are later phases.
