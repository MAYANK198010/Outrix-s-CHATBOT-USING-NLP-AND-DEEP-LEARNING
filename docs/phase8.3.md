# Phase 8.3 — Nano v2 model and corpus scaling

Nano v1 (1,350,400 parameters, 4,096-token vocabulary) remains usable and unchanged. Its pretraining held-out loss was 3.8891, perplexity 48.87, and next-token accuracy 40.14%. Its instruction-tuned checkpoint improved validation loss but still produced incoherent responses. This phase prioritizes more representative licensed pretraining, model capacity, and reproducible evaluation, not deployment.

## Design and limits

| Candidate | Layers | Hidden size | Heads | Context | Parameters at target vocab 8,192 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nano v2 | 6 | 256 | 8 | 256 | 6,901,760 |
| Nano v2 large (optional) | 8 | 256 | 8 | 512 | ~8.55M |

The actual model vocabulary matches the trained tokenizer rather than the target config value. These are fresh models, **not** weight-compatible with Nano v1; never resume the old checkpoint in a new architecture. Start with the smaller candidate. Large is an option for benchmarking only, not a guarantee that it fits 16 GB shared RAM.

- The opt-in `nano-v2` acquisition registry adds pinned CC0 Standard Ebooks editions of public-domain English books and a reviewed MIT-licensed educational Python source collection. The existing `starter` collection remains the default. Inspect the registry and notices before accepting. Downloads are bounded, revision-pinned, and license-evidence/hash checked. Full-source metadata and acquisition statistics remain local. The English corpus is historical literature, not modern conversation; source eligibility is not individual human review or a full content-safety guarantee. Chapter/file groups prevent exact group leakage; chapters from the same book can appear in different splits. Privacy filtering and exact deduplication remain heuristic. The corpus is not a comprehensive programming or factual knowledge dataset.
- The target vocabulary is 8,192; train on up to 2,000,000 UTF-8 bytes, using alternating English/programming documents from the verified train split. This is document alternation, not equal byte or token counts. The existing BPE algorithm, train-only vocabulary, and byte fallback remain. The disk-backed token cache bounds host-memory use.
- Aim for a larger corpus and 10.24M nominal sampled next-token targets in a 20,000-step run (512 per optimizer update). This is **token exposure**, not 10.24M unique tokens. Sampling with replacement, document boundaries and early stopping can reduce actual exposure. Inspect the plan for measured corpus size and nominal passes; the longer-term corpus target of 5–20M unique training-token positions may require more reviewed sources.
- CPU default: FP32, 4 threads, batch 1, sequence 128, accumulation 4; XPU: FP32, batch 1, sequence 64, accumulation 8, recompute transformer blocks in backward to reduce saved activations. Activation checkpointing trades compute for memory and preserves dropout RNG in the checkpoint implementation. The XPU profile is not bitwise deterministic. The different microbatch shapes make benchmark results practical profile comparisons, not identical-work hardware comparisons.
- Both profiles retain the 1 GiB available physical-memory guard. Shared GPU/driver allocations can exceed tensor allocator statistics. Start with around 5 GiB or more free system RAM if possible; even that does not ensure success. Sampled process RSS and available RAM are not continuous peaks. If a run pauses, free memory, then resume with the exact same device/profile; do not bypass the guard or overwrite a checkpoint.
- Validation samples up to 8,192 target positions spread deterministically across validation blocks, no test access. Early stopping uses 12 consecutive evaluation events without a validation-loss improvement greater than 0.001 relative to its reference; numeric best checkpoint selection is separate. Reference and patience survive resume; an early-stopped run remains stopped. Existing profiles omit all new options and preserve old checkpoint identity.
- Local benchmark runs real optimizer updates on synthetic token IDs with the selected profile; no checkpoint writes. It estimates speed, not model quality. Use measured throughput only as an estimate; training time also includes data access, validation, and checkpointing.
- No new dependencies. Existing CPU and XPU environments are kept separate.

## 1. Pull and test (PowerShell from repository root)

```powershell
git pull --ff-only origin main
$cpu = ".\.venv\Scripts\python.exe"
$xpu = ".\.venv-xpu\Scripts\python.exe"
& $cpu -m pip check
& $cpu -m pytest -q
& $xpu -m pytest -q
```

## 2. Acquire, audit and tokenize the expanded corpus

Use new artifact paths. If a command has already completed, reuse its output; the pipeline intentionally refuses to overwrite an existing directory or tokenizer.

```powershell
$raw = "data/raw/phase83-nano-v2"
$dataset = "data/processed/phase83-nano-v2"
$tok = "tokenizer/artifacts/phase83-nano-v2.json"
$cache = "data/processed/phase83-nano-v2-cache"
$run = "checkpoints/phase83-nano-v2-cpu"

& $cpu -m outrixlm.acquire --collection nano-v2 --list
& $cpu -m outrixlm.acquire --collection nano-v2 --output $raw --accept-reviewed-sources
& $cpu -m outrixlm.corpus --manifest "$raw/sources.json" --output $dataset --seed outrix-nano-v2
& $cpu -m outrixlm.tokenizer train --dataset $dataset --output $tok --vocab-size 8192 --max-bytes 2000000 --balanced
& $cpu -m outrixlm.pretrain cache --dataset $dataset --tokenizer $tok --output $cache
& $cpu -m outrixlm.pretrain plan --dataset $dataset --tokenizer $tok --token-cache $cache --config configs/nano-v2.yaml --profile configs/training/nano-v2-cpu.yaml
```

Review the printed quality report, actual vocabulary and cache/plan token counts before training. This may take several minutes and requires network access for the acquisition step. Do not share private datasets or trained weights in Git; generated artifacts stay ignored.

## 3. Benchmark, then begin a fresh CPU pilot

```powershell
& $cpu -m outrixlm.scale --config configs/nano-v2.yaml --profile configs/training/nano-v2-cpu.yaml --tokenizer $tok --device cpu --steps 5 --warmup 2
```

Optional: close memory-heavy programs and benchmark the independent XPU profile. Do not start GPU training if the benchmark fails or reports low memory.

```powershell
& $xpu -m outrixlm.scale --config configs/nano-v2.yaml --profile configs/training/nano-v2-xpu.yaml --tokenizer $tok --device xpu --steps 5 --warmup 2
```

If CPU completes and has sufficient RAM headroom, start the first 250 updates and inspect the log. It is a new run, not a continuation of Phase 7.1 or 8.

```powershell
& $cpu -m outrixlm.train --device cpu --dataset $dataset --tokenizer $tok --token-cache $cache --config configs/nano-v2.yaml --profile configs/training/nano-v2-cpu.yaml --run-dir $run --stop-after 250
Get-Content "$run/metrics.jsonl" -Tail 6
```

Only if the pilot is stable, resume to step 1,000 and inspect validation and memory again:

```powershell
& $cpu -m outrixlm.train --device cpu --dataset $dataset --tokenizer $tok --token-cache $cache --config configs/nano-v2.yaml --profile configs/training/nano-v2-cpu.yaml --run-dir $run --resume --stop-after 1000
```

When ready to finish the planned schedule, use the same command with `--resume` and no `--stop-after`. For XPU training instead, use `$xpu`, `--device xpu`, `configs/training/nano-v2-xpu.yaml` and a **new** run directory, never a CPU checkpoint. Device or profile changes invalidate exact resume. Early stopping may finish before 20,000 steps.

## 4. Evaluation and later instruction preparation

After selecting the base checkpoint on validation, use the held-out test and inspect raw generations:

```powershell
& $cpu -m outrixlm.inference evaluate --checkpoint "$run/best.pt" --tokenizer $tok --dataset $dataset --device cpu --threads 4
& $cpu -m outrixlm.inference generate --checkpoint "$run/best.pt" --tokenizer $tok --device cpu --threads 4 --prompt "A Python function" --temperature 0.7 --max-new-tokens 64 --seed 42
```

Do not compare perplexity or next-token accuracy directly across different data/tokenizers or pretraining vs. masked SFT objectives. Use a common evaluation protocol and semantic checks for future comparisons.

Generate an optional original synthetic instruction practice set, with exact calculated answers and 12 arithmetic/Python-expression template families. These original generated examples are dedicated under CC0-1.0. Default 6,000 examples are split 5,000/500/500 with disjoint numeric input groups, but share task templates. Combined with the original CC0 starter, the default is 6,092 examples (5,068/512/512). This is **not** 6,000 diverse human-reviewed prompts; it may overfit templates and does not establish general reasoning, safety or chatbot quality. Review the generated examples and supplement with diverse reviewed examples before relying on them.

```powershell
$practiceRaw = "data/raw/phase83-practice-v2"
$practice = "data/processed/phase83-instructions-v2"
& $cpu -m outrixlm.instruction_scale --output $practiceRaw --starter-manifest data/instruction_examples/sources.json --accept-synthetic
& $cpu -m outrixlm.sft prepare --manifest "$practiceRaw/sources.json" --output $practice
```

**Do not fine-tune until the new base has completed training and has been evaluated.** Then start an independent experiment using the new tokenizer, new base and fresh optimizer. The new CPU SFT profile uses assistant-only loss and early stopping.

```powershell
$sftRun = "checkpoints/phase83-nano-v2-sft-cpu"
& $cpu -m outrixlm.sft train --base-checkpoint "$run/best.pt" --dataset $practice --tokenizer $tok --profile configs/training/nano-v2-sft-cpu.yaml --device cpu --run-dir $sftRun --stop-after 50
& $cpu -m outrixlm.sft compare --base-checkpoint "$run/best.pt" --checkpoint "$sftRun/best.pt" --dataset $practice --tokenizer $tok --threads 4
```

Full training, accelerator performance, quality improvement, instruction diversity and deployment readiness require actual experiments; automated CPU tests alone do not establish those outcomes.
