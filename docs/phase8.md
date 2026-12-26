# Phase 8 — single-turn supervised instruction fine-tuning

Phase 7.1 produced a 1,350,400-parameter Nano checkpoint trained for 1,000 steps on licensed English and Python text. Its baseline held-out next-token loss/perplexity were 3.8891/48.87; the user observed incoherent completions. SFT is an educational experiment in instruction format and response behavior, not a substitute for more pretraining, and is not a production chatbot or a comprehensive safety system.

## Design

- Use the existing byte BPE tokenizer (4,096 tokens in Nano v1), model architecture and trusted local `best.pt` checkpoint. No new vocabulary or external model is downloaded.
- Use a consistent single-turn template: BOS + `User: {user}\nOutrixLM: ` + answer + EOS. Encode prompt and answer separately to avoid a BPE merge crossing the label boundary. Only answer tokens (including EOS) are next-token targets; prompt and padding targets use the existing -100 ignore index. Right padding cannot affect earlier causal positions. No packing across unrelated conversations and no silent truncation of training examples.
- New run only: load base weights with the existing bounded, weights-only inference loader, then enable gradients and initialize a fresh AdamW optimizer, sampler, warmup/cosine schedule and step counter. Checkpoints include the base SHA-256/step, instruction objective/template, prepared manifest digest, exact tokenizer hash, profile and runtime provenance. Resume uses `latest.pt` from the SFT directory and requires the same base, dataset, tokenizer, profile, device and PyTorch build. CPU exact resume is tested; accelerators are not promised bitwise determinism.
- Stream local reviewed JSONL sources into atomic, immutable splits; explicitly group related examples so groups cannot cross splits. Reject exact normalized prompt conflicts/leakage, duplicate identical examples, reserved role markers and heuristic privacy matches. Preserve source license metadata and SHA-256. Overlength examples are skipped and reported, not clipped; a split with no usable examples fails. This is not semantic near-duplicate detection, full PII removal, license verification or a content moderation system.
- Write fixed-size uint16 records to temporary local storage for bounded-memory batches. Training never reads the test split; validation and evaluation are weighted by **supervised answer targets**, not prompt/padding. The training metrics `tokens_seen`, throughput and perplexity count assistant targets, including EOS. Memory monitoring, clipping, checkpointing and precision support reuse Phase 5.
- `inference respond` and `inference chat` use the trained template. SFT chat is **single-turn**, with no carried history: the starter data does not teach multi-turn dialogue. Response length is capped by the trained window. Raw `generate` remains available, but does not apply the instruction template. `inference evaluate` on an SFT checkpoint verifies its instruction manifest and scores its full test split's fitting examples; it is not comparable numerically to unmasked pretraining perplexity.

## 1. Update and verify your existing Windows checkout

Do not recreate environments or change the tokenizer. The commands below assume the Phase 7.1 paths from the successful run. From the repository root:

```powershell
git pull --ff-only origin main
$cpu = ".\.venv\Scripts\python.exe"
$xpu = ".\.venv-xpu\Scripts\python.exe"
& $cpu -m pip check
& $cpu -m pytest -q
& $xpu -m pytest -q
```

No new package dependencies. The existing hardware requirements (psutil) must be installed for the RAM guard. CPU is the recommended first run on the Core Ultra 5 125H/16 GB laptop: the starter is small and the user's measured CPU inference was faster. The optional XPU profile is FP32 with smaller accumulation; keep the 1 GiB memory guard and close background apps before training. Never switch devices or modify a profile when resuming.

## 2. Prepare instruction dataset

```powershell
$base = "checkpoints/phase71-v1-xpu/best.pt"
$tok = "tokenizer/artifacts/phase71-v1.json"
$data = "data/processed/phase8-instructions-v1"
$run = "checkpoints/phase8-nano-v1-cpu"
& $cpu -m outrixlm.sft prepare --manifest data/instruction_examples/sources.json --output $data
Get-Content "$data/manifest.json"
```

Expected starter: 92 original CC0 English examples, 68 train / 12 validation / 12 test, with disjoint topic groups. This deliberately small dataset is a smoke/learning corpus, not a general-purpose instruction dataset. Preserve it for repeatable experimentation. If preparation already succeeded, reuse the existing directory; don't run prepare over it.

For custom corpora, use reviewed, licensed local JSONL files and a source manifest following `data/instruction_examples/sources.json`. Each record needs `split`, `group`, `user`, `assistant`; each source needs a SHA-256, license allowlist value, origin, attribution, evidence and `reviewed: true`. Human review is essential; the flag does not automatically verify rights. Use semantically grouped split assignment, not near-identical paraphrases across splits. New source/dataset versions require new directories and SFT runs.

## 3. Start fine-tuning on CPU, then resume

The CPU profile plans 300 updates: batch 1, four microbatches per update, sequence length 128 (base context 256), FP32, LR 0.0003, seed 42, 4 threads, validation and checkpoints every 25 steps. Short starter only; best validation checkpoint is selected, and overfitting is possible.

```powershell
& $cpu -m outrixlm.sft train --base-checkpoint $base --dataset $data --tokenizer $tok --profile configs/training/sft-cpu.yaml --device cpu --run-dir $run --stop-after 25
Get-Content "$run/metrics.jsonl" -Tail 6
& $cpu -m outrixlm.sft train --base-checkpoint $base --dataset $data --tokenizer $tok --profile configs/training/sft-cpu.yaml --device cpu --run-dir $run --resume
Get-Content "$run/metrics.jsonl" -Tail 6
```

If a low-memory pause occurs, close other applications and use the same resume command. `--stop-after` is the absolute SFT step, not the number of additional steps. The original base checkpoint is read-only, and new weights/optimizer state are saved to the new SFT run directory. Keep `latest.pt`, `best.pt`, and `metrics.jsonl`. A completed run cannot be extended by changing its max-step profile; plan a new run.

Optional independent XPU experiment (do not resume a CPU run here):

```powershell
$xrun = "checkpoints/phase8-nano-v1-xpu"
& $xpu -m outrixlm.sft train --base-checkpoint $base --dataset $data --tokenizer $tok --profile configs/training/sft-xpu.yaml --device xpu --run-dir $xrun --stop-after 25
& $xpu -m outrixlm.sft train --base-checkpoint $base --dataset $data --tokenizer $tok --profile configs/training/sft-xpu.yaml --device xpu --run-dir $xrun --resume
```

The XPU profile differs in gradient accumulation and determinism, so it is not a controlled hardware-speed comparison. CUDA is also accepted with a compatible local PyTorch runtime; actual accelerator execution is user-hardware dependent.

## 4. Compare exact validation targets, then inspect responses

```powershell
$tuned = "$run/best.pt"
& $cpu -m outrixlm.sft compare --base-checkpoint $base --checkpoint $tuned --dataset $data --tokenizer $tok --threads 4
& $cpu -m outrixlm.inference respond --checkpoint $tuned --tokenizer $tok --device cpu --threads 4 --prompt "Hello!" --max-new-tokens 48 --temperature 0.3
& $cpu -m outrixlm.inference respond --checkpoint $tuned --tokenizer $tok --device cpu --threads 4 --prompt "What is recursion?" --max-new-tokens 48 --temperature 0.3
& $cpu -m outrixlm.inference chat --checkpoint $tuned --tokenizer $tok --device cpu --threads 4 --max-new-tokens 48 --temperature 0.3
```

Compare reports before/after on the same validation assistant tokens, negative loss change means improvement. The second prompt is held out from training; inspect semantic correctness, don't rely on loss alone. Exit chat with `/exit`. After choosing a checkpoint using validation, run the final held-out instruction test **once**, not repeatedly to select hyperparameters:

```powershell
& $cpu -m outrixlm.inference evaluate --checkpoint $tuned --tokenizer $tok --dataset $data --device cpu --threads 4
```

This reports masked loss, perplexity and next-token accuracy; none is question-answer accuracy. The model remains experimental. Treat generated code as untrusted and don't execute code or actions automatically.

## 5. Next improvements (not implemented by this phase)

The starter demonstrates the SFT pipeline, not high-quality general conversation. Expand vetted instruction examples and licensed pretraining sources, benchmark a larger 5–10M parameter candidate against RAM, train with higher token exposure, and fine-tune again. Keep every experiment independent. Multi-turn formatting, safety evaluation, larger-model pretraining and production deployment require separate work.
