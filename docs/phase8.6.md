# Phase 8.6 — Learning capacity and intelligence

## Why diagnose instead of continuing blindly?

A lower next-token loss does not necessarily improve complete generated answers.
Phase 8.5's reported 800-step run reached roughly 3.26 validation loss, but its
small generated-answer development score was still weak. Investigate the
training objective, the ability to learn a tiny known mapping, and hardware
capacity separately before spending more time or changing the architecture.

The new diagnostics use the existing secure checkpoint loader and exact byte
BPE. No command replaces the base or tuned weights, environments, or data.
Reports require new filenames. Keep runs sequential on the 16 GB shared-RAM
Core Ultra 5 125H/Arc laptop. CPU FP32 is the default for the learning probes;
model-size measurements support CPU, XPU, CUDA, or automatic device selection.
The 1 GiB available-RAM pause threshold is a guard, not a guarantee against an
allocation failure. Close unused applications before running experiments.

## 1. Setup and balanced curriculum

Run in PowerShell from your existing checkout. No new dependency is required.

```powershell
cd "F:\E\Projects\Outrix Python project\Outrix-s-CHATBOT-USING-NLP-AND-DEEP-LEARNING"
git pull --ff-only origin main
$cpu = ".\.venv\Scripts\python.exe"
$xpu = ".\.venv-xpu\Scripts\python.exe"
$tok = "tokenizer/artifacts/phase83-nano-v2.json"
$base = "checkpoints/phase83-nano-v2-cpu/best.pt"
$oldData = "data/processed/phase85-curriculum-v1"
$oldRun = "checkpoints/phase85-curriculum-v1-cpu"
$data = "data/processed/phase86-curriculum-v1"
& $cpu -m pip check
& $cpu -m pytest -q
& $xpu -m pytest -q
& $cpu -m outrixlm.instruction_mix --manifest data/instruction_curriculum/sources.json --manifest data/instruction_capacity/sources.json --output $data --tokenizer $tok --sequence-length 192 --accept-reviewed-sources
```

Expected 616 accepted rows: train 440, validation 88, test 88; 11 categories,
each with 40/8/8. The 264 added original CC0 AI-assisted examples are a small,
inspectable expansion, **not** a human-verified 14,000-example dataset.
The existing pipeline verifies license metadata, exact hashes, duplicate
prompts, split groups, arithmetic checks where recognized and token length.
For additional licensed sources, add a separately reviewed manifest in the
Phase 8.5 format and use another output directory. Do not assume all examples
within a source are factually correct or semantically independent.

## 2. Audit training targets and tokenizer

```powershell
& $cpu -m outrixlm.capacity audit --checkpoint $base --dataset $data --tokenizer $tok --sequence-length 192 --threads 4 --output checkpoints/phase86-audit.json
```

Verify `passed`, no overlength examples, exact UTF-8 round trips, BOS/EOS
placement, next-token shift, prompt/padding masking, active assistant target
counts and the existing disk-backed loader. The first training sample also
checks the real model's loss against independently masked cross-entropy and
checks causal isolation by altering later tokens. The diagnostic reads only
train and validation; it does not read the test split. It validates the
original checkpoint identity and tokenizer and does not update weights.

## 3. Controlled memorization and LR experiment

```powershell
& $cpu -m outrixlm.capacity memorize --checkpoint $base --tokenizer $tok --rate 0.00005 --rate 0.0003 --rate 0.001 --steps 200 --interval 50 --threads 4 --output checkpoints/phase86-memorization.json
```

Each rate starts from the same original base, with the same seed and sampled
eight artificial label associations, assistant-only target mask, AdamW and
gradient clipping. Two microbatches of one example per optimizer step; fixed
learning rate, no weight decay, FP32. Every sample reports teacher-forced loss,
token accuracy and exact greedy answers **including EOS**. Inspect progress
at steps 0, 50, 100, 150, 200. The weights live in memory; only a JSON report
is saved. This intentionally measures **in-sample** memorization, not knowledge,
reasoning, or generalization. Failure to memorize is a signal for additional
diagnosis, not proof that a larger model is required. Strong teacher-forced
accuracy with bad generation particularly warrants investigating generation
and EOS behavior. If paused for RAM, close applications and repeat with a new
report filename. Smaller steps are useful as a smoke check; no honest
conclusion comes from only two updates.

## 4. Hardware-aware scaling measurements

```powershell
& $cpu -m outrixlm.capacity scale --tokenizer $tok --device cpu --steps 3 --threads 4 --output checkpoints/phase86-scale-cpu.json
& $xpu -m outrixlm.capacity scale --tokenizer $tok --device xpu --candidate nano-v2 --steps 3 --threads 4 --output checkpoints/phase86-scale-xpu.json
& $cpu -m outrixlm.capacity scale --tokenizer $tok --estimate-only --candidate micro-50 --output checkpoints/phase86-scale-50-estimate.json
```

The default CPU run compares Nano v2, Nano v3, Micro-20 and Micro-30
architectures with the same actual vocabulary, context 256, sequence 128,
batch 1, accumulation 2, FP32, one warm-up and three measured updates.
Micro-50 is opt-in (estimate first). Candidates are architecture proposals,
not trained checkpoints. Inspect actual parameters, throughput, sampled
available RAM and RSS. State-only memory estimate is 16 bytes/parameter:
FP32 parameters + gradients + two Adam moments; excludes runtime, activation,
allocator and temporary overhead. A short benchmark does not establish
sustained training stability. XPU is optional and uses its own interpreter;
do not run it concurrently with CPU. No CPU fallback is silently substituted
for an explicit XPU benchmark. A new model width/layer count requires a new
pretraining run, not loading incompatible old weights.

## 5. Independent generated-answer benchmark

```powershell
& $cpu -m outrixlm.capacity evaluate --model "base=$base" --model "phase85=$oldRun/latest.pt" --dataset $oldData --dataset $data --tokenizer $tok --split dev --threads 4 --output checkpoints/phase86-baseline-dev.json
```

The additional 44 public cases have 22 dev and 22 final, each with 11 exact
answers and 11 separate heuristic rubric checks. The existing evaluator
checks exact prompt overlap against **all** supplied instruction splits and
requires tuned dataset identity. It uses a common 128-token window, identical
greedy generation and a fixed token budget. New diagnostics report repeated
responses, distinct normalized outputs, EOS and token-limit counts. Select
only on a complete dev exact-answer comparison; ties produce no winner.
Inspect responses and rubric hits manually; neither keyword matching nor
these small public examples prove broad correctness. Never feed the suite
into training. Reserve final until model selection is frozen. No code
generated by the model is executed.

## 6. Optional fresh fine-tuning, only after reviewing diagnostics

Compare two schedules from the original Nano v2 checkpoint, same data,
model, seed, 800 steps, batch 1, accumulation 2, sequence 192, CPU FP32 and
same cosine schedule except the peak learning rate. Do not resume Phase 8.5
with changed hyperparameters. The fixed-LR probe is not a guarantee that
the same LR generalizes. For a fair comparison use the same completed step
or a declared validation-based stopping rule.

```powershell
$low = "checkpoints/phase86-low-cpu"
$mid = "checkpoints/phase86-mid-cpu"
& $cpu -m outrixlm.sft train --base-checkpoint $base --dataset $data --tokenizer $tok --profile configs/training/nano-v2-capacity-low.yaml --device cpu --run-dir $low --stop-after 100
& $cpu -m outrixlm.sft train --base-checkpoint $base --dataset $data --tokenizer $tok --profile configs/training/nano-v2-capacity-mid.yaml --device cpu --run-dir $mid --stop-after 100
& $cpu -m outrixlm.capacity evaluate --model "base=$base" --model "phase85=$oldRun/latest.pt" --model "low=$low/latest.pt" --model "mid=$mid/latest.pt" --dataset $oldData --dataset $data --tokenizer $tok --split dev --threads 4 --output checkpoints/phase86-pilot-dev.json
```

If warranted, resume each run with the identical command, add `--resume`
and change only `--stop-after` to 300, then 800. Use new report paths for
each evaluation. Compare exact-answer results, output quality and learning
curves rather than selecting solely by perplexity. Reserve one final
evaluation after selecting a candidate. Replace the report/model paths as
appropriate; existing files cause a refusal rather than an overwrite.

## Limits and testing

The tiny memorization experiment, balanced licensed training cards and public
answer benchmarks test different things. None proves general-purpose
intelligence. The project still needs substantially more genuinely diverse,
permissioned data and independent evaluation. CI runs the expanded
curriculum, real checkpoint audit, short controlled optimizer updates,
synthetic scaling, SFT and partial generation. CI is CPU-only; real Intel XPU
and the actual pretrained 20k-step checkpoint must be checked locally.
