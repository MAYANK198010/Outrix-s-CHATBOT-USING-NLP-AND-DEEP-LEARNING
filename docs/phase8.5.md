# Phase 8.5 — instruction intelligence experiments

## Why this phase exists

Nano v2 pretraining completed 20,000 steps (10,239,979 target tokens, 6,901,760 parameters). Its best checkpoint was step 19,750 (test perplexity 14.72 on the pretraining corpus). Phase 8.3's 6,092-example instruction experiment reached 500 SFT steps and full validation loss 1.7675, perplexity 5.86. Yet all three exploratory prompts failed: the arithmetic response used different numbers, and both programming responses were the same irrelevant remainder sentence. Correctness is not established by loss alone.

This phase supplies a smaller but more varied **experimental curriculum**, category-aware preparation and a separate actual-response benchmark. The planned 14,000 diverse examples remain a future data acquisition/review target. The original 352 distinct AI-assisted questions are not independently human fact-checked, nor are they sufficient evidence of broad intelligence.

## Features

- Two original CC0-1.0 source packs (explanations and exercises), 11 categories: general science/knowledge, Python, C/C++, data structures, computer science, mathematics, conversation, English, DBMS/SQL, operating systems and networking.
- 264 train / 44 validation / 44 test, **24/4/4 per category**. The mixer supports multiple local reviewed, licensed, SHA-256-pinned manifests following the existing instruction format with an extra required `category`. The available category with the fewest examples determines the balanced count per split; optional `--train-per-category`, `--validation-per-category`, and `--test-per-category` lower the cap. Rows are deterministically shuffled within split/category before selection. Equal examples mean equal expected category sampling under the existing uniform sampler, not equal assistant token weights; report target counts separately.
- Fail closed on malformed/oversized rows, unrecognized category, privacy heuristic matches, hash/licence errors, conflicting duplicates, group leakage, missing categories and overlength examples for the selected tokenizer. Identical prompt/answer duplicates within the same split/category are removed. A narrow, non-executing arithmetic checker validates recognized numeric expressions (including the eight built-in math exercises). It is not a general fact checker or semantic deduplicator.
- Category metadata is optional for existing instruction files, so previous manifests, checkpoint identities and training runs remain unchanged. New curricula record the input source hashes, selected subset hashes, license evidence, selection seed, category counts, exact tokenizer hash and audited sequence length. SFT rejects a mismatched tokenizer or sequence length for a mixed dataset.
- New CPU and optional XPU profiles start from the original base checkpoint, not the earlier template-biased SFT checkpoint. FP32, 192-token sequences, batch 1, gradient accumulation 2, 800 maximum updates, LR 0.00005, validation every 50, early stopping patience 6, 1 GiB RAM guard. This schedule is an initial experiment, not an optimized result. CPU recommended; GPU shared-RAM pressure previously prevented Nano v2 training. XPU activation checkpointing reduces saved activations, but driver memory may still be high.
- Independent benchmark: 44 original public cases, 22 development and 22 final, two per category per split. Use the same prompt template, tokenizer, common window, greedy decoding and output budget for every model. Verify the hash and exact prompt disjointness of all declared instruction splits, including the recorded manifest of each SFT checkpoint. Score strict normalized exact answers and heuristic keyword rubrics **separately**, list every answer and score, and include checkpoint/suite/tokenizer hashes. No model-generated code is executed. Keyword screens can accept wrong or contradictory answers or reject correct paraphrases; inspect semantic correctness manually. Public prompts are not contamination-proof and the check cannot establish semantic independence or detect overlap with arbitrary pretraining text.

## 1. Update and verify (PowerShell, repository root)

```powershell
git pull --ff-only origin main
$cpu = ".\.venv\Scripts\python.exe"
$xpu = ".\.venv-xpu\Scripts\python.exe"
& $cpu -m pip check
& $cpu -m pytest -q
& $xpu -m pytest -q
```

No new packages, virtual environments, tokenizer or base weights are required. Never rerun old preparation against an existing output; all new directories are separate.

## 2. Prepare the new balanced curriculum

```powershell
$tok = "tokenizer/artifacts/phase83-nano-v2.json"
$base = "checkpoints/phase83-nano-v2-cpu/best.pt"
$oldData = "data/processed/phase83-instructions-v2"
$oldSft = "checkpoints/phase83-nano-v2-sft-cpu/best.pt"
$data = "data/processed/phase85-curriculum-v1"
$run = "checkpoints/phase85-curriculum-v1-cpu"

& $cpu -m outrixlm.instruction_mix --output $data --tokenizer $tok --sequence-length 192 --accept-reviewed-sources
Get-Content "$data/manifest.json"
```

Expected 352 accepted rows with no omissions for the Nano v2 tokenizer. If using other tokenizers, overlength rows fail before publication. For additional sources, explicitly include the bundled manifest and your new reviewed manifest:

```powershell
& $cpu -m outrixlm.instruction_mix --manifest data/instruction_curriculum/sources.json --manifest data/raw/my-reviewed-v1/sources.json --output data/processed/phase85-custom-v1 --tokenizer $tok --sequence-length 192 --accept-reviewed-sources
```

Your source JSONL rows must include `category`, `split`, `group`, `user`, `assistant`. Allowed categories are shown in `outrixlm.instruction_mix.CATEGORIES`. Maintain disjoint topic groups across splits, use only rights-cleared content, preserve attribution, and review source text before opting in. The source manifest must include valid license, evidence, origin, attribution, reviewed flag and the exact file SHA-256. An imbalanced source without new examples in other categories will be downsampled; inspect the report instead of assuming all extra rows are used.

## 3. Record development baseline before training

```powershell
& $cpu -m outrixlm.answer_benchmark --model "base=$base" --model "old=$oldSft" --tokenizer $tok --dataset $data --dataset $oldData --split dev --threads 4 --output "checkpoints/phase85-baseline-dev.json"
```

The baseline and old SFT use the same 128-token benchmark window and up to 48 generated tokens. The old SFT's training window was 128, so keep the comparison window at the default 128 even though the new curriculum uses 192. Reports are never overwritten; use a new filename for another run. All benchmarks run on CPU, no generated code is executed, automatic scores are not proof of factual or programming competence. Use actual outputs to judge relevance and correctness.

## 4. Begin a fresh CPU fine-tuning pilot

Use the **original pretrained base** at step 19,750, not the previous SFT checkpoint.

```powershell
& $cpu -m outrixlm.sft train --base-checkpoint $base --dataset $data --tokenizer $tok --profile configs/training/nano-v2-curriculum-cpu.yaml --device cpu --run-dir $run --stop-after 100

& $cpu -m outrixlm.sft compare --base-checkpoint $base --checkpoint "$run/best.pt" --dataset $data --tokenizer $tok --threads 4

& $cpu -m outrixlm.answer_benchmark --model "base=$base" --model "old=$oldSft" --model "new=$run/best.pt" --tokenizer $tok --dataset $data --dataset $oldData --split dev --threads 4 --output "checkpoints/phase85-pilot-dev.json"
```

Compare the full 44-example validation objective and separate 22-case generated-answer development scores. Inspect the actual answers: a passed rubric is not a correctness guarantee. If results are promising, resume to step 300 and assess another development report, then complete if appropriate:

```powershell
& $cpu -m outrixlm.sft train --base-checkpoint $base --dataset $data --tokenizer $tok --profile configs/training/nano-v2-curriculum-cpu.yaml --device cpu --run-dir $run --resume --stop-after 300
```

After reviewing results, use the same command with only `--resume` to finish the schedule or stop early. With 264 training examples and two samples per update, 800 updates correspond to about six nominal example-set equivalents (sampling with replacement). Do not increase training blindly if relevance declines. Keep both independent experimental checkpoints and logs for comparison.

Optional XPU only if there is adequate system RAM and a separate run is acceptable: benchmark the existing hardware and use `$xpu`, `--device xpu`, `configs/training/nano-v2-curriculum-xpu.yaml` and a **different** run directory. CPU is the recommended path given the previous XPU low-memory pause.

## 5. Final evaluation

Choose the checkpoint using validation and development results before opening final evaluation. The final split is public but deliberately reserved.

```powershell
& $cpu -m outrixlm.inference evaluate --checkpoint "$run/best.pt" --tokenizer $tok --dataset $data --device cpu --threads 4

& $cpu -m outrixlm.answer_benchmark --model "base=$base" --model "old=$oldSft" --model "new=$run/best.pt" --tokenizer $tok --dataset $data --dataset $oldData --split final --threads 4 --output "checkpoints/phase85-final-benchmark.json"
```

Inspect the preserved original and new checkpoint hashes, compare generated responses, and report exact-answer rate separately from rubric rate. Do not choose a model based on repeatedly inspecting the final set. Model size, data volume and safety limitations remain; this is an educational local model, not a production chatbot.
