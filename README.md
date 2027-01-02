# OutrixLM

CPU-first self-trained decoder-only Transformer project. The architecture, local pretraining, trained-checkpoint inference and held-out evaluation are implemented. Trained weights are generated locally; Phase 8 adds response-only single-turn instruction fine-tuning.

## Windows setup (PowerShell)

Install standard 64-bit CPython 3.11, 3.12 or 3.13 and Git. Python 3.13 is recommended for new Windows environments. Python 3.14 and free-threaded builds are not supported by this setup. CI checks the three supported versions on Windows and Linux.

Verify the base interpreter before creating a virtual environment:

```powershell
py -3.13 -c "import sys, ssl, sqlite3, venv, ensurepip; print(sys.executable); print(sys.prefix)"
```

If the interpreter reports missing platform-independent libraries, use a healthy installation instead. For an existing clone, run `git pull origin main` instead of cloning again. Deactivate any active environment and rename an existing `.venv` to a backup before creating a fresh one.

```powershell
git clone https://github.com/MAYANK198010/Outrix-s-CHATBOT-USING-NLP-AND-DEEP-LEARNING.git
cd Outrix-s-CHATBOT-USING-NLP-AND-DEEP-LEARNING
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m pytest -q
```

For Linux/macOS use python3.13 -m venv .venv and .venv/bin/python in place of the Windows interpreter path. On macOS install torch from the default package index.

CPU is the default. CUDA and Intel XPU are optional and require compatible PyTorch builds and drivers; neither is needed for Phase 1. Cloud GPU training is planned, not implemented.

## Python compatibility

Python 3.13 requires NumPy 2.1 or newer; Python 3.11 and 3.12 retain NumPy 1.26 compatibility. PyTorch 2.6 or newer and pytest 8.3.3 or newer are required. Dependency ranges are not a lockfile. CPU CI verifies installation, package metadata, tests and the CLI; optional GPU and legacy chatbot dependencies are not verified by this matrix.

## Security

Revoke previously exposed OpenAI and SerpAPI keys immediately; old commits still contain them. Never commit replacements. The optional legacy Tkinter chatbot requires environment variables and requirements-legacy.txt; it is not part of the independent model and is not covered by CPU CI. The .env.example file is a template, not automatically loaded.

## Phase 2: dataset preparation

Run `python -m outrixlm.dataset --manifest data/examples/sources.json --output data/processed/demo` for a synthetic smoke dataset. See [data documentation](data/README.md) for real source review, input format and limitations.

## Phase 3: custom byte-level BPE

Train with `python -m outrixlm.tokenizer train --dataset data/processed/demo --output tokenizer/artifacts/demo.json --vocab-size 4096`. See [tokenizer documentation](tokenizer/README.md) for encoding, decoding and limits.

## Phase 4: Transformer architecture

Run `python main.py --device cpu --tokenizer tokenizer/artifacts/demo.json` after training the demo tokenizer. See [model documentation](model/README.md).

## Roadmap

Phase 5 implements pretraining and Phase 6 implements local inference and held-out test evaluation. Phase 7 adds reviewed-corpus ingestion and scalable local pretraining. Phase 8 adds supervised instruction fine-tuning; quantization and UI integration follow in later phases.

## Phase 4.1: hardware diagnostics

See [hardware setup](docs/hardware.md). CPU remains the default; auto probes CUDA, XPU, then CPU.

## Phase 5: training engine

Train OutrixLM from scratch on the prepared dataset with `python -m outrixlm.train --dataset data/processed/demo --tokenizer tokenizer/artifacts/demo.json --profile configs/training/smoke.yaml --run-dir checkpoints/demo-smoke --device cpu`. See [training documentation](training/README.md) for the CPU and Intel Arc profiles, exact resume, precision options, memory monitoring and PowerShell commands. The synthetic demo is only a functional test, not a useful chatbot corpus.

## Phase 6: inference and evaluation

Load a Phase 5 checkpoint using `python -m outrixlm.inference generate --checkpoint checkpoints/demo-smoke/best.pt --tokenizer tokenizer/artifacts/demo.json --device cpu --prompt "A Python function"`. The `chat`, `evaluate` and `benchmark` commands run on the same trained weights. See [inference documentation](inference/README.md) for exact PowerShell commands, security, sampling and CPU/XPU comparisons.

## Phase 7: corpus expansion and pretraining

Use the [Phase 7 guide](docs/phase7.md) for reviewed source manifests, streaming quality reports, indexed BPE training, persistent verified token caches, laptop model/training profiles and non-destructive PowerShell commands. The original 80-document CC0 starter is a pipeline test, not a large external corpus.

## Phase 7.1: automated corpus acquisition

Use [Phase 7.1](docs/phase7.1.md) for pinned, reviewed English and Python sources, license notice and manifest generation, file-grouped deduplication/splitting, and the Intel Arc low-memory profile. Run `python -m outrixlm.acquire --list` to inspect the registry; existing environments and artifacts are unchanged.

## Phase 8: supervised instruction fine-tuning

See [Phase 8](docs/phase8.md) for reviewed single-turn examples, response-only loss, a fresh optimizer initialized from the verified base checkpoint, CPU/XPU profiles, independent resumable checkpoints, validation comparisons, held-out instruction evaluation and template-aware chat. The small starter is an experimental learning corpus; it does not establish general chatbot or reasoning quality.

## Phase 8.3: Nano v2 scaling

Follow the [Nano v2 guide](docs/phase8.3.md) for expanded pinned licensed sources, balanced train-only BPE, 6.9M/8.55M parameter candidates, memory-aware CPU/XPU profiles, optimizer benchmarking, activation checkpointing, spread validation, resumable early stopping and a separate synthetic educational instruction experiment. Nano v1 artifacts and existing checkpoint identities are preserved.

## Phase 8.5: diversified instruction curriculum and answer benchmarks

See [Phase 8.5](docs/phase8.5.md) for original CC0 concept/exercise packs, category-balanced preparation with hash/length/arithmetic checks, fresh Nano v2 fine-tuning profiles, and independent public development/final benchmarks that score generated answers separately from teacher-forced perplexity. The 352-card curriculum is a reviewable seed dataset, not the proposed 14,000-example target or a guarantee of general reasoning.

## Phase 8.6: learning-capacity diagnostics

Follow [Phase 8.6](docs/phase8.6.md) for assistant-target and tokenizer audits, controlled memorization and fixed-LR experiments, bounded CPU/XPU model-size benchmarks, 616 balanced educational instruction cards and a new public dev/final answer benchmark. Diagnose learning capacity before choosing a new training run; existing artifacts are retained.
