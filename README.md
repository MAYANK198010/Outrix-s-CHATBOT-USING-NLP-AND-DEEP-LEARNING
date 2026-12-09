# OutrixLM

Phase 1: CPU-first foundation for a self-trained decoder-only Transformer. No trained model or chatbot inference is implemented yet.

## Windows setup (PowerShell)

Install Python 3.11 and Git, then:

```powershell
git clone https://github.com/MAYANK198010/Outrix-s-CHATBOT-USING-NLP-AND-DEEP-LEARNING.git
cd Outrix-s-CHATBOT-USING-NLP-AND-DEEP-LEARNING
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe main.py
.\.venv\Scripts\python.exe -m pytest -q
```

For Linux/macOS use python3.11 -m venv .venv and .venv/bin/python in place of the Windows interpreter path. On macOS install torch from the default package index.

CPU is the default. CUDA and Intel XPU are optional and require compatible PyTorch builds and drivers; neither is needed for Phase 1. Cloud GPU training is planned, not implemented.

## Security

Revoke previously exposed OpenAI and SerpAPI keys immediately; old commits still contain them. Never commit replacements. The optional legacy Tkinter chatbot requires environment variables and requirements-legacy.txt; it is not part of the independent model and is not covered by CPU CI. The .env.example file is a template, not automatically loaded.

## Roadmap

Data preparation, tokenizer, Transformer, training, inference and UI integration follow in later phases. Config parameter counts are estimates for a planned tied-embedding architecture.
