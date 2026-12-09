# Hardware acceleration

Keep the CPU environment intact. On Windows 11, update the Intel graphics driver using the laptop manufacturer's supported driver or Intel's official driver instructions. Meteor Lake-H is listed in PyTorch's supported hardware: https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html

From the repository root in PowerShell:

```powershell
py -3.13 -m venv .venv-xpu
.\.venv-xpu\Scripts\python.exe -m pip install --upgrade pip
.\.venv-xpu\Scripts\python.exe -m pip install "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/xpu
.\.venv-xpu\Scripts\python.exe -m pip install -r requirements-dev.txt -r requirements-hardware.txt
.\.venv-xpu\Scripts\python.exe -m pip install -e .
.\.venv-xpu\Scripts\python.exe -m pip check
.\.venv-xpu\Scripts\python.exe -m outrixlm.hardware report
.\.venv-xpu\Scripts\python.exe main.py --device xpu --tokenizer tokenizer/artifacts/demo.json
.\.venv-xpu\Scripts\python.exe -m outrixlm.hardware benchmark --device all
```

Check that torch has an XPU build and compute_ok is true. Explicit device requests fail unless --fallback is supplied to main.py. Auto tries CUDA, XPU, CPU using a small backward probe; it does not guarantee every model operation works or choose the fastest device. No automatic retry after a model failure. Benchmark uses identical synthetic Nano dimensions, FP32, AdamW, warmup and synchronized timing; memory snapshots are system available memory and process RSS, not peak or GPU allocation. Profiles configure benchmark only; training engine is future work. Optional psutil enables memory readings. CPU threads can be set with main.py --threads 8. Compare profiles and close unnecessary apps; integrated GPU shares RAM.

NPU: install OpenVINO separately in .venv-npu using py -3.13 -m venv .venv-npu, then install openvino, torch CPU, requirements-dev.txt and run python -m outrixlm.hardware npu using that environment. See https://docs.openvino.ai/2026/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html . Probe compiles and runs a tiny ReLU graph, not the Transformer. Model export and operator validation remain future work. CPU CI cannot verify physical GPU or NPU hardware.
