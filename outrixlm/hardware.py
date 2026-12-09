"""Hardware diagnostics and synchronized Transformer training benchmark."""
import argparse
import json
import os
import platform
import time
from pathlib import Path
import torch
import yaml
from outrixlm.device import probe_device, resolve_device
from outrixlm.config import ModelConfig
from outrixlm.model import OutrixLM

def memory():
    try:
        import psutil
    except ImportError:
        return {"available_bytes": None, "rss_bytes": None, "total_bytes": None}
    vm = psutil.virtual_memory()
    return {"available_bytes": vm.available, "rss_bytes": psutil.Process().memory_info().rss, "total_bytes": vm.total}

def report():
    devices = {}
    for name in ("cpu", "cuda", "xpu"):
        ok = probe_device(name)
        devices[name] = {"compute_ok": ok}
        if ok and name != "cpu":
            devices[name]["name"] = getattr(torch, name).get_device_name(0)
    return {"platform": platform.platform(), "processor": platform.processor(),
            "logical_cpus": os.cpu_count(), "torch": str(torch.__version__),
            "threads": torch.get_num_threads(), "devices": devices, "memory": memory()}

def load_profile(path):
    p = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    keys = {"threads", "batch_size", "sequence_length", "steps", "warmup", "gradient_accumulation"}
    if not isinstance(p, dict) or set(p) != keys or any(type(p[k]) is not int or p[k] < 1 for k in keys):
        raise ValueError("Profile requires positive integer settings")
    return p

def benchmark(name, profile):
    device = resolve_device(name)
    old = torch.get_num_threads()
    torch.set_num_threads(profile["threads"])
    try:
        torch.manual_seed(42)
        cfg = ModelConfig(vocab_size=405, context_length=256, n_layers=4, n_heads=4, d_model=128, dropout=0.0)
        b, t = profile["batch_size"], profile["sequence_length"]
        if t > cfg.context_length:
            raise ValueError("Sequence exceeds Nano context")
        model = OutrixLM(cfg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
        ids = torch.randint(cfg.vocab_size, (b, t+1), device=device)
        def sync():
            if device.type != "cpu":
                getattr(torch, device.type).synchronize()
        def step():
            opt.zero_grad(set_to_none=True)
            for _ in range(profile["gradient_accumulation"]):
                _, loss = model(ids[:, :-1], ids[:, 1:])
                (loss / profile["gradient_accumulation"]).backward()
            opt.step()
            return loss
        for _ in range(profile["warmup"]):
            step()
        sync()
        before = memory()
        start = time.perf_counter()
        for _ in range(profile["steps"]):
            loss = step()
        sync()
        elapsed = time.perf_counter() - start
        return {"device": str(device), "seconds": elapsed, "tokens_per_second": b*t*profile["steps"]*profile["gradient_accumulation"]/elapsed,
                "loss": float(loss.detach().cpu()), "memory_before": before, "memory_after": memory(), "profile": profile}
    finally:
        torch.set_num_threads(old)

def npu_probe():
    try:
        import openvino as ov
        import numpy as np
        core = ov.Core()
        devices = list(core.available_devices)
        if not any(d.split(".")[0] == "NPU" for d in devices):
            return {"devices": devices, "npu_compute_ok": False}
        x = ov.opset13.parameter([1, 4], np.float32)
        y = ov.opset13.relu(x)
        compiled = core.compile_model(ov.Model([y], [x]), "NPU")
        out = compiled([np.array([[-1, 2, -3, 4]], dtype=np.float32)])[0]
        return {"devices": devices, "npu_compute_ok": bool(np.allclose(out, [[0,2,0,4]]))}
    except (ImportError, RuntimeError, OSError, AttributeError) as exc:
        return {"npu_compute_ok": False, "error": str(exc)}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["report", "benchmark", "npu"])
    parser.add_argument("--device", choices=["cpu","cuda","xpu","auto","all"], default="cpu")
    parser.add_argument("--profile", default="configs/hardware/laptop.yaml")
    args = parser.parse_args()
    if args.command == "report":
        result = report()
    elif args.command == "npu":
        result = npu_probe()
    else:
        p = load_profile(args.profile)
        result = []
        for name in ("cpu","cuda","xpu") if args.device == "all" else (args.device,):
            try:
                result.append(benchmark(name, p))
            except (RuntimeError, ValueError, NotImplementedError) as exc:
                result.append({"device": name, "error": str(exc)})
        if all("error" in r for r in result):
            print(json.dumps(result, indent=2))
            raise SystemExit(1)
    print(json.dumps(result, indent=2))

if __name__ == "__main__":
    main()
