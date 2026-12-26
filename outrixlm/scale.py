"""Nano v2 bounded-memory synthetic training benchmark (no checkpoints written)."""
import argparse
from dataclasses import replace
import json
import os
import time

import torch

from outrixlm.config import ModelConfig
from outrixlm.device import resolve_device
from outrixlm.model import OutrixLM
from outrixlm.tokenizer import ByteBPE
from outrixlm.train import check_precision, low_memory, memory_status, update
from outrixlm.training_config import TrainingConfig


class SyntheticBlocks:
    """A tiny CPU buffer for representative optimizer work, not model quality."""
    def __init__(self, config, vocab):
        rng = torch.Generator(device="cpu").manual_seed(config.seed)
        self.ids = torch.randint(vocab, (4, config.sequence_length + 1), generator=rng)
        self.sequence = config.sequence_length

    def __len__(self):
        return len(self.ids)

    def valid_count(self, index):
        return self.sequence

    def batch(self, indices, device):
        ids = self.ids[indices].to(device)
        return ids[:, :-1], ids[:, 1:]


def benchmark(model_config, config, requested="cpu", steps=5, warmup=2):
    if (type(steps) is not int or type(warmup) is not int or not 1 <= steps <= 50 or
            not 0 <= warmup <= 10 or steps + warmup > config.max_steps):
        raise ValueError("Benchmark needs 1–50 measured and 0–10 warmup steps within the schedule")
    if (config.sequence_length > model_config.context_length or model_config.estimated_parameters() > 50_000_000
            or config.batch_size * config.sequence_length * model_config.vocab_size > 8_000_000
            or config.gradient_accumulation > 32 or config.threads > 64):
        raise ValueError("Benchmark exceeds local bounded-work limits")
    if config.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(config.threads)
        torch.use_deterministic_algorithms(config.deterministic)
        device = resolve_device(requested)
        check_precision(device, config.precision)
        memory_before = memory_status(device)
        result = {"device": str(device), "parameters": model_config.estimated_parameters(),
                  "vocab_size": model_config.vocab_size, "context_length": model_config.context_length,
                  "profile": config.identity(), "warmup_steps": warmup, "requested_measured_steps": steps,
                  "memory_before": memory_before, "measured_steps": 0}
        samples = [memory_before]

        def snapshot():
            status = memory_status(device)
            samples.append(status)
            return low_memory(status, config)

        def sync():
            if device.type != "cpu":
                getattr(torch, device.type).synchronize(device)

        def finish(status, seconds=0.0, tokens=0):
            available = [s["available_bytes"] for s in samples if s["available_bytes"] is not None]
            rss = [s["rss_bytes"] for s in samples if s["rss_bytes"] is not None]
            speed = tokens / seconds if seconds > 0 and tokens else None
            return {**result, "status": status, "seconds": seconds, "measured_tokens": tokens,
                    "tokens_per_second": speed,
                    "estimated_full_training_seconds_excluding_validation": (
                        config.max_steps * config.batch_size * config.sequence_length *
                        config.gradient_accumulation / speed if speed else None),
                    "minimum_observed_available_bytes": min(available) if available else None,
                    "maximum_observed_rss_bytes": max(rss) if rss else None,
                    "memory_after": samples[-1],
                    "note": "Synthetic optimizer updates only. RAM samples are not continuous peaks; "
                            "estimate excludes validation, checkpoints, dataset I/O and later slowdowns."}

        if low_memory(memory_before, config):
            return finish("paused_low_memory")
        torch.manual_seed(config.seed)
        model = OutrixLM(model_config).to(device)
        model.activation_checkpointing = config.activation_checkpointing
        model.train()
        opt = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                weight_decay=config.weight_decay, foreach=False, fused=False)
        scaler = torch.amp.GradScaler(device.type, enabled=config.precision == "fp16")
        data = SyntheticBlocks(config, model_config.vocab_size)
        sampler = torch.Generator(device="cpu").manual_seed(config.seed + 1)
        for step in range(1, warmup + 1):
            if snapshot():
                return finish("paused_low_memory")
            update(model, opt, scaler, data, sampler, config, device, step)
            sync()
            if snapshot():
                return finish("paused_low_memory")
        start = time.perf_counter()
        tokens = 0
        for step in range(warmup + 1, warmup + steps + 1):
            if snapshot():
                return finish("paused_low_memory", time.perf_counter() - start, tokens)
            stats = update(model, opt, scaler, data, sampler, config, device, step)
            sync()
            result["measured_steps"] += 1
            tokens += stats["tokens"]
            result["last_loss"] = stats["loss"]
            if snapshot():
                return finish("paused_low_memory", time.perf_counter() - start, tokens)
        return finish("completed", max(time.perf_counter() - start, 1e-9), tokens)
    finally:
        torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn)
        torch.set_num_threads(old_threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/nano-v2.yaml")
    parser.add_argument("--profile", default="configs/training/nano-v2-cpu.yaml")
    parser.add_argument("--tokenizer", help="Use actual vocabulary instead of config target")
    parser.add_argument("--device", choices=("cpu", "xpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--steps", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=2)
    args = parser.parse_args()
    try:
        model = ModelConfig.load(args.config)
        if args.tokenizer:
            model = replace(model, vocab_size=ByteBPE.load(args.tokenizer).vocab_size)
        result = benchmark(model, TrainingConfig.load(args.profile), args.device, args.steps, args.warmup)
        print(json.dumps(result, indent=2, allow_nan=False))
        if result["status"] == "paused_low_memory":
            raise SystemExit(2)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, FloatingPointError) as exc:
        parser.exit(1, f"Scale benchmark failed: {exc}\n")


if __name__ == "__main__":
    main()
