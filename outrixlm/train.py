"""Single-device next-token pretraining for OutrixLM (CPU, XPU or CUDA)."""
import argparse
from contextlib import ExitStack, nullcontext
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

import torch

from outrixlm.config import ModelConfig
from outrixlm.device import resolve_device
from outrixlm.hardware import memory
from outrixlm.model import OutrixLM
from outrixlm.tokenizer import ByteBPE
from outrixlm.training_config import TrainingConfig, learning_rate
from outrixlm.training_data import TokenBlocks, sha256, tokenize_split

CHECKPOINT_VERSION = 1


def autocast(device, precision):
    if precision == "fp32":
        return nullcontext()
    return torch.autocast(device_type=device.type,
                          dtype=torch.bfloat16 if precision == "bf16" else torch.float16)


class CpuBF16Unavailable(ValueError):
    """The Windows native BF16 smoke probe could not complete."""


def probe_windows_cpu_bf16():
    # Native illegal-instruction faults cannot be caught by Python. Probe in
    # a child process, using the same Python/Torch and thread/determinism settings.
    code = """
import sys
import torch
from outrixlm.config import ModelConfig
from outrixlm.model import OutrixLM

torch.set_num_threads(int(sys.argv[1]))
torch.use_deterministic_algorithms(sys.argv[2] == "1")
torch.manual_seed(42)
for width, length, heads in ((16, 8, 2), (128, 32, 4)):
    model = OutrixLM(ModelConfig(vocab_size=260, context_length=length,
                                 n_layers=1, n_heads=heads, d_model=width))
    ids = torch.randint(260, (2, length))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        _, loss = model(ids, ids)
    loss.backward()
    if not torch.isfinite(loss).item() or not all(
        p.grad is not None and torch.isfinite(p.grad).all().item()
        for p in model.parameters()
    ):
        raise RuntimeError("Non-finite BF16 training probe")
"""
    try:
        result = subprocess.run(
            [sys.executable, "-c", code, str(torch.get_num_threads()),
             str(int(torch.are_deterministic_algorithms_enabled()))],
            capture_output=True, timeout=60, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CpuBF16Unavailable("Windows CPU BF16 probe could not complete; use fp32") from exc
    if result.returncode:
        raise CpuBF16Unavailable(
            f"Windows CPU BF16 probe failed (exit {result.returncode}); use fp32"
        )


def check_precision(device, precision):
    if precision == "fp32":
        return
    if precision == "fp16" and device.type == "cpu":
        raise ValueError("CPU FP16 training is not supported; use fp32 or bf16")
    if not torch.amp.autocast_mode.is_autocast_available(device.type):
        raise ValueError(f"Autocast unavailable on {device}")
    if precision == "bf16" and device.type == "cpu" and sys.platform == "win32":
        probe_windows_cpu_bf16()
    backend = getattr(torch, device.type)
    if precision == "bf16" and device.type != "cpu":
        supported = getattr(backend, "is_bf16_supported", None)
        if supported is not None and not supported():
            raise ValueError(f"BF16 is not supported on {device}; use fp32")


def rng_state(device, sampler):
    state = {"python": random.getstate(), "torch": torch.get_rng_state(),
             "sampler": sampler.get_state()}
    if device.type != "cpu":
        state["accelerator"] = getattr(torch, device.type).get_rng_state(device)
    return state


def restore_rng(state, device, sampler):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    sampler.set_state(state["sampler"])
    if device.type != "cpu":
        getattr(torch, device.type).set_rng_state(state["accelerator"], device)


def atomic_save(payload, path):
    """Commit a complete checkpoint or leave the previous one intact."""
    path = Path(path)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".checkpoint-", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def load_checkpoint(path, identity):
    # Never fall back to arbitrary pickle execution for untrusted checkpoints.
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state.get("version") != CHECKPOINT_VERSION or state.get("identity") != identity:
        raise ValueError("Checkpoint version or training identity mismatch (data, tokenizer, "
                         "model, profile, device or PyTorch version)")
    return state


def memory_status(device):
    result = memory()
    if device.type != "cpu":
        backend = getattr(torch, device.type)
        for name in ("memory_allocated", "memory_reserved", "max_memory_allocated"):
            try:
                result[name + "_bytes"] = int(getattr(backend, name)(device))
            except (AttributeError, RuntimeError, NotImplementedError):
                result[name + "_bytes"] = None
    return result


def low_memory(status, config):
    available = status["available_bytes"]
    if config.min_available_mb and available is None:
        raise ValueError("Install requirements-hardware.txt for the RAM guard, "
                         "or explicitly set min_available_mb: 0")
    return available is not None and available < config.min_available_mb * 1024**2


def perplexity(loss):
    try:
        return math.exp(loss)
    except OverflowError:
        return None


def validation_indices(blocks, limit, spread=False):
    """Deterministic bounded validation selection without materializing all blocks."""
    count = min(blocks, limit)
    if not spread or count <= 1:
        return range(count)
    return ((i * (blocks - 1)) // (count - 1) for i in range(count))


def validate(model, data, config, device):
    """Token-weighted held-out loss; no dropout, RNG sampling or test data."""
    was_training = model.training
    model.eval()
    total_loss = 0.0
    tokens = 0
    try:
        with torch.no_grad():
            from itertools import islice
            selected = iter(validation_indices(len(data), config.eval_batches * config.batch_size,
                                               config.validation_spread))
            while indices := list(islice(selected, config.batch_size)):
                x, y = data.batch(indices, device)
                count = sum(data.valid_count(i) for i in indices)
                with autocast(device, config.precision):
                    _, loss = model(x, y)
                total_loss += float(loss) * count
                tokens += count
        average = total_loss / tokens
        if not math.isfinite(average):
            raise FloatingPointError("Non-finite validation loss")
        return {"validation_loss": average, "perplexity": perplexity(average),
                "validation_tokens": tokens}
    finally:
        model.train(was_training)


def update(model, optimizer, scaler, data, sampler, config, device, step):
    # Sample one optimizer step's indices (not the whole corpus) with a private RNG.
    groups = [torch.randint(len(data), (config.batch_size,), generator=sampler).tolist()
              for _ in range(config.gradient_accumulation)]
    total = sum(data.valid_count(i) for group in groups for i in group)
    lr = learning_rate(config, step)
    for group in optimizer.param_groups:
        group["lr"] = lr
    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=device, dtype=torch.float32)
    for indices in groups:
        x, y = data.batch(indices, device)
        count = sum(data.valid_count(i) for i in indices)
        with autocast(device, config.precision):
            _, loss = model(x, y)
        weighted = loss.float() * (count / total)
        scaler.scale(weighted).backward()
        total_loss += weighted.detach()
    loss_value = float(total_loss)
    if not math.isfinite(loss_value):
        raise FloatingPointError("Non-finite training loss; last checkpoint retained. For FP32, start a new run")
    scaler.unscale_(optimizer)
    # Clip once per optimizer update, after unscaling AMP gradients.
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip,
                                         error_if_nonfinite=True, foreach=False)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)
    return {"loss": loss_value, "learning_rate": lr, "grad_norm": float(norm), "tokens": total}


def emit(run_dir, event):
    # JSONL is append-only. A resume event identifies restarted work after a crash.
    line = json.dumps(event, allow_nan=False)
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(line + "\n")
    print(line, flush=True)


def train(model_config, config, dataset, tokenizer_path, run_dir, requested="cpu",
          fallback=False, resume=False, stop_after=None, token_cache=None, *, sft_base=None):
    """Train from scratch or fine-tune verified weights; resume at a complete update."""
    run_dir = Path(run_dir)
    if resume and not (run_dir / "latest.pt").is_file():
        raise FileNotFoundError("No latest.pt in run directory")
    if not resume and run_dir.exists():
        raise FileExistsError("Choose a new run directory or use --resume")
    if config.sequence_length > model_config.context_length:
        raise ValueError("Training sequence exceeds model context")
    target = config.max_steps if stop_after is None else stop_after
    if type(target) is not int or not 1 <= target <= config.max_steps:
        raise ValueError("--stop-after must be within the planned schedule")
    # Set before any CUDA operation for deterministic CUDA matmul where supported.
    if config.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(config.threads)
        torch.use_deterministic_algorithms(config.deterministic)
        device = resolve_device(requested, fallback=fallback)
        check_precision(device, config.precision)
        if low_memory(memory_status(device), config):
            raise RuntimeError("Insufficient available RAM before training; close apps or choose CPU")
        tokenizer_hash = sha256(tokenizer_path)
        tokenizer = ByteBPE.load(tokenizer_path)
        model_config = replace(model_config, vocab_size=tokenizer.vocab_size)
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".tokens-", dir=run_dir.parent) as temp, ExitStack() as stack:
            temp = Path(temp)
            block_type = TokenBlocks
            if sft_base is not None:
                from outrixlm.instruction_data import (InstructionBlocks, OBJECTIVE, TEMPLATE,
                                                       tokenize_instructions)
                if token_cache is not None or sft_base.identity["tokenizer_sha256"] != tokenizer_hash:
                    raise ValueError("SFT requires the original tokenizer and its own instruction streams")
                if sft_base.model.config != model_config or sft_base.identity.get("objective") is not None:
                    raise ValueError("SFT requires a matching pretrained base checkpoint")
                splits = {s: tokenize_instructions(dataset, s, tokenizer, config.sequence_length,
                                                   temp / f"{s}.u16")
                          for s in ("train", "validation")}
                if splits["train"]["manifest_sha256"] != splits["validation"]["manifest_sha256"]:
                    raise ValueError("Instruction manifest changed during tokenization")
                block_type = InstructionBlocks
            elif token_cache is None:
                splits = {s: tokenize_split(dataset, s, tokenizer, temp / f"{s}.u16")
                          for s in ("train", "validation")}
            else:
                from outrixlm.pretrain import verify_cache
                metadata = verify_cache(dataset, tokenizer_path, token_cache)
                if metadata["tokenizer_sha256"] != tokenizer_hash:
                    raise ValueError("Tokenizer changed while loading cache")
                splits = metadata["splits"]
                temp = Path(token_cache)
            data = stack.enter_context(block_type(temp / "train.u16", config.sequence_length))
            val = stack.enter_context(block_type(temp / "validation.u16", config.sequence_length))
            identity = {"model": asdict(model_config), "training": config.identity(),
                        "data": splits, "tokenizer_sha256": tokenizer_hash,
                        "torch": str(torch.__version__), "device": str(device),
                        "device_name": (getattr(torch, device.type).get_device_name(device)
                                        if device.type != "cpu" else "cpu")}
            if sft_base is not None:
                identity.update(objective=OBJECTIVE, template=TEMPLATE,
                                base_checkpoint_sha256=sft_base.checkpoint_sha256,
                                base_checkpoint_step=sft_base.step,
                                instruction_manifest_sha256=splits["train"]["manifest_sha256"])
            random.seed(config.seed)
            torch.manual_seed(config.seed)
            sampler = torch.Generator(device="cpu").manual_seed(config.seed + 1)
            if sft_base is None:
                model = OutrixLM(model_config).to(device)
            else:
                # Verified base weights only. A fresh optimizer and schedule start at step zero.
                model = sft_base.model.requires_grad_(True).to(device)
            model.activation_checkpointing = config.activation_checkpointing
            optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate,
                                         weight_decay=config.weight_decay, foreach=False, fused=False)
            scaler = torch.amp.GradScaler(device.type, enabled=config.precision == "fp16")
            completed = tokens_seen = 0
            best = None
            early_best = None
            bad_evals = 0
            if resume:
                state = load_checkpoint(run_dir / "latest.pt", identity)
                model.load_state_dict(state["model"])
                optimizer.load_state_dict(state["optimizer"])
                scaler.load_state_dict(state["scaler"])
                completed, tokens_seen, best = state["step"], state["tokens_seen"], state["best"]
                if config.early_stop_patience:
                    early = state.get("early_stop")
                    if not isinstance(early, dict):
                        raise ValueError("Missing early stopping checkpoint state")
                    early_best, bad_evals = early["reference_loss"], early["bad_evals"]
                    if (type(bad_evals) is not int or bad_evals < 0 or
                            (early_best is not None and not math.isfinite(early_best))):
                        raise ValueError("Invalid early stopping checkpoint state")
                restore_rng(state["rng"], device, sampler)
                del state
                if completed > target:
                    raise ValueError("--stop-after precedes saved step")
            else:
                run_dir.mkdir()

            def save(path):
                payload = {"version": CHECKPOINT_VERSION, "identity": identity,
                           "step": completed, "tokens_seen": tokens_seen, "best": best,
                           "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "scaler": scaler.state_dict(), "rng": rng_state(device, sampler)}
                if config.early_stop_patience:
                    payload["early_stop"] = {"reference_loss": early_best, "bad_evals": bad_evals}
                atomic_save(payload, run_dir / path)

            emit(run_dir, {"event": "resume" if resume else "start", "step": completed,
                           "device": str(device), "requested_device": requested,
                           "parameters": model.parameter_count(), "identity": identity,
                           "memory": memory_status(device)})
            if not resume:
                save("latest.pt")
            start_time = time.perf_counter()
            start_step = completed
            start_tokens = tokens_seen
            last_val = None
            early_stopped = bool(config.early_stop_patience and bad_evals >= config.early_stop_patience)
            for step in range(completed + 1, target + 1):
                if early_stopped:
                    break
                if low_memory(memory_status(device), config):
                    save("latest.pt")
                    emit(run_dir, {"event": "paused_low_memory", "step": completed,
                                   "memory": memory_status(device)})
                    return {"step": completed, "status": "paused_low_memory"}
                model.train()
                stats = update(model, optimizer, scaler, data, sampler, config, device, step)
                completed = step
                tokens_seen += stats["tokens"]
                evaluated = step % config.eval_every == 0 or step == config.max_steps
                if evaluated:
                    last_val = validate(model, val, config, device)
                    stats.update(last_val)
                    improved = best is None or last_val["validation_loss"] < best
                    current_loss = last_val["validation_loss"]
                    if improved:
                        best = current_loss
                    if config.early_stop_patience:
                        if early_best is None or current_loss < early_best - config.early_stop_min_delta:
                            early_best, bad_evals = current_loss, 0
                        else:
                            bad_evals += 1
                        early_stopped = bad_evals >= config.early_stop_patience
                        stats["early_stop_bad_evals"] = bad_evals
                else:
                    improved = False
                if evaluated or step % config.checkpoint_every == 0 or step == target:
                    save("latest.pt")
                if improved:
                    save("best.pt")
                elapsed = max(time.perf_counter() - start_time, 1e-9)
                if evaluated or step % config.log_every == 0 or step == target:
                    emit(run_dir, {"event": "step", "step": step, "tokens_seen": tokens_seen,
                                   **stats, "tokens_per_second": (tokens_seen - start_tokens) / elapsed,
                                   "eta_seconds": (config.max_steps - step) * elapsed / (step - start_step),
                                   "memory": memory_status(device)})
                if early_stopped:
                    break
            status = ("early_stopped" if early_stopped else
                      "completed" if completed == config.max_steps else "paused")
            result = {"event": "finish", "status": status, "step": completed,
                      "tokens_seen": tokens_seen, "best_validation_loss": best}
            emit(run_dir, result)
            return result
    finally:
        torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn)
        torch.set_num_threads(old_threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/nano.yaml")
    parser.add_argument("--profile", default="configs/training/cpu.yaml")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--token-cache", help="Reuse verified Phase 7 train/validation streams")
    parser.add_argument("--device", choices=("cpu", "xpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--fallback", action="store_true")
    parser.add_argument("--precision", choices=("fp32", "bf16", "fp16"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int, help="Pause at this absolute optimizer step")
    args = parser.parse_args()
    try:
        config = TrainingConfig.load(args.profile)
        if args.precision:
            config = replace(config, precision=args.precision)
        result = train(ModelConfig.load(args.config), config, args.dataset, args.tokenizer,
                       args.run_dir, args.device, args.fallback, args.resume, args.stop_after, args.token_cache)
        if result["status"] == "paused_low_memory":
            raise SystemExit(2)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted; restart with --resume from the last saved step.\n")
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, FloatingPointError) as exc:
        parser.exit(1, f"Training failed: {exc}\n")


if __name__ == "__main__":
    main()
