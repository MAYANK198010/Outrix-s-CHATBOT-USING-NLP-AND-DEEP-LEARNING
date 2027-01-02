"""Phase 8.6: read-only learning diagnostics and bounded optimizer experiments."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F

from outrixlm.answer_benchmark import benchmark as answer_benchmark, exact_form
from outrixlm.config import ModelConfig
from outrixlm.inference import MAX_CHECKPOINT_BYTES, SamplingConfig, generate_ids, load_model, prompt_ids
from outrixlm.instruction_data import (InstructionBlocks, MASK, MAX_ROW, encode_example,
                                       manifest_info, normalized_row, prompt_text, tokenize_instructions)
from outrixlm.scale import benchmark as scale_benchmark
from outrixlm.tokenizer import BOS, EOS, PAD, UNK, ByteBPE
from outrixlm.train import low_memory, memory_status, update
from outrixlm.training_config import TrainingConfig
from outrixlm.training_data import IGNORE, sha256

SUITE = "data/instruction_capacity/benchmark.jsonl"
MAX_ROWS = 20_000
PROBE_ROWS = tuple({"user": f"Memory drill: give the assigned label for {key}.",
                    "assistant": value}
                   for key, value in (("Tavi", "amber"), ("Neru", "violet"),
                                      ("Piko", "silver"), ("Dema", "plum"),
                                      ("Lomu", "copper"), ("Feni", "teal"),
                                      ("Ravo", "gold"), ("Seki", "indigo")))
CANDIDATES = {"nano-v2": (6, 8, 256), "nano-v3": (8, 8, 320),
              "micro-20": (10, 8, 384), "micro-30": (10, 8, 448),
              "micro-50": (14, 8, 512)}


def check_tokens(tokenizer, row, length, x, y, n):
    """Independently reconstruct the desired shift/mask and round-trip both fields."""
    prefix_text = prompt_text(row["user"])
    prefix = prompt_ids(tokenizer, prefix_text)
    response = tokenizer.encode(row["assistant"], eos=True)
    if prefix[0] != BOS or response[-1] != EOS or any(
        t in (PAD, BOS, EOS, UNK) for t in prefix[1:] + response[:-1]
    ):
        raise ValueError("Unexpected special token in instruction content")
    if tokenizer.decode(prefix) != prefix_text or tokenizer.decode(response) != row["assistant"]:
        raise ValueError("Tokenizer round-trip mismatch")
    if not all(0 <= t < tokenizer.vocab_size for t in prefix + response):
        raise ValueError("Token outside vocabulary")
    full = prefix + response
    used = len(full) - 1
    if used > length or n != len(response) or len(x) != length or len(y) != length:
        raise ValueError("Instruction length or active target count mismatch")
    expected_x = full[:-1] + [PAD] * (length - used)
    expected_y = [IGNORE] * (len(prefix) - 1) + response + [IGNORE] * (length - used)
    if list(x) != expected_x or list(y) != expected_y:
        raise ValueError("Input shift, assistant target mask, or padding mismatch")
    return {"prompt_tokens": len(prefix), "answer_targets": n, "sequence_used": used}


def bounded_rows(directory, split):
    with (Path(directory) / f"{split}.jsonl").open("rb") as stream:
        count = 0
        while raw := stream.readline(MAX_ROW + 1):
            count += 1
            if len(raw) > MAX_ROW or count > MAX_ROWS:
                raise ValueError("Audit split exceeds row limits")
            row = normalized_row(json.loads(raw))
            if row["split"] != split:
                raise ValueError("Prepared split mismatch")
            yield row


@torch.inference_mode()
def model_checks(loaded, x, y):
    """Check loss against active-target-only CE and future-token isolation."""
    model = loaded.model
    model.eval()
    x, y = x.unsqueeze(0), y.unsqueeze(0)
    active = y != IGNORE
    logits, loss = model(x, y)
    direct = F.cross_entropy(logits[active], y[active])
    if not torch.isfinite(loss) or not torch.allclose(loss, direct, atol=1e-6, rtol=1e-5):
        raise ValueError("Masked loss differs from independent cross entropy")
    first = int(active[0].nonzero()[0].item())
    # Alter the answer/padded suffix, not the prefix predicting its first token.
    if first + 1 >= x.shape[1]:
        raise ValueError("Causal audit needs a suffix")
    modified = x.clone()
    modified[:, first + 1:] = (modified[:, first + 1:] + 1) % loaded.tokenizer.vocab_size
    changed, _ = model(modified)
    delta = float((logits[:, :first+1] - changed[:, :first+1]).abs().max())
    if not torch.allclose(logits[:, :first+1], changed[:, :first+1], atol=1e-5, rtol=1e-5):
        raise ValueError("Future-token change affects earlier logits")
    return {"masked_loss": float(loss), "independent_loss": float(direct),
            "causal_prefix_max_abs_difference": delta, "passed": True}


def audit(checkpoint, tokenizer_path, directory, length=192, threads=4):
    if not 1 <= length <= 256 or not 1 <= threads <= 64:
        raise ValueError("Invalid audit length or threads")
    manifest, fingerprint = manifest_info(directory)
    tok_hash = sha256(tokenizer_path)
    if "mix" in manifest and (manifest["mix"]["sequence_length"] != length or
                              manifest["mix"]["tokenizer_sha256"] != tok_hash):
        raise ValueError("Audit must match curriculum tokenizer and sequence length")
    if any(manifest["splits"][s] > MAX_ROWS for s in ("train", "validation")):
        raise ValueError("Audit split exceeds 20,000 rows")
    old = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        loaded = load_model(checkpoint, tokenizer_path, torch.device("cpu"))
        if length > loaded.model.config.context_length:
            raise ValueError("Audit sequence exceeds model context")
        if loaded.identity.get("objective") is not None and (
            loaded.identity.get("instruction_manifest_sha256") != fingerprint or
            loaded.identity.get("training", {}).get("sequence_length") != length
        ):
            raise ValueError("Audit dataset/length does not match tuned checkpoint")
        result = {"checkpoint_sha256": loaded.checkpoint_sha256,
                  "checkpoint_step": loaded.step, "parameters": loaded.model.parameter_count(),
                  "torch": str(torch.__version__), "identity": loaded.identity,
                  "tokenizer_sha256": tok_hash, "manifest_sha256": fingerprint,
                  "sequence_length": length, "splits": {}, "test_accessed": False}
        if loaded.identity["tokenizer_sha256"] != tok_hash:
            raise ValueError("Tokenizer changed while loading")
        with tempfile.TemporaryDirectory(prefix="outrix-audit-") as temp:
            for split in ("train", "validation"):
                path = Path(temp) / f"{split}.u16"
                stats = tokenize_instructions(directory, split, loaded.tokenizer, length, path)
                if stats["skipped_overlength"]:
                    raise ValueError("Audit found overlength examples")
                maximum, minimum, targets = 0, length, 0
                with InstructionBlocks(path, length) as blocks:
                    count = 0
                    for i, row in enumerate(bounded_rows(directory, split)):
                        x, y = blocks.block(i)
                        report = check_tokens(loaded.tokenizer, row, length,
                                              x.tolist(), y.tolist(), blocks.valid_count(i))
                        minimum = min(minimum, report["answer_targets"])
                        maximum = max(maximum, report["sequence_used"])
                        targets += report["answer_targets"]
                        count += 1
                        if split == "train" and i == 0:
                            result["model_checks"] = model_checks(loaded, x, y)
                    if count != len(blocks) or targets != stats["tokens"]:
                        raise ValueError("Audit row or target total mismatch")
                if sha256(Path(directory) / f"{split}.jsonl") != stats["sha256"]:
                    raise ValueError("Dataset changed during audit")
                result["splits"][split] = {**stats, "verified_rows": count,
                    "minimum_answer_targets": minimum, "maximum_used_sequence": maximum}
        if manifest_info(directory)[1] != fingerprint or sha256(tokenizer_path) != tok_hash:
            raise ValueError("Manifest or tokenizer changed during audit")
        result["passed"] = True
        return result
    finally:
        torch.set_num_threads(old)


def write_probe_records(path, tokenizer, length):
    with Path(path).open("xb") as stream:
        for row in PROBE_ROWS:
            encoded = encode_example(tokenizer, row, length)
            if encoded is None:
                raise ValueError("Probe sequence too short")
            x, y, count = encoded
            check_tokens(tokenizer, row, length, x.tolist(),
                         [IGNORE if z == MASK else int(z) for z in y], count)
            stream.write(count.to_bytes(2, "little") + x.tobytes() + y.tobytes())


@torch.inference_mode()
def probe_score(loaded, data, length):
    model = loaded.model
    was_training = model.training
    model.eval()
    results, correct_tokens, targets, loss_total = [], 0, 0, 0.0
    try:
        for i, row in enumerate(PROBE_ROWS):
            x, y = data.batch([i], loaded.device)
            active = y != IGNORE
            logits, loss = model(x, y)
            count = int(active.sum())
            correct_tokens += int((logits[active].argmax(dim=-1) == y[active]).sum())
            targets += count
            loss_total += float(loss) * count
            prefix = prompt_ids(loaded.tokenizer, prompt_text(row["user"]))
            budget = min(16, length - len(prefix) + 1)
            generated = generate_ids(loaded, prefix, SamplingConfig(
                max_new_tokens=budget, temperature=0, top_k=0, top_p=1,
                repetition_penalty=1, repetition_window=0))
            # Require correct answer and an explicit end token, not a prefix.
            passed = exact_form(generated["text"]) == exact_form(row["assistant"]) and generated["stop_reason"] == "eos"
            results.append({**row, "response": generated["text"], "stop_reason": generated["stop_reason"],
                            "passed": passed})
        return {"teacher_forced_loss": loss_total / targets,
                "teacher_forced_token_accuracy": correct_tokens / targets,
                "targets": targets, "exact_with_eos": sum(r["passed"] for r in results),
                "cases": results}
    finally:
        model.train(was_training)


def memorization(checkpoint, tokenizer_path, rates=(5e-5, 3e-4, 1e-3), steps=200,
                 length=96, threads=4, seed=42, min_available_mb=1024, interval=50):
    """Train only in memory, using the real update and target-masking paths."""
    if (not 1 <= steps <= 400 or not 1 <= len(rates) <= 3 or len(set(rates)) != len(rates)
            or any(not math.isfinite(r) or not 1e-6 <= r <= 0.01 for r in rates)
            or not 1 <= length <= 192 or not 1 <= threads <= 64 or not 1 <= interval <= 400
            or not 0 <= seed < 2**32 or min_available_mb < 0):
        raise ValueError("Invalid bounded memorization experiment options")
    tok_hash = sha256(tokenizer_path)
    if not 0 < Path(checkpoint).stat().st_size <= MAX_CHECKPOINT_BYTES:
        raise ValueError("Checkpoint is empty or exceeds the inference size limit")
    ckpt_hash = sha256(checkpoint)
    cases_hash = hashlib.sha256(json.dumps(PROBE_ROWS, sort_keys=True).encode()).hexdigest()
    device = torch.device("cpu")
    old = torch.get_num_threads()
    det = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    result = {"checkpoint_sha256": ckpt_hash, "tokenizer_sha256": tok_hash, "suite_sha256": cases_hash,
              "steps_per_trial": steps, "sequence_length": length, "seed": seed,
              "torch":str(torch.__version__), "threads": threads, "min_available_mb": min_available_mb, "case_count": len(PROBE_ROWS), "trials": [],
              "note": "Deliberate in-sample memorization, not a generalization or benchmark score. No weights saved."}
    try:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(True)
        for rate in rates:
            config = TrainingConfig(sequence_length=length, batch_size=1, gradient_accumulation=2,
                                    max_steps=steps, warmup_steps=0, learning_rate=rate,
                                    weight_decay=0, min_lr_ratio=1, threads=threads,
                                    seed=seed, min_available_mb=min_available_mb)
            if low_memory(memory_status(device), config):
                result["status"] = "paused_low_memory"
                return result
            with torch.random.fork_rng(devices=[]), tempfile.TemporaryDirectory(prefix="outrix-memorize-") as temp:
                torch.manual_seed(seed)
                loaded = load_model(checkpoint, tokenizer_path, device)
                if loaded.checkpoint_sha256 != ckpt_hash or loaded.identity["tokenizer_sha256"] != tok_hash:
                    raise ValueError("Input checkpoint/tokenizer changed")
                if (loaded.identity.get("objective") is not None or loaded.model.config.context_length < length
                        or loaded.model.parameter_count() > 50_000_000
                        or length * loaded.tokenizer.vocab_size > 2_000_000):
                    raise ValueError("Use a bounded original pretrained model and matching tokenizer")
                path = Path(temp) / "probe.u16"
                write_probe_records(path, loaded.tokenizer, length)
                # Secure inference disables gradients; explicitly re-enable only this private copy.
                loaded.model.requires_grad_(True)
                optimizer = torch.optim.AdamW(loaded.model.parameters(), lr=rate, weight_decay=0,
                                              foreach=False, fused=False)
                scaler = torch.amp.GradScaler("cpu", enabled=False)
                sampler = torch.Generator(device="cpu").manual_seed(seed + 1)
                torch.manual_seed(seed)
                trial = {"learning_rate": rate, "status": "completed", "samples": []}
                with InstructionBlocks(path, length) as data:
                    trial["samples"].append({"step": 0, **probe_score(loaded, data, length)})
                    loaded.model.train()
                    for step in range(1, steps+1):
                        if low_memory(memory_status(device), config):
                            trial["status"] = "paused_low_memory"
                            break
                        stats = update(loaded.model, optimizer, scaler, data, sampler, config, device, step)
                        if step % interval == 0 or step == steps:
                            trial["samples"].append({"step": step, "update_loss": stats["loss"],
                                                     **probe_score(loaded, data, length)})
                result["trials"].append(trial)
                del optimizer, scaler, loaded
                if trial["status"] != "completed":
                    result["status"] = "paused_low_memory"
                    return result
        result["status"] = "completed"
        return result
    finally:
        torch.use_deterministic_algorithms(det, warn_only=warn)
        torch.set_num_threads(old)


def scaling(tokenizer_path, candidates, device="cpu", steps=3, threads=4,
            min_available_mb=1024, estimate_only=False):
    if (not candidates or len(set(candidates)) != len(candidates) or not set(candidates) <= set(CANDIDATES)
            or not 1 <= steps <= 10 or not 1 <= threads <= 64 or min_available_mb < 0):
        raise ValueError("Invalid model scaling options")
    tok_hash = sha256(tokenizer_path)
    tokenizer = ByteBPE.load(tokenizer_path)
    if sha256(tokenizer_path) != tok_hash:
        raise ValueError("Tokenizer changed during load")
    cfg = TrainingConfig(sequence_length=128, batch_size=1, gradient_accumulation=2,
                         max_steps=20, warmup_steps=1, threads=threads,
                         min_available_mb=min_available_mb, deterministic=device == "cpu")
    reports = []
    for name in candidates:
        layers, heads, width = CANDIDATES[name]
        model = ModelConfig(vocab_size=tokenizer.vocab_size, context_length=256,
                            n_layers=layers, n_heads=heads, d_model=width)
        params = model.estimated_parameters()
        item = {"candidate": name, "config": vars(model), "parameters": params,
                "fp32_weights_gradients_adam_moments_bytes": params * 16}
        if params > 50_000_000 or 128 * tokenizer.vocab_size > 8_000_000:
            item["status"] = "outside_bounded_limit"
        elif estimate_only:
            item["status"] = "estimated_only"
        else:
            item["measurement"] = scale_benchmark(model, cfg, device, steps, warmup=1)
            item["status"] = item["measurement"]["status"]
        reports.append(item)
        if item["status"] == "paused_low_memory":
            break
    return {"tokenizer_sha256": tok_hash, "torch":str(torch.__version__), "requested_device": device,
            "profile": cfg.identity(), "candidates": reports,
            "note": "16 bytes/parameter lower-order FP32 weight/gradient/Adam-moment estimate; excludes activations, runtime and temporary storage. Short synthetic updates do not establish long-run training feasibility or quality."}


def correctness(models, tokenizer_path, directories, suite=SUITE, split="dev", threads=4,
                max_new_tokens=48, limit=None):
    report = answer_benchmark(models, tokenizer_path, directories, suite, split,
                              threads, 128, max_new_tokens, limit)
    for model in report["models"]:
        cases = model["cases"]
        counts = Counter(exact_form(c["response"]) for c in cases)
        model["generation_diagnostics"] = {"unique_normalized_responses": len(counts),
            "most_repeated_response_count": max(counts.values()),
            "eos_count": sum(c["stop_reason"] == "eos" for c in cases),
            "token_limit_count": sum(c["stop_reason"] == "max_new_tokens" for c in cases)}
    # A dev-only exact-answer comparison. Rubric hits are separate, never a tie breaker.
    report["selection"] = {"status": "not_applicable", "reason": "Use full dev split with at least two models"}
    if split == "dev" and not report["partial"] and len(models) >= 2:
        scores = {m["label"]: m["summary"]["by_kind"]["exact"]["passed"] for m in report["models"]}
        counts = {m["summary"]["by_kind"]["exact"]["cases"] for m in report["models"]}
        if len(counts) != 1 or 0 in counts:
            raise ValueError("Expected consistent nonempty exact-answer subset")
        winners = [k for k, v in scores.items() if v == max(scores.values())]
        report["selection"] = {"status": "unique_exact_leader" if len(winners) == 1 else "tie_no_winner",
            "exact_passes": scores, "leaders": winners,
            "note": "Development signal only; inspect generated answers and rubric results separately. No automatic deployment."}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("audit", "memorize", "scale", "evaluate"):
        p = sub.add_parser(command)
        p.add_argument("--tokenizer", required=True)
        p.add_argument("--threads", type=int, default=4)
        p.add_argument("--output", required=True)
        if command in ("audit", "memorize"):
            p.add_argument("--checkpoint", required=True)
            p.add_argument("--sequence-length", type=int, default=192 if command=="audit" else 96)
        if command in ("audit", "evaluate"):
            p.add_argument("--dataset", required=True, action="append" if command=="evaluate" else "store")
        if command in ("memorize", "scale"):
            p.add_argument("--steps", type=int, default=200 if command=="memorize" else 3)
            p.add_argument("--min-available-mb", type=int, default=1024)
        if command == "memorize":
            p.add_argument("--rate", type=float, action="append")
            p.add_argument("--seed", type=int, default=42)
            p.add_argument("--interval", type=int, default=50)
        if command == "scale":
            p.add_argument("--device", choices=("cpu","xpu","cuda","auto"), default="cpu")
            p.add_argument("--candidate", action="append", choices=tuple(CANDIDATES))
            p.add_argument("--estimate-only", action="store_true")
        if command == "evaluate":
            p.add_argument("--model", action="append", required=True)
            p.add_argument("--suite", default=SUITE)
            p.add_argument("--split", choices=("dev","final"), default="dev")
            p.add_argument("--max-new-tokens", type=int, default=48)
            p.add_argument("--limit", type=int)
    a = parser.parse_args()
    try:
        path = Path(a.output)
        if path.exists():
            raise FileExistsError("Choose a new diagnostics report path")
        if a.command == "audit":
            report = audit(a.checkpoint,a.tokenizer,a.dataset,a.sequence_length,a.threads)
        elif a.command == "memorize":
            report = memorization(a.checkpoint,a.tokenizer,a.rate or (5e-5,3e-4,1e-3),
                                  a.steps,a.sequence_length,a.threads,a.seed,a.min_available_mb,a.interval)
        elif a.command == "scale":
            report = scaling(a.tokenizer,a.candidate or tuple(CANDIDATES)[:-1],a.device,
                             a.steps,a.threads,a.min_available_mb,a.estimate_only)
        else:
            models = []
            for item in a.model:
                label, separator, checkpoint = item.partition("=")
                if not separator or not checkpoint:
                    raise ValueError("Expected --model label=checkpoint")
                models.append((label,checkpoint))
            report = correctness(models,a.tokenizer,a.dataset,a.suite,a.split,a.threads,a.max_new_tokens,a.limit)
        text = json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False) + "\n"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8", newline="\n") as f:
            f.write(text)
        print(text,end="")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, FloatingPointError) as exc:
        parser.exit(1, f"Capacity diagnostic failed: {exc}\n")


if __name__ == "__main__":
    main()
