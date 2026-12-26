"""Read-only inference, held-out evaluation and benchmarking of trained OutrixLM."""
import argparse
from dataclasses import asdict, dataclass, replace
import json
import hashlib
import os
import math
from pathlib import Path
import pickle
import statistics
import tempfile
import time
import unicodedata

import torch

from outrixlm.config import ModelConfig
from outrixlm.instruction_data import (InstructionBlocks, OBJECTIVE, TEMPLATE, manifest_info,
                                       prompt_text, tokenize_instructions)
from outrixlm.device import resolve_device
from outrixlm.model import OutrixLM
from outrixlm.tokenizer import ByteBPE, BOS, EOS, PAD, UNK
from outrixlm.train import CHECKPOINT_VERSION, memory_status, perplexity
from outrixlm.training_data import IGNORE, TokenBlocks, sha256, tokenize_split

MAX_CHECKPOINT_BYTES = 2 * 1024**3
MAX_PARAMETERS = 150_000_000
MAX_PROMPT_BYTES = 65536
MAX_NEW_TOKENS = 2048


@dataclass(frozen=True)
class SamplingConfig:
    max_new_tokens: int = 64
    temperature: float = 0.8
    top_k: int = 40  # 0 disables top-k
    top_p: float = 0.95
    repetition_penalty: float = 1.1
    repetition_window: int = 64
    seed: int = 42

    def __post_init__(self):
        for name, low, high in (("max_new_tokens", 1, MAX_NEW_TOKENS),
                                ("top_k", 0, 32768),
                                ("repetition_window", 0, 4096),
                                ("seed", 0, 2**32 - 1)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"Invalid {name}: expected integer in [{low}, {high}]")
        for name, low, high in (("temperature", 0, 100),
                                ("top_p", 0, 1),
                                ("repetition_penalty", 1, 100)):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"Invalid {name}")
        if 0 < self.temperature < 1e-6:
            raise ValueError("Use temperature 0 (greedy) or at least 1e-6")
        if self.top_p == 0:
            raise ValueError("top_p must be greater than zero")


@dataclass
class LoadedModel:
    model: OutrixLM
    tokenizer: ByteBPE
    device: torch.device
    identity: dict
    step: int
    checkpoint_sha256: str = ""


def load_model(checkpoint, tokenizer_path, device):
    """Load Phase 5 weights without executing arbitrary pickle or restoring training state."""
    path = Path(checkpoint)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    # Hash and deserialize the same open file, even if another process replaces its path.
    # Phase 5 uses the zip checkpoint format. Never retry with weights_only=False.
    with path.open("rb") as stream:
        if not 0 < os.fstat(stream.fileno()).st_size <= MAX_CHECKPOINT_BYTES:
            raise ValueError("Checkpoint is empty or exceeds the 2 GiB inference limit")
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        try:
            payload = torch.load(stream, map_location="cpu", weights_only=True)
        except (pickle.UnpicklingError, RuntimeError, EOFError, ValueError) as exc:
            raise ValueError("Cannot safely load the Phase 5 checkpoint; use your trusted local best.pt/latest.pt") from exc
    if (not isinstance(payload, dict) or type(payload.get("version")) is not int
            or payload["version"] != CHECKPOINT_VERSION):
        raise ValueError("Unsupported checkpoint format/version")
    identity = payload.get("identity")
    if not isinstance(identity, dict) or not isinstance(identity.get("model"), dict):
        raise ValueError("Missing model identity")
    if identity.get("objective") is not None and (identity.get("objective") != OBJECTIVE
                                                 or identity.get("template") != TEMPLATE):
        raise ValueError("Unsupported checkpoint instruction objective/template")
    with Path(tokenizer_path).open("rb") as stream:
        raw = stream.read(16 * 1024**2 + 1)
    if len(raw) > 16 * 1024**2:
        raise ValueError("Tokenizer exceeds the 16 MiB inference limit")
    if identity.get("tokenizer_sha256") != hashlib.sha256(raw).hexdigest():
        raise ValueError("Tokenizer SHA-256 mismatch; use the exact tokenizer used in training")
    tokenizer = ByteBPE.from_dict(json.loads(raw))
    config = ModelConfig(**identity["model"])
    if config.vocab_size != tokenizer.vocab_size:
        raise ValueError("Checkpoint vocabulary does not match tokenizer")
    if (config.context_length > 4096 or config.n_layers > 48
            or config.estimated_parameters() > MAX_PARAMETERS):
        raise ValueError("Model exceeds the local inference architecture limits")
    step = payload.get("step")
    if type(step) is not int or step < 1:
        raise ValueError("Expected a trained checkpoint with at least one completed update")
    weights = payload.get("model")
    if not isinstance(weights, dict):
        raise ValueError("Missing model state")
    # Discard unused optimizer, scaler and RNG tensors before constructing the model.
    del payload
    model = OutrixLM(config)
    expected = model.state_dict()
    if weights.keys() != expected.keys():
        raise ValueError("Checkpoint tensor keys do not match model architecture")
    for name, tensor in weights.items():
        if (type(tensor) is not torch.Tensor or tensor.layout != torch.strided
                or tensor.shape != expected[name].shape or tensor.dtype != torch.float32
                or not bool(torch.isfinite(tensor).all())):
            raise ValueError(f"Invalid checkpoint tensor: {name}")
    if not torch.equal(weights["tokens.weight"], weights["head.weight"]):
        raise ValueError("Tied token/head weights disagree")
    model.load_state_dict(weights, strict=True)
    del weights, expected
    model.to(device).eval().requires_grad_(False)
    return LoadedModel(model, tokenizer, device, identity, step, checkpoint_hash)


def sample_next(logits, history, config, generator, *, stop_on_eos=True):
    """CPU sampling from one next-token distribution, with a private RNG.

    Apply sign-aware repetition penalty, special-token mask, temperature,
    top-k then nucleus (top-p). Keep at least the highest-probability token.
    """
    scores = logits.detach().to(device="cpu", dtype=torch.float32).clone()
    if scores.ndim != 1 or scores.numel() <= UNK or not bool(torch.isfinite(scores).all()):
        raise ValueError("Invalid/non-finite next-token logits")
    if config.repetition_window and config.repetition_penalty != 1:
        recent = sorted(set(history[-config.repetition_window:]))
        if recent:
            index = torch.tensor(recent, dtype=torch.long)
            values = scores[index]
            scores[index] = torch.where(values < 0, values * config.repetition_penalty,
                                        values / config.repetition_penalty)
    scores[[PAD, BOS, UNK]] = -torch.inf
    # Fixed-length benchmarks suppress EOS instead of timing different lengths.
    if not stop_on_eos:
        scores[EOS] = -torch.inf
    if config.temperature == 0:
        return int(scores.argmax())
    # Subtract max before dividing so even a very small temperature is stable.
    scores = (scores - scores.max()) / config.temperature
    if config.top_k and config.top_k < scores.numel():
        values, indices = scores.topk(config.top_k)
        scores.fill_(-torch.inf)
        scores[indices] = values
    if config.top_p < 1:
        values, indices = scores.sort(descending=True)
        probs = values.softmax(dim=-1)
        # Keep the first token crossing the cumulative threshold.
        remove = probs.cumsum(dim=-1) - probs >= config.top_p
        remove[0] = False
        scores[indices[remove]] = -torch.inf
    return int(torch.multinomial(scores.softmax(dim=-1), 1, generator=generator))


def prompt_ids(tokenizer, text):
    if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_PROMPT_BYTES:
        raise ValueError("Prompt is invalid or exceeds 64 KiB")
    return tokenizer.encode(text, bos=True)


def sync(device):
    if device.type != "cpu":
        getattr(torch, device.type).synchronize(device)


@torch.inference_mode()
def generate_ids(loaded, ids, config, generator=None, *, stop_on_eos=True):
    """Single-sequence autoregressive generation with a sliding context window."""
    if not ids or any(type(i) is not int or not 0 <= i < loaded.tokenizer.vocab_size for i in ids):
        raise ValueError("Expected nonempty valid prompt token IDs")
    if generator is None:
        generator = torch.Generator(device="cpu").manual_seed(config.seed)
    context = loaded.model.config.context_length
    history = list(ids[-max(context, config.repetition_window):])
    generated = []
    sync(loaded.device)
    start = time.perf_counter()
    first = None
    for _ in range(config.max_new_tokens):
        x = torch.tensor([history[-context:]], dtype=torch.long, device=loaded.device)
        logits, _ = loaded.model(x)
        token = sample_next(logits[0, -1], history, config, generator, stop_on_eos=stop_on_eos)
        generated.append(token)
        if first is None:
            first = time.perf_counter() - start
        history.append(token)
        history = history[-max(context, config.repetition_window):]
        if stop_on_eos and token == EOS:
            break
    sync(loaded.device)
    elapsed = max(time.perf_counter() - start, 1e-9)
    return {"token_ids": generated, "generated_tokens": len(generated),
            "text": loaded.tokenizer.decode(generated),
            "stop_reason": "eos" if generated[-1] == EOS and stop_on_eos else "max_new_tokens",
            "seconds": elapsed, "first_token_seconds": first,
            "tokens_per_second": len(generated) / elapsed,
            "prompt_tokens": len(ids), "context_length": context,
            "prompt_truncated": len(ids) > context}


def generate_text(loaded, prompt, config):
    return generate_ids(loaded, prompt_ids(loaded.tokenizer, prompt), config)


def respond(loaded, user, config):
    """Generate a single assistant continuation using the exact training template."""
    if loaded.identity.get("objective") != OBJECTIVE or loaded.identity.get("template") != TEMPLATE:
        raise ValueError("respond requires a Phase 8 instruction-tuned checkpoint")
    ids = prompt_ids(loaded.tokenizer, prompt_text(user))
    room = loaded.identity["training"]["sequence_length"] - len(ids) + 1
    if room < 1:
        raise ValueError("Instruction exceeds the fine-tuning sequence window")
    effective = min(config.max_new_tokens, room)
    result = generate_ids(loaded, ids, replace(config, max_new_tokens=effective))
    result.update(template=TEMPLATE, requested_max_new_tokens=config.max_new_tokens,
                  effective_max_new_tokens=effective)
    return result


def verify_evaluation_manifest(loaded, directory):
    """Bind evaluation to the Phase 5 train/validation provenance, not arbitrary training text."""
    directory = Path(directory)
    if loaded.identity.get("objective") == OBJECTIVE:
        manifest, fingerprint = manifest_info(directory)
        if fingerprint != loaded.identity["instruction_manifest_sha256"]:
            raise ValueError("Instruction dataset manifest provenance mismatch")
    else:
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise ValueError("Unsupported dataset manifest")
    for split in ("train", "validation"):
        recorded = loaded.identity["data"][split]
        expected = manifest["sha256"][split]
        if (recorded["sha256"] != expected or recorded["documents"] != manifest["splits"][split]
                or sha256(directory / f"{split}.jsonl") != expected):
            raise ValueError(f"{split} dataset provenance mismatch")
    if manifest["sha256"]["test"] in (manifest["sha256"]["train"], manifest["sha256"]["validation"]):
        raise ValueError("Test split must differ from training and validation splits")


@torch.inference_mode()
def evaluate(loaded, directory, batch_size=1, sequence_length=None):
    """Evaluate every valid test target; ignore padding and never update the model."""
    if type(batch_size) is not int or not 1 <= batch_size <= 32:
        raise ValueError("Evaluation batch size must be in [1, 32]")
    seq = loaded.identity["training"]["sequence_length"] if sequence_length is None else sequence_length
    if type(seq) is not int or not 1 <= seq <= loaded.model.config.context_length:
        raise ValueError("Evaluation sequence length exceeds model context")
    if batch_size * seq * loaded.tokenizer.vocab_size > 64_000_000:
        raise ValueError("Evaluation logits would exceed the local memory budget; reduce batch size or sequence length")
    verify_evaluation_manifest(loaded, directory)
    is_sft = loaded.identity.get("objective") == OBJECTIVE
    if is_sft and seq != loaded.identity["training"]["sequence_length"]:
        raise ValueError("Instruction evaluation must use the training sequence length")
    with tempfile.TemporaryDirectory(prefix="outrix-eval-") as temp:
        path = Path(temp) / "test.u16"
        if is_sft:
            source = tokenize_instructions(directory, "test", loaded.tokenizer, seq, path, allow_test=True)
            if source["manifest_sha256"] != loaded.identity["instruction_manifest_sha256"]:
                raise ValueError("Instruction dataset changed during evaluation")
            block_type = InstructionBlocks
        else:
            source = tokenize_split(directory, "test", loaded.tokenizer, path, allow_test=True)
            block_type = TokenBlocks
        loss_sum = 0.0
        count = correct = 0
        sync(loaded.device)
        start = time.perf_counter()
        with block_type(path, seq) as data:
            for i in range(0, len(data), batch_size):
                indices = range(i, min(i + batch_size, len(data)))
                x, y = data.batch(indices, loaded.device)
                logits, loss = loaded.model(x, y)
                valid = y != IGNORE
                n = sum(data.valid_count(j) for j in indices)
                loss_sum += float(loss) * n
                correct += int(((logits.argmax(dim=-1) == y) & valid).sum())
                count += n
        sync(loaded.device)
        elapsed = max(time.perf_counter() - start, 1e-9)
    average = loss_sum / count
    if count != source["tokens"] - (0 if is_sft else 1) or not math.isfinite(average):
        raise ValueError("Invalid test token count or non-finite loss")
    extra = {"objective": OBJECTIVE, "examples": source["examples"],
             "skipped_overlength": source["skipped_overlength"]} if is_sft else {}
    return {**extra, "split": "test", "test_sha256": source["sha256"], "documents": source["documents"],
            "test_tokens": count, "test_loss": average, "perplexity": perplexity(average),
            "next_token_accuracy": correct / count, "sequence_length": seq,
            "batch_size": batch_size, "seconds": elapsed, "tokens_per_second": count / elapsed}


def benchmark(loaded, prompt, config, warmup=1, repeats=3):
    if type(warmup) is not int or not 0 <= warmup <= 20 or type(repeats) is not int or not 1 <= repeats <= 30:
        raise ValueError("Invalid benchmark warmup/repeats")
    ids = prompt_ids(loaded.tokenizer, prompt)
    for _ in range(warmup):
        generate_ids(loaded, ids, config, stop_on_eos=False)
    before = memory_status(loaded.device)
    samples = [generate_ids(loaded, ids, config, stop_on_eos=False) for _ in range(repeats)]
    after = memory_status(loaded.device)
    elapsed = sum(r["seconds"] for r in samples)
    total = sum(r["generated_tokens"] for r in samples)
    return {"warmup": warmup, "repeats": repeats, "prompt_tokens": len(ids),
            "generated_tokens_per_repeat": config.max_new_tokens, "total_generated_tokens": total,
            "seconds": elapsed, "tokens_per_second": total / elapsed,
            "median_first_token_seconds": statistics.median(r["first_token_seconds"] for r in samples),
            "median_run_seconds": statistics.median(r["seconds"] for r in samples),
            "memory_before": before, "memory_after": after,
            "sampling": asdict(config), "eos_suppressed": True}


def terminal_text(text):
    """Do not allow raw generated control sequences to operate the terminal."""
    return "".join(c if c in "\n\t" or not unicodedata.category(c).startswith("C")
                   else f"\\u{ord(c):04x}" for c in text)


def chat(loaded, config):
    if loaded.identity.get("objective") == OBJECTIVE:
        print("OutrixLM instruction demo (single-turn; experimental answers may be unreliable).")
        print("Commands: /exit, /reset. No conversation history is retained.")
        while True:
            try:
                message = input("You: ")
            except (EOFError, KeyboardInterrupt):
                print("\nSession ended.")
                return
            if message.strip() == "/exit":
                return
            if message.strip() == "/reset":
                print("No history to clear.")
                continue
            if not message.strip():
                continue
            try:
                print("OutrixLM:", terminal_text(respond(loaded, message, config)["text"]))
            except ValueError as exc:
                print(f"Input/generation error: {exc}")
    print("OutrixLM base-model completion demo (not instruction-tuned; output may be unreliable).")
    print("Commands: /reset, /exit. Conversation exists only in this session.")
    history = [BOS]
    rng = torch.Generator(device="cpu").manual_seed(config.seed)
    keep = max(loaded.model.config.context_length, config.repetition_window)
    while True:
        try:
            message = input("You: ")
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended.")
            return
        if message.strip() == "/exit":
            return
        if message.strip() == "/reset":
            history = [BOS]
            rng.manual_seed(config.seed)
            print("History cleared.")
            continue
        if not message.strip():
            continue
        try:
            turn = prompt_ids(loaded.tokenizer, f"User: {message}\nOutrixLM: ")[1:]
            history = (history + turn)[-keep:]
            result = generate_ids(loaded, history, config, rng)
            history = (history + result["token_ids"] + loaded.tokenizer.encode("\n"))[-keep:]
            print("OutrixLM:", terminal_text(result["text"]))
        except ValueError as exc:
            print(f"Input/generation error: {exc}")


def add_sampling(parser, *, benchmark_mode=False):
    parser.add_argument("--max-new-tokens", type=int, default=32 if benchmark_mode else 64)
    parser.add_argument("--temperature", type=float, default=0 if benchmark_mode else 0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.1)
    parser.add_argument("--repetition-window", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("generate", "respond", "chat", "evaluate", "benchmark"):
        sub = commands.add_parser(name)
        sub.add_argument("--checkpoint", required=True)
        sub.add_argument("--tokenizer", required=True)
        sub.add_argument("--device", choices=("cpu", "xpu", "cuda", "auto"), default="cpu")
        sub.add_argument("--fallback", action="store_true")
        sub.add_argument("--threads", type=int, default=8)
        if name != "evaluate":
            add_sampling(sub, benchmark_mode=name == "benchmark")
        if name in ("generate", "respond", "benchmark"):
            sub.add_argument("--prompt", required=True)
        if name == "evaluate":
            sub.add_argument("--dataset", required=True)
            sub.add_argument("--batch-size", type=int, default=1)
            sub.add_argument("--sequence-length", type=int)
        if name == "benchmark":
            sub.add_argument("--warmup", type=int, default=1)
            sub.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    old = torch.get_num_threads()
    try:
        if not 1 <= args.threads <= 64:
            raise ValueError("Threads must be in [1, 64]")
        torch.set_num_threads(args.threads)
        device = resolve_device(args.device, fallback=args.fallback)
        if args.command != "evaluate":
            config = SamplingConfig(**{key: getattr(args, key) for key in SamplingConfig.__dataclass_fields__})
        loaded = load_model(args.checkpoint, args.tokenizer, device)
        metadata = {"device": str(device), "requested_device": args.device,
                    "device_name": (getattr(torch, device.type).get_device_name(device)
                                    if device.type != "cpu" else "cpu"),
                    "checkpoint_sha256": loaded.checkpoint_sha256,
                    "tokenizer_sha256": loaded.identity["tokenizer_sha256"],
                    "threads": args.threads,
                    "checkpoint_step": loaded.step, "precision": "fp32",
                    "parameters": loaded.model.parameter_count(), "torch": str(torch.__version__)}
        if args.command == "chat":
            print(json.dumps(metadata))
            chat(loaded, config)
            return
        if args.command == "generate":
            result = generate_text(loaded, args.prompt, config)
        elif args.command == "respond":
            result = respond(loaded, args.prompt, config)
        elif args.command == "evaluate":
            result = evaluate(loaded, args.dataset, args.batch_size, args.sequence_length)
        else:
            result = benchmark(loaded, args.prompt, config, args.warmup, args.repeats)
        print(json.dumps({**metadata, **result}, indent=2, allow_nan=False))
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        parser.exit(1, f"Inference failed: {exc}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\nInference interrupted.\n")
    finally:
        torch.set_num_threads(old)


if __name__ == "__main__":
    main()
