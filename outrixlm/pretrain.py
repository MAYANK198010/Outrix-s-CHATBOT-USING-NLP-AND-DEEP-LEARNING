"""Persistent, verified token streams and workload planning for Phase 7."""
import argparse
import hashlib
from dataclasses import replace
import json
from pathlib import Path
import tempfile

from outrixlm.config import ModelConfig
from outrixlm.storage import publish_directory
from outrixlm.tokenizer import ByteBPE
from outrixlm.training_config import TrainingConfig
from outrixlm.training_data import sha256, tokenize_split

SPLITS = ("train", "validation")
CACHE_VERSION = 1


def dataset_manifest(dataset):
    manifest = json.loads((Path(dataset) / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Unsupported dataset manifest")
    return manifest


def tokenizer_info(tokenizer_path, manifest):
    tokenizer_path = Path(tokenizer_path)
    raw = tokenizer_path.read_bytes()
    payload = json.loads(raw)
    tokenizer = ByteBPE.from_dict(payload)
    if payload.get("stats", {}).get("training_split_sha256") != manifest["sha256"]["train"]:
        raise ValueError("Fit a fresh tokenizer on this dataset's train split before building the cache")
    return tokenizer, hashlib.sha256(raw).hexdigest()


def build_cache(dataset, tokenizer_path, output):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError("Choose a new token cache directory")
    manifest = dataset_manifest(dataset)
    tokenizer, tokenizer_hash = tokenizer_info(tokenizer_path, manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".pretrain-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        splits = {s: tokenize_split(dataset, s, tokenizer, stage / f"{s}.u16") for s in SPLITS}
        if any(splits[s]["sha256"] != manifest["sha256"][s]
               or splits[s]["documents"] != manifest["splits"][s] for s in SPLITS):
            raise ValueError("Dataset manifest changed during caching")
        if sha256(tokenizer_path) != tokenizer_hash:
            raise ValueError("Tokenizer changed during caching")
        metadata = {"version": CACHE_VERSION, "format": "little-endian uint16 BOS/EOS",
                    "tokenizer_sha256": tokenizer_hash, "vocab_size": tokenizer.vocab_size,
                    "splits": splits,
                    "stream_sha256": {s: sha256(stage / f"{s}.u16") for s in SPLITS}}
        (stage / "cache.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        if output.exists():
            raise FileExistsError("Choose a new token cache directory")
        publish_directory(stage, output)
    return metadata


def verify_cache(dataset, tokenizer_path, cache):
    """Read only training and validation; verify fingerprints without re-encoding."""
    manifest = dataset_manifest(dataset)
    tokenizer, tokenizer_hash = tokenizer_info(tokenizer_path, manifest)
    cache = Path(cache)
    metadata = json.loads((cache / "cache.json").read_text(encoding="utf-8"))
    if (metadata.get("version") != CACHE_VERSION or
            metadata.get("format") != "little-endian uint16 BOS/EOS" or
            metadata.get("tokenizer_sha256") != tokenizer_hash or
            metadata.get("vocab_size") != tokenizer.vocab_size):
        raise ValueError("Token cache version, format or tokenizer mismatch")
    splits = metadata["splits"]
    if set(splits) != set(SPLITS):
        raise ValueError("Token cache must contain train and validation only")
    for s in SPLITS:
        info = splits[s]
        path = cache / f"{s}.u16"
        if (not isinstance(info, dict) or set(info) != {"sha256", "documents", "tokens"}
                or type(info["tokens"]) is not int or info["tokens"] < 2
                or info["documents"] != manifest["splits"][s]
                or info["sha256"] != manifest["sha256"][s]
                or sha256(Path(dataset) / f"{s}.jsonl") != info["sha256"]
                or path.stat().st_size != 2 * info["tokens"]
                or sha256(path) != metadata["stream_sha256"][s]):
            raise ValueError(f"{s} token cache or dataset mismatch")
    return metadata


def plan(dataset, tokenizer_path, cache, model_config, profile):
    metadata = verify_cache(dataset, tokenizer_path, cache)
    model = replace(model_config, vocab_size=metadata["vocab_size"])
    if profile.sequence_length > model.context_length:
        raise ValueError("Training sequence exceeds model context")
    params = model.estimated_parameters()
    targets = metadata["splits"]["train"]["tokens"] - 1
    per_step = profile.batch_size * profile.sequence_length * profile.gradient_accumulation
    nominal = per_step * profile.max_steps
    return {"parameters": params, "actual_vocab_size": model.vocab_size,
            "context_length": model.context_length, "precision": profile.precision,
            "training_stream_targets": targets,
            "validation_targets": metadata["splits"]["validation"]["tokens"] - 1,
            "nominal_targets_per_step": per_step, "nominal_sampled_targets": nominal,
            "nominal_corpus_equivalents": nominal / targets,
            "fp32_weights_gradients_adam_bytes": params * 16,
            "estimated_checkpoint_tensor_bytes": params * 12,
            "token_cache_bytes": 2 * sum(v["tokens"] for v in metadata["splits"].values()),
            "minimum_available_ram_mb": profile.min_available_mb,
            "activation_checkpointing": profile.activation_checkpointing,
            "validation_sampling": "evenly-spread" if profile.validation_spread else "bounded-prefix",
            "early_stop_patience": profile.early_stop_patience,
            "notes": "Sampled with replacement; nominal targets exclude final-block padding. "
                     "Memory estimates omit activations, allocator, runtime, driver and OS; "
                     "validation evaluates a configured bounded subset."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("cache", "plan"):
        p = sub.add_parser(command)
        p.add_argument("--dataset", required=True)
        p.add_argument("--tokenizer", required=True)
        if command == "cache":
            p.add_argument("--output", required=True)
        else:
            p.add_argument("--token-cache", required=True)
            p.add_argument("--config", default="configs/nano-corpus.yaml")
            p.add_argument("--profile", default="configs/training/corpus-xpu.yaml")
    args = parser.parse_args()
    try:
        if args.command == "cache":
            result = build_cache(args.dataset, args.tokenizer, args.output)
        else:
            result = plan(args.dataset, args.tokenizer, args.token_cache,
                          ModelConfig.load(args.config), TrainingConfig.load(args.profile))
        print(json.dumps(result, indent=2))
    except (ValueError, KeyError, TypeError, OSError) as exc:
        parser.exit(1, f"Pretraining preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
