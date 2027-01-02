"""Phase 8: local, single-turn supervised instruction fine-tuning."""
import argparse
import json
import pickle
import tempfile
from pathlib import Path

import torch

from outrixlm.instruction_data import OBJECTIVE, InstructionBlocks, manifest_info, prepare, tokenize_instructions
from outrixlm.inference import load_model, verify_evaluation_manifest
from outrixlm.train import train, validate
from outrixlm.training_config import TrainingConfig


def fine_tune(base_checkpoint, config, dataset, tokenizer, run_dir, device="cpu",
              fallback=False, resume=False, stop_after=None):
    base_checkpoint = Path(base_checkpoint).resolve()
    run_dir = Path(run_dir).resolve()
    if base_checkpoint.is_relative_to(run_dir):
        raise ValueError("Fine-tuning run directory must not contain the base checkpoint")
    # Use the secure, bounded inference loader; never restore the base optimizer/RNG.
    base = load_model(base_checkpoint, tokenizer, torch.device("cpu"))
    if base.identity.get("objective") is not None:
        raise ValueError("Use the original pretrained checkpoint as the SFT base")
    manifest, _ = manifest_info(dataset)
    if "mix" in manifest:
        mix = manifest["mix"]
        if (mix.get("sequence_length") != config.sequence_length or
                mix.get("tokenizer_sha256") != base.identity["tokenizer_sha256"]):
            raise ValueError("Curriculum requires the audited tokenizer and sequence length")
    return train(base.model.config, config, dataset, tokenizer, run_dir, device,
                 fallback, resume, stop_after, sft_base=base)


def compare(base_checkpoint, tuned_checkpoint, dataset, tokenizer, threads=4):
    """Compare base and tuned response loss on the exact same validation examples."""
    if type(threads) is not int or not 1 <= threads <= 64:
        raise ValueError("Threads must be in [1, 64]")
    old_threads = torch.get_num_threads()
    device = torch.device("cpu")
    try:
        torch.set_num_threads(threads)
        tuned = load_model(tuned_checkpoint, tokenizer, device)
        if tuned.identity.get("objective") != OBJECTIVE:
            raise ValueError("Expected an instruction-tuned checkpoint")
        verify_evaluation_manifest(tuned, dataset)
        base = load_model(base_checkpoint, tokenizer, device)
        if base.checkpoint_sha256 != tuned.identity["base_checkpoint_sha256"]:
            raise ValueError("Checkpoint does not match the recorded SFT base")
        sequence = tuned.identity["training"]["sequence_length"]
        with tempfile.TemporaryDirectory(prefix="outrix-sft-compare-") as temp:
            path = Path(temp) / "validation.u16"
            stats = tokenize_instructions(dataset, "validation", tuned.tokenizer, sequence, path)
            if stats["manifest_sha256"] != tuned.identity["instruction_manifest_sha256"]:
                raise ValueError("Instruction manifest changed during comparison")
            with InstructionBlocks(path, sequence) as data:
                config = TrainingConfig(sequence_length=sequence, batch_size=1,
                                        eval_batches=len(data), threads=threads)
                before = validate(base.model, data, config, device)
                after = validate(tuned.model, data, config, device)
        return {"split": "validation", "objective": OBJECTIVE,
                "base_checkpoint_sha256": base.checkpoint_sha256,
                "tuned_checkpoint_sha256": tuned.checkpoint_sha256,
                "base_checkpoint_step": base.step, "tuned_checkpoint_step": tuned.step,
                "sequence_length": sequence, "examples": stats["examples"],
                "skipped_overlength": stats["skipped_overlength"], "base": before, "tuned": after,
                "validation_loss_change": after["validation_loss"] - before["validation_loss"]}
    finally:
        torch.set_num_threads(old_threads)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("--manifest", required=True)
    prep.add_argument("--output", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--base-checkpoint", required=True)
    fit.add_argument("--dataset", required=True)
    fit.add_argument("--tokenizer", required=True)
    fit.add_argument("--run-dir", required=True)
    fit.add_argument("--profile", default="configs/training/sft-cpu.yaml")
    fit.add_argument("--device", choices=("cpu", "xpu", "cuda", "auto"), default="cpu")
    fit.add_argument("--fallback", action="store_true")
    fit.add_argument("--resume", action="store_true")
    fit.add_argument("--stop-after", type=int)
    comp = sub.add_parser("compare")
    comp.add_argument("--base-checkpoint", required=True)
    comp.add_argument("--checkpoint", required=True)
    comp.add_argument("--dataset", required=True)
    comp.add_argument("--tokenizer", required=True)
    comp.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            print(json.dumps(prepare(args.manifest, args.output), indent=2))
        elif args.command == "compare":
            print(json.dumps(compare(args.base_checkpoint, args.checkpoint, args.dataset,
                                     args.tokenizer, args.threads), indent=2, allow_nan=False))
        else:
            result = fine_tune(args.base_checkpoint, TrainingConfig.load(args.profile), args.dataset,
                               args.tokenizer, args.run_dir, args.device, args.fallback,
                               args.resume, args.stop_after)
            if result["status"] == "paused_low_memory":
                raise SystemExit(2)
    except KeyboardInterrupt:
        parser.exit(130, "Interrupted; resume from the last saved SFT update.\n")
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, EOFError, pickle.UnpicklingError) as exc:
        parser.exit(1, f"Instruction tuning failed: {exc}\n")


if __name__ == "__main__":
    main()
