"""Validated training profiles, independent from hardware benchmark profiles."""
from dataclasses import asdict, dataclass
from pathlib import Path
import math

import yaml


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 1
    sequence_length: int = 64
    gradient_accumulation: int = 4
    max_steps: int = 100
    warmup_steps: int = 10
    learning_rate: float = 0.0003
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_every: int = 10
    eval_batches: int = 32
    checkpoint_every: int = 10
    log_every: int = 1
    threads: int = 8
    seed: int = 42
    precision: str = "fp32"
    deterministic: bool = True
    min_available_mb: int = 512
    activation_checkpointing: bool = False
    validation_spread: bool = False
    early_stop_patience: int = 0
    early_stop_min_delta: float = 0.0

    def __post_init__(self):
        for name in ("batch_size", "sequence_length", "gradient_accumulation",
                     "max_steps", "eval_every", "eval_batches", "checkpoint_every",
                     "log_every", "threads"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("warmup_steps", "seed", "min_available_mb", "early_stop_patience"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        if self.warmup_steps >= self.max_steps or self.seed >= 2**32:
            raise ValueError("warmup_steps must be below max_steps; seed must be below 2**32")
        for name in ("learning_rate", "min_lr_ratio", "weight_decay", "grad_clip", "early_stop_min_delta"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"Invalid {name}")
        if self.learning_rate <= 0 or self.grad_clip <= 0 or self.min_lr_ratio > 1:
            raise ValueError("Invalid learning rate, clipping or minimum LR ratio")
        if self.precision not in ("fp32", "bf16", "fp16") or type(self.deterministic) is not bool:
            raise ValueError("Invalid precision or deterministic setting")
        if type(self.activation_checkpointing) is not bool or type(self.validation_spread) is not bool:
            raise ValueError("Activation checkpointing and validation spread must be booleans")
        if self.early_stop_patience == 0 and self.early_stop_min_delta != 0:
            raise ValueError("Early stopping minimum delta requires positive patience")

    def identity(self):
        """Omit disabled new options so Phase 5–8 checkpoints remain resumable."""
        values = asdict(self)
        for name, default in (("activation_checkpointing", False), ("validation_spread", False),
                              ("early_stop_patience", 0), ("early_stop_min_delta", 0.0)):
            if values[name] == default:
                del values[name]
        return values

    @classmethod
    def load(cls, path):
        values = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        if not isinstance(values, dict):
            raise ValueError("Expected training profile mapping")
        return cls(**values)


def learning_rate(config, step):
    """LR for the upcoming 1-based optimizer update; schedule is resume-stable."""
    if not 1 <= step <= config.max_steps:
        raise ValueError("Step outside planned schedule")
    if step <= config.warmup_steps:
        return config.learning_rate * step / config.warmup_steps
    # The first update without warmup starts at the peak.
    start = max(1, config.warmup_steps)
    progress = (step - start) / max(1, config.max_steps - start)
    return config.learning_rate * (config.min_lr_ratio +
        (1 - config.min_lr_ratio) * (1 + math.cos(math.pi * progress)) / 2)
