from dataclasses import dataclass
from pathlib import Path
import yaml

@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = 4096
    context_length: int = 256
    n_layers: int = 4
    n_heads: int = 4
    d_model: int = 128
    dropout: float = 0.1

    def __post_init__(self):
        for name in ("vocab_size", "context_length", "n_layers", "n_heads", "d_model"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")

    @classmethod
    def load(cls, path: str | Path):
        with Path(path).open(encoding="utf-8") as handle:
            values = yaml.safe_load(handle)
        if not isinstance(values, dict):
            raise ValueError("Expected a configuration mapping")
        return cls(**values)

    def estimated_parameters(self):
        d = self.d_model
        return self.vocab_size*d + self.context_length*d + self.n_layers*(12*d*d+13*d) + 2*d
