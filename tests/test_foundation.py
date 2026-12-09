import pytest
import torch
from outrixlm.config import ModelConfig
from outrixlm.device import resolve_device

@pytest.mark.parametrize("name", ["nano", "mini", "base", "advanced"])
def test_config(name):
    config = ModelConfig.load(f"configs/{name}.yaml")
    assert config.estimated_parameters() > 0

@pytest.mark.parametrize("kwargs", [{"n_heads": 3}, {"n_heads": 0}, {"dropout": 1}, {"vocab_size": -1}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        ModelConfig(**kwargs)

def test_cpu():
    device = resolve_device()
    assert device.type == "cpu"
    assert torch.ones(2, device=device).sum().item() == 2

def test_invalid_device():
    with pytest.raises(ValueError):
        resolve_device("invalid")
