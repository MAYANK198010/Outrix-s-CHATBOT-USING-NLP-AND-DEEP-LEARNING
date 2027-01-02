import hashlib
import json
import math
import subprocess
from dataclasses import replace

import numpy as np
import pytest
import torch

from outrixlm.config import ModelConfig
from outrixlm.device import probe_device
from outrixlm.tokenizer import BOS, EOS, PAD, ByteBPE
from outrixlm.train import (CpuBF16Unavailable, atomic_save, check_precision,
                            load_checkpoint, low_memory, probe_windows_cpu_bf16, train)
from outrixlm.training_config import TrainingConfig, learning_rate
from outrixlm.training_data import IGNORE, TokenBlocks, tokenize_split


@pytest.fixture
def corpus(tmp_path):
    directory = tmp_path / "data"
    directory.mkdir()
    hashes, counts = {}, {}
    for split, texts in {"train": ["abc def", "hello world", "repeat"] * 3,
                         "validation": ["held out", "abc"]}.items():
        raw = "".join(json.dumps({"text": t}) + "\n" for t in texts).encode()
        (directory / f"{split}.jsonl").write_bytes(raw)
        hashes[split] = hashlib.sha256(raw).hexdigest()
        counts[split] = len(texts)
    # Deliberately no test file: it must never be read.
    (directory / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "sha256": hashes, "splits": counts}))
    tokenizer = tmp_path / "tokenizer.json"
    ByteBPE().save(tokenizer)
    return directory, tokenizer


@pytest.fixture
def setup():
    return (ModelConfig(context_length=8, n_layers=1, n_heads=2, d_model=16, dropout=0.2),
            TrainingConfig(sequence_length=8, batch_size=2, gradient_accumulation=2,
                           max_steps=4, warmup_steps=1, threads=1, eval_every=2,
                           checkpoint_every=2, min_available_mb=0))


def test_tokenize_and_shift(corpus, tmp_path):
    directory, tokenizer_path = corpus
    path = tmp_path / "tokens.u16"
    t = ByteBPE.load(tokenizer_path)
    stats = tokenize_split(directory, "validation", t, path)
    expected = [BOS, *b"held out", EOS, BOS, *b"abc", EOS]
    assert np.fromfile(path, dtype="<u2").tolist() == expected
    assert stats["tokens"] == len(expected)
    with TokenBlocks(path, 8) as data:
        assert len(data) == 2
        all_targets = []
        for i in range(len(data)):
            x, y = data.block(i)
            n = data.valid_count(i)
            assert x[:n].tolist() == expected[i*8:i*8+n]
            assert torch.all(x[n:] == PAD)
            assert torch.all(y[n:] == IGNORE)
            all_targets.extend(y[:n].tolist())
        assert all_targets == expected[1:]
        x, y = data.batch([0, 1], torch.device("cpu"))
        assert x.shape == y.shape == (2, 8)
        assert x.dtype == y.dtype == torch.long


def test_hash_mismatch(corpus, tmp_path):
    directory, tokenizer_path = corpus
    with (directory / "train.jsonl").open("ab") as f:
        f.write(b'{"text":"tampered"}\n')
    with pytest.raises(ValueError, match="hash"):
        tokenize_split(directory, "train", ByteBPE.load(tokenizer_path), tmp_path / "bad.u16")


def test_empty_split(corpus, tmp_path):
    directory, tokenizer_path = corpus
    (directory / "validation.jsonl").write_bytes(b"")
    manifest = json.loads((directory / "manifest.json").read_text())
    manifest["sha256"]["validation"] = hashlib.sha256(b"").hexdigest()
    manifest["splits"]["validation"] = 0
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="empty"):
        tokenize_split(directory, "validation", ByteBPE.load(tokenizer_path), tmp_path / "empty.u16")


def test_scheduler():
    c = TrainingConfig(max_steps=6, warmup_steps=2)
    rates = [learning_rate(c, i) for i in range(1, 7)]
    assert rates[0] == pytest.approx(c.learning_rate / 2)
    assert rates[1] == c.learning_rate
    assert rates[1:] == sorted(rates[1:], reverse=True)
    assert rates[-1] == pytest.approx(c.learning_rate * c.min_lr_ratio)
    c = replace(c, warmup_steps=0)
    assert learning_rate(c, 1) == c.learning_rate


@pytest.mark.parametrize("kwargs", [{"batch_size": 0}, {"warmup_steps": 100},
                                     {"precision": "int8"}, {"learning_rate": math.nan},
                                     {"gradient_accumulation": True}, {"min_available_mb": -1}])
def test_config_validation(kwargs):
    with pytest.raises(ValueError):
        TrainingConfig(**kwargs)


@pytest.mark.parametrize("name", ["cpu", "xpu", "cuda", "smoke"])
def test_profile(name):
    assert TrainingConfig.load(f"configs/training/{name}.yaml").batch_size > 0


def load(path):
    return torch.load(path, weights_only=True, map_location="cpu")


def assert_same(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    elif isinstance(a, dict):
        assert a.keys() == b.keys()
        for key in a:
            assert_same(a[key], b[key])
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert_same(x, y)
    else:
        assert a == b


def test_train_and_exact_resume(corpus, setup, tmp_path):
    model, config = setup
    directory, tokenizer = corpus
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    train(model, config, directory, tokenizer, full)
    result = train(model, config, directory, tokenizer, resumed, stop_after=3)
    assert result["status"] == "paused" and result["step"] == 3
    result = train(model, config, directory, tokenizer, resumed, resume=True)
    assert result["status"] == "completed" and result["step"] == config.max_steps
    a, b = load(full / "latest.pt"), load(resumed / "latest.pt")
    assert_same(a, b)  # dropout, sampler, AdamW, model, counters and RNG all match
    assert (resumed / "best.pt").exists()
    assert a["identity"]["model"]["vocab_size"] == 260
    events = [json.loads(line) for line in (resumed / "metrics.jsonl").read_text().splitlines()]
    last = [e for e in events if e["event"] == "step"][-1]
    assert last["validation_tokens"] == 14
    assert last["perplexity"] == pytest.approx(math.exp(last["validation_loss"]))
    assert last["tokens_per_second"] > 0 and last["eta_seconds"] == 0
    assert math.isfinite(last["loss"]) and last["grad_norm"] >= 0
    assert not list(tmp_path.glob(".tokens-*"))


def test_resume_rejects_changes(corpus, setup, tmp_path):
    model, config = setup
    directory, tokenizer = corpus
    run = tmp_path / "run"
    train(model, config, directory, tokenizer, run, stop_after=1)
    with pytest.raises(ValueError, match="identity mismatch"):
        train(model, replace(config, learning_rate=0.01), directory, tokenizer, run, resume=True)
    with pytest.raises(FileExistsError):
        train(model, config, directory, tokenizer, run)
    with pytest.raises(ValueError, match="context"):
        train(model, replace(config, sequence_length=9), directory, tokenizer, tmp_path / "too-long")


def test_checkpoint_atomic_and_version(tmp_path, monkeypatch):
    path = tmp_path / "latest.pt"
    atomic_save({"version": 1, "identity": {}, "step": 2}, path)
    assert load_checkpoint(path, {})["step"] == 2

    def fail(*args, **kwargs):
        raise OSError("simulated write failure")

    monkeypatch.setattr(torch, "save", fail)
    with pytest.raises(OSError):
        atomic_save({"step": 3}, path)
    assert load_checkpoint(path, {})["step"] == 2
    assert list(tmp_path.iterdir()) == [path]


def test_low_memory(setup):
    _, config = setup
    guarded = replace(config, min_available_mb=512)
    assert low_memory({"available_bytes": 1024}, guarded)
    assert not low_memory({"available_bytes": 1024**3}, guarded)
    with pytest.raises(ValueError, match="requirements-hardware"):
        low_memory({"available_bytes": None}, guarded)
    assert not low_memory({"available_bytes": None}, config)


def test_cpu_fp16_rejected():
    with pytest.raises(ValueError, match="CPU FP16"):
        check_precision(torch.device("cpu"), "fp16")


def test_cpu_bf16(corpus, setup, tmp_path):
    model, config = setup
    directory, tokenizer = corpus
    try:
        result = train(model, replace(config, precision="bf16"), directory, tokenizer,
                       tmp_path / "bf16", stop_after=1)
    except CpuBF16Unavailable as exc:
        pytest.skip(str(exc))
    assert result["step"] == 1


@pytest.mark.parametrize("returncode", [0, 0xC000001D])
def test_windows_bf16_native_probe(monkeypatch, returncode):
    def run(args, **kwargs):
        assert args[1] == "-c" and kwargs["timeout"] == 60
        assert kwargs["check"] is False
        return subprocess.CompletedProcess(args, returncode)

    monkeypatch.setattr(subprocess, "run", run)
    if returncode:
        with pytest.raises(CpuBF16Unavailable, match="use fp32"):
            probe_windows_cpu_bf16()
    else:
        probe_windows_cpu_bf16()


@pytest.mark.parametrize("device", ["xpu", "cuda"])
def test_accelerator_if_available(device, corpus, setup, tmp_path):
    if not probe_device(device):
        pytest.skip(f"{device} compute unavailable")
    model, config = setup
    directory, tokenizer = corpus
    run = tmp_path / device
    config = replace(config, deterministic=False)
    train(model, config, directory, tokenizer, run, requested=device, stop_after=1)
    result = train(model, config, directory, tokenizer, run, requested=device, resume=True, stop_after=2)
    assert result["step"] == 2
    assert load(run / "latest.pt")["identity"]["device"] == device


def test_memory_pause_leaves_finished_checkpoint(corpus, setup, tmp_path, monkeypatch):
    import importlib
    module = importlib.import_module("outrixlm.train")
    model, config = setup
    directory, tokenizer = corpus
    run = tmp_path / "guard"
    config = replace(config, min_available_mb=512)
    calls = 0

    def status(device):
        nonlocal calls
        calls += 1
        return {"available_bytes": 1024**3 if calls <= 3 else 1}

    monkeypatch.setattr(module, "memory_status", status)
    result = train(model, config, directory, tokenizer, run)
    assert result == {"step": 1, "status": "paused_low_memory"}
    assert load(run / "latest.pt")["step"] == 1


def test_accumulation_matches_large_batch(corpus, setup, tmp_path):
    model, config = setup
    directory, tokenizer = corpus
    model = replace(model, dropout=0.0)
    a, b = tmp_path / "micro", tmp_path / "large"
    train(model, config, directory, tokenizer, a, stop_after=1)
    train(model, replace(config, batch_size=4, gradient_accumulation=1),
          directory, tokenizer, b, stop_after=1)
    x, y = load(a / "latest.pt"), load(b / "latest.pt")
    assert x["tokens_seen"] == y["tokens_seen"]
    for name, tensor in x["model"].items():
        torch.testing.assert_close(tensor, y["model"][name], atol=3e-6, rtol=1e-4)
