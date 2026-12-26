import hashlib
import json
from dataclasses import replace

import pytest
import torch

from outrixlm import acquire, scale
from outrixlm.config import ModelConfig
from outrixlm.instruction_data import prepare as prepare_instructions
from outrixlm.instruction_scale import generate, example
from outrixlm.model import OutrixLM
from outrixlm.tokenizer import ByteBPE, balanced_training_texts
from outrixlm.train import train, validation_indices
from outrixlm.training_config import TrainingConfig


def test_expanded_registry_preserves_original():
    assert len(acquire.SOURCES) == 3
    expanded = acquire.COLLECTIONS["nano-v2"]
    assert len(expanded) == 32 and len({s.id for s in expanded}) == 32
    assert expanded[:2] == acquire.SOURCES[:2]
    assert all(len(s.revision) == 40 and len(s.license_sha256) == 64 for s in expanded)
    assert all(s.license_sha256 == acquire.STANDARD_LICENSE for s in expanded if s.category == "english")
    assert acquire.selected("backtracking/sample.py", expanded[-1])
    assert not acquire.selected("backtracking/sample.py", acquire.SOURCES[-1])
    assert not acquire.selected("ciphers/sample.py", expanded[-1])
    assert not acquire.selected("web_programming/sample.py", expanded[-1])


def write_dataset(directory, rows):
    directory.mkdir()
    hashes, counts = {}, {}
    for split, content in rows.items():
        raw = "".join(json.dumps(r) + "\n" for r in content).encode()
        (directory / f"{split}.jsonl").write_bytes(raw)
        hashes[split], counts[split] = hashlib.sha256(raw).hexdigest(), len(content)
    (directory / "manifest.json").write_text(json.dumps({"schema_version":1, "sha256":hashes,
                                                          "splits":counts}), encoding="utf-8")
    return directory


def test_balanced_fit_interleaves_and_verifies(tmp_path):
    dataset = write_dataset(tmp_path / "dataset", {"train": [
        {"text":"english1", "category":"english"}, {"text":"english2", "category":"english"},
        {"text":"english3", "category":"english"}, {"text":"python1", "category":"programming"},
        {"text":"python2", "category":"programming"}]})
    assert list(balanced_training_texts(dataset)) == ["english1", "python1", "english2", "python2", "english3"]
    with (dataset / "train.jsonl").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="hash"):
        list(balanced_training_texts(dataset))
    single = write_dataset(tmp_path / "single", {"train":[{"text":"english", "category":"english"}]})
    with pytest.raises(ValueError, match="both"):
        list(balanced_training_texts(single))


def test_new_configs_and_legacy_identity():
    old = TrainingConfig()
    assert not set(("activation_checkpointing", "validation_spread", "early_stop_patience",
                    "early_stop_min_delta")) & old.identity().keys()
    assert replace(old, activation_checkpointing=True).identity()["activation_checkpointing"] is True
    for name in ("nano-v2", "nano-v2-large"):
        model = ModelConfig.load(f"configs/{name}.yaml")
        assert 5_000_000 <= model.estimated_parameters() <= 10_000_000
        assert model.estimated_parameters() == OutrixLM(model).parameter_count()
    for kwargs in ({"early_stop_patience":-1}, {"early_stop_min_delta":0.1},
                   {"activation_checkpointing":1}, {"validation_spread":"yes"}):
        with pytest.raises(ValueError):
            replace(old, **kwargs)
    for name in ("nano-v2-cpu", "nano-v2-xpu", "nano-v2-sft-cpu"):
        config = TrainingConfig.load(f"configs/training/{name}.yaml")
        assert config.min_available_mb == 1024 and config.early_stop_patience > 0


def test_spread_deterministic_and_bounded():
    assert list(validation_indices(100, 4, True)) == [0, 33, 66, 99]
    assert list(validation_indices(3, 20, True)) == [0,1,2]
    assert list(validation_indices(100, 4)) == [0,1,2,3]
    assert list(validation_indices(5,1,True)) == [0]


def tiny_model():
    return ModelConfig(vocab_size=260, context_length=16, n_layers=1, n_heads=2, d_model=16, dropout=0.1)


def test_activation_checkpointing_preserves_gradients():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        a = OutrixLM(tiny_model())
        b = OutrixLM(tiny_model())
        b.load_state_dict(a.state_dict())
        b.activation_checkpointing = True
        x = torch.arange(8).view(1,8)
        y = x + 1
        for model in (a,b):
            torch.manual_seed(42)
            _, loss = model(x,y)
            loss.backward()
        for pa,pb in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(pa.grad, pb.grad)
        assert a.state_dict().keys() == b.state_dict().keys()
    finally:
        torch.set_num_threads(old)


def test_early_stop_resume_keeps_best(tmp_path, monkeypatch):
    import importlib
    module = importlib.import_module("outrixlm.train")
    corpus = write_dataset(tmp_path / "data", {"train":[{"text":"abc " * 10}],
                                               "validation":[{"text":"def " * 10}]})
    tok = tmp_path / "tok.json"
    ByteBPE().save(tok)
    cfg = TrainingConfig(sequence_length=8, max_steps=6, warmup_steps=1, gradient_accumulation=1,
                         threads=1, min_available_mb=0, eval_every=1, checkpoint_every=1,
                         early_stop_patience=2, early_stop_min_delta=0.01, activation_checkpointing=True,
                         validation_spread=True)
    losses = iter([3.0, 3.1, 3.2])
    def fake_validate(*args):
        return {"validation_loss":next(losses), "perplexity":20.0, "validation_tokens":10}
    monkeypatch.setattr(module, "validate", fake_validate)
    run = tmp_path / "run"
    assert train(tiny_model(), cfg, corpus, tok, run, stop_after=2)["status"] == "paused"
    assert train(tiny_model(), cfg, corpus, tok, run, resume=True)["status"] == "early_stopped"
    latest = torch.load(run / "latest.pt", weights_only=True, map_location="cpu")
    best = torch.load(run / "best.pt", weights_only=True, map_location="cpu")
    assert latest["step"] == 3 and best["step"] == 1
    assert latest["early_stop"]["bad_evals"] == 2
    assert train(tiny_model(), cfg, corpus, tok, run, resume=True)["step"] == 3


def test_benchmark_and_memory_guard(monkeypatch):
    cfg = TrainingConfig(sequence_length=8, max_steps=4, warmup_steps=1, gradient_accumulation=1,
                         threads=1, min_available_mb=0, activation_checkpointing=True)
    result = scale.benchmark(tiny_model(), cfg, steps=2, warmup=1)
    assert result["status"] == "completed" and result["measured_steps"] == 2
    assert result["measured_tokens"] == 16 and result["tokens_per_second"] > 0
    monkeypatch.setattr(scale, "memory_status", lambda device: {"available_bytes":1, "rss_bytes":2})
    paused = scale.benchmark(tiny_model(), replace(cfg, min_available_mb=1024), steps=2, warmup=1)
    assert paused["status"] == "paused_low_memory" and paused["measured_steps"] == 0
    assert paused["tokens_per_second"] is None


def test_synthetic_practice_and_disjoint_splits(tmp_path):
    raw = tmp_path / "raw"
    report = generate(raw, starter_manifest="data/instruction_examples/sources.json")
    assert report["generated_examples"] == 6000
    prepared = tmp_path / "prepared"
    result = prepare_instructions(raw / "sources.json", prepared)
    assert result["counts"]["accepted"] == 6092
    assert result["splits"] == {"train":5068, "validation":512, "test":512}
    groups = [{json.loads(l)["group"] for l in (prepared / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()}
              for s in ("train", "validation", "test")]
    assert not groups[0] & groups[1] and not groups[0] & groups[2] and not groups[1] & groups[2]
    with pytest.raises(FileExistsError):
        generate(raw)
    assert example(0)["assistant"] == "11 + 2 = 13."
    assert example(2)["assistant"] == f"13 times 36 equals 468."
    other = tmp_path / "other"
    generate(other)
    assert (other / "practice.jsonl").read_bytes() == (raw / "practice.jsonl").read_bytes()
