import json
from dataclasses import replace

import pytest
import torch

from outrixlm import inference
from outrixlm.config import ModelConfig
from outrixlm.device import probe_device
from outrixlm.instruction_data import (MASK, OBJECTIVE, TEMPLATE, InstructionBlocks,
                                        encode_example, prepare,
                                        prompt_text, tokenize_instructions)
from outrixlm.inference import SamplingConfig, evaluate, load_model, respond
from outrixlm.sft import compare, fine_tune
from outrixlm.tokenizer import BOS, EOS, PAD, ByteBPE
from outrixlm.train import train
from outrixlm.training_config import TrainingConfig
from outrixlm.training_data import IGNORE, sha256


def row(split, group, user, assistant):
    return dict(split=split, group=group, user=user, assistant=assistant)


def source(tmp, rows):
    tmp.mkdir()
    path = tmp / "source.jsonl"
    path.write_bytes("".join(json.dumps(r) + "\n" for r in rows).encode())
    manifest = tmp / "sources.json"
    manifest.write_text(json.dumps([dict(id="original", path=path.name, license="CC0-1.0",
        origin="Original test examples", attribution="Test contributors", license_evidence="Local CC0 notice",
        reviewed=True, sha256=sha256(path))]), encoding="utf-8")
    return manifest


@pytest.fixture
def instructions(tmp_path):
    rows = [row("train", "greet", "Hello", "Hi"), row("train", "math", "Add 2 and 2", "4"),
            row("validation", "color", "Name a color", "Blue"), row("test", "animal", "Name an animal", "Cat")]
    manifest = source(tmp_path / "raw", rows)
    directory = tmp_path / "instructions"
    prepare(manifest, directory)
    return directory


def test_starter_and_no_overwrite(tmp_path):
    out = tmp_path / "starter"
    report = prepare("data/instruction_examples/sources.json", out)
    assert report["splits"] == {"train": 68, "validation": 12, "test": 12}
    assert report["counts"]["accepted"] == 92
    with pytest.raises(FileExistsError):
        prepare("data/instruction_examples/sources.json", out)


def test_privacy_and_duplicates(tmp_path):
    rows = [row("train", "greet", "Hello", "Hi"), row("train", "other", "hello", "Hi"),
            row("train", "privacy", "Email me", "name@example.com"),
            row("train", "privacy", "User: hidden", "No"),
            row("validation", "color", "Name a color", "Blue"), row("test", "animal", "Name an animal", "Cat")]
    report = prepare(source(tmp_path / "raw", rows), tmp_path / "prepared")
    assert report["counts"] == {"read": 6, "accepted": 3, "duplicate": 1, "privacy_rejected": 1, "invalid": 1}


@pytest.mark.parametrize("extra,reason", [
    (row("test", "greet", "New question", "New answer"), "group"),
    (row("test", "different", "HELLO", "Hi"), "Duplicate"),
    (row("train", "greet", "Hello", "Different"), "conflicting"),
])
def test_leakage_rejected(tmp_path, extra, reason):
    manifest = source(tmp_path / "raw", [row("train", "greet", "Hello", "Hi"), extra,
        row("validation", "val", "Val", "Yes"), row("test", "test", "Test", "No")])
    out = tmp_path / "prepared"
    with pytest.raises(ValueError, match=reason):
        prepare(manifest, out)
    assert not out.exists()


def test_unreviewed_and_tampered_source(tmp_path):
    manifest = source(tmp_path / "raw", [row("train", "greet", "Hello", "Hi")])
    values = json.loads(manifest.read_text())
    values[0]["reviewed"] = False
    manifest.write_text(json.dumps(values))
    with pytest.raises(ValueError, match="reviewed"):
        prepare(manifest, tmp_path / "a")
    values[0]["reviewed"] = True
    manifest.write_text(json.dumps(values))
    (manifest.parent / "source.jsonl").write_text("tampered")
    with pytest.raises(ValueError, match="hash"):
        prepare(manifest, tmp_path / "b")


def test_exact_shift_and_mask():
    # Merge a space with 'H'; separate answer encoding must prevent a boundary merge.
    tok = ByteBPE([(32, 72)])
    record = row("train", "greet", "Hello", "Hi")
    prefix = tok.encode(prompt_text("Hello"), bos=True)
    answer = tok.encode("Hi", eos=True)
    x, y, n = encode_example(tok, record, 64)
    assert x[:len(prefix)].tolist() == prefix
    assert prefix[0] == BOS and answer[-1] == EOS
    assert y[:len(prefix)-1].tolist() == [MASK] * (len(prefix)-1)
    assert y[len(prefix)-1:len(prefix)+len(answer)-1].tolist() == answer
    assert n == len(answer)
    assert (x[len(prefix)+len(answer)-1:] == PAD).all()
    assert (y[len(prefix)+len(answer)-1:] == MASK).all()
    assert encode_example(tok, record, 4) is None


def test_disk_blocks_and_test_opt_in(instructions, tmp_path):
    tok = ByteBPE()
    path = tmp_path / "data.u16"
    stats = tokenize_instructions(instructions, "train", tok, 64, path)
    with InstructionBlocks(path, 64) as blocks:
        assert len(blocks) == 2
        x, y = blocks.batch([0, 1], "cpu")
        assert x.shape == y.shape == (2,64) and x.dtype == y.dtype == torch.long
        assert sum(blocks.valid_count(i) for i in range(len(blocks))) == stats["tokens"]
        assert (y != IGNORE).sum().item() == stats["tokens"]
    with pytest.raises(ValueError, match="test"):
        tokenize_instructions(instructions, "test", tok, 64, tmp_path / "blocked")
    stats = tokenize_instructions(instructions, "test", tok, 64, tmp_path / "test", allow_test=True)
    assert stats["examples"] == 1 and stats["tokens"] == len(tok.encode("Cat", eos=True))
    with (instructions / "train.jsonl").open("ab") as stream:
        stream.write((instructions / "train.jsonl").read_bytes().splitlines()[0] + b"\n")
    with pytest.raises(ValueError, match="hash"):
        tokenize_instructions(instructions, "train", tok, 64, tmp_path / "mismatch")


def test_overlength_is_reported(tmp_path):
    manifest = source(tmp_path / "raw", [
        row("train", "long", "Long question " * 30, "Answer"), row("train", "short", "Hi", "Hello"),
        row("validation", "val", "Val", "Yes"), row("test", "test", "Test", "No")])
    directory = tmp_path / "prepared"
    prepare(manifest, directory)
    stats = tokenize_instructions(directory, "train", ByteBPE(), 64, tmp_path / "out")
    assert stats["documents"] == 2 and stats["examples"] == stats["skipped_overlength"] == 1
    with pytest.raises(ValueError, match="No examples fit"):
        tokenize_instructions(directory, "train", ByteBPE(), 4, tmp_path / "short")


@pytest.fixture
def base(tmp_path):
    # A genuine pretrained checkpoint, created through Phase 5, not a mock format.
    directory = tmp_path / "base-data"
    directory.mkdir()
    hashes, counts = {}, {}
    for split in ("train", "validation"):
        path = directory / f"{split}.jsonl"
        texts = ["Hello world. " * 3, "A function returns a value."] if split == "train" else ["A held out example."]
        path.write_bytes("".join(json.dumps({"text": t}) + "\n" for t in texts).encode())
        hashes[split], counts[split] = sha256(path), len(texts)
    (directory / "manifest.json").write_text(json.dumps(dict(schema_version=1, sha256=hashes, splits=counts)))
    tok = tmp_path / "tokenizer.json"
    ByteBPE().save(tok)
    config = TrainingConfig(sequence_length=64, batch_size=1, gradient_accumulation=1,
                            max_steps=3, warmup_steps=1, threads=1, eval_every=1,
                            checkpoint_every=1, min_available_mb=0)
    run = tmp_path / "base"
    train(ModelConfig(context_length=128, n_layers=1, n_heads=2, d_model=16, dropout=0.1),
          config, directory, tok, run)
    return run / "best.pt", tok, replace(config, max_steps=4, gradient_accumulation=2, eval_every=2)


def checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def test_sft_end_to_end_and_resume(base, instructions, tmp_path):
    ckpt, tok, config = base
    base_hash = sha256(ckpt)
    # Training is forbidden from reading test contents.
    test_file = instructions / "test.jsonl"
    original = test_file.read_bytes()
    test_file.unlink()
    full, resumed = tmp_path / "full", tmp_path / "resumed"
    fine_tune(ckpt, config, instructions, tok, full)
    paused = fine_tune(ckpt, config, instructions, tok, resumed, stop_after=2)
    assert paused["status"] == "paused"
    result = fine_tune(ckpt, config, instructions, tok, resumed, resume=True)
    assert result["step"] == 4 and result["status"] == "completed"
    a, b = checkpoint(full / "latest.pt"), checkpoint(resumed / "latest.pt")
    assert a["identity"] == b["identity"]
    assert a["identity"]["objective"] == OBJECTIVE
    assert a["identity"]["base_checkpoint_sha256"] == base_hash == sha256(ckpt)
    assert a["step"] == b["step"] and a["tokens_seen"] == b["tokens_seen"]
    for name, tensor in a["model"].items():
        assert torch.equal(tensor, b["model"][name])
    assert any(not torch.equal(tensor, checkpoint(ckpt)["model"][name]) for name, tensor in a["model"].items())
    assert all(float(state["step"]) == 4 for state in a["optimizer"]["state"].values())
    assert (resumed / "best.pt").exists()
    with pytest.raises(ValueError, match="identity mismatch"):
        fine_tune(ckpt, replace(config, learning_rate=0.01), instructions, tok, resumed, resume=True)
    comparison = compare(ckpt, resumed / "best.pt", instructions, tok, threads=1)
    assert comparison["base"]["validation_tokens"] == comparison["tuned"]["validation_tokens"]
    assert comparison["examples"] == 1
    test_file.write_bytes(original)
    model = load_model(resumed / "best.pt", tok, torch.device("cpu"))
    metrics = evaluate(model, instructions)
    assert metrics["objective"] == OBJECTIVE and metrics["test_tokens"] == 4
    assert metrics["examples"] == 1 and metrics["test_loss"] > 0
    assert 0 <= metrics["next_token_accuracy"] <= 1
    with pytest.raises(ValueError, match="sequence length"):
        evaluate(model, instructions, sequence_length=32)
    with test_file.open("ab") as stream:
        stream.write(original)
    with pytest.raises(ValueError, match="hash"):
        evaluate(model, instructions)


def test_base_protected_and_wrong_tokenizer(base, instructions, tmp_path):
    ckpt, tok, config = base
    with pytest.raises(ValueError, match="base checkpoint"):
        fine_tune(ckpt, config, instructions, tok, ckpt.parent)
    other = tmp_path / "other.json"
    ByteBPE([(97,98)]).save(other)
    with pytest.raises(ValueError, match="Tokenizer SHA"):
        fine_tune(ckpt, config, instructions, other, tmp_path / "bad")
    with pytest.raises(ValueError, match="requires"):
        respond(load_model(ckpt, tok, torch.device("cpu")), "Hi", SamplingConfig())


def test_respond_template(base, instructions, tmp_path, monkeypatch):
    ckpt, tok, config = base
    run = tmp_path / "sft"
    fine_tune(ckpt, config, instructions, tok, run, stop_after=2)
    loaded = load_model(run / "best.pt", tok, torch.device("cpu"))
    def fake(model, ids, config):
        assert ids == loaded.tokenizer.encode(prompt_text("Hello"), bos=True)
        assert config.max_new_tokens <= 64 - len(ids) + 1
        return {"text": "Hi"}
    monkeypatch.setattr(inference, "generate_ids", fake)
    result = respond(loaded, "Hello", SamplingConfig(max_new_tokens=100))
    assert result["template"] == TEMPLATE and result["text"] == "Hi"
    assert result["effective_max_new_tokens"] < 100
    with pytest.raises(ValueError, match="window"):
        respond(loaded, "x"*100, SamplingConfig())


@pytest.mark.parametrize("device", ["xpu", "cuda"])
def test_sft_accelerator_if_available(device, base, instructions, tmp_path):
    if not probe_device(device):
        pytest.skip(f"{device} compute unavailable")
    ckpt, tok, config = base
    run = tmp_path / device
    result = fine_tune(ckpt, replace(config, deterministic=False), instructions, tok, run,
                       device=device, stop_after=2)
    assert result["step"] == 2
    model = load_model(run / "best.pt", tok, torch.device("cpu"))
    assert model.identity["device"] == device
    assert evaluate(model, instructions)["test_tokens"] == 4
