import hashlib
import json
import math
from dataclasses import replace

import pytest
import torch

from outrixlm.config import ModelConfig
from outrixlm.device import probe_device
from outrixlm.inference import (LoadedModel, SamplingConfig, benchmark, chat, evaluate,
                                generate_ids, generate_text, load_model, prompt_ids,
                                sample_next, terminal_text)
from outrixlm.model import OutrixLM
from outrixlm.tokenizer import BOS, EOS, PAD, UNK, ByteBPE
from outrixlm.train import train
from outrixlm.training_config import TrainingConfig
from outrixlm.training_data import sha256, tokenize_split


@pytest.fixture(autouse=True)
def threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(old)


@pytest.fixture
def artifacts(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    hashes, docs = {}, {}
    for split, texts in {"train": ["alpha beta", "delta", "learning"],
                         "validation": ["validation only"], "test": ["xyz", "hello"]}.items():
        raw = "".join(json.dumps({"text": text}) + "\n" for text in texts).encode()
        (data / f"{split}.jsonl").write_bytes(raw)
        hashes[split] = hashlib.sha256(raw).hexdigest()
        docs[split] = len(texts)
    (data / "manifest.json").write_text(json.dumps({
        "schema_version": 1, "sha256": hashes, "splits": docs}))
    tokenizer = tmp_path / "tokenizer.json"
    ByteBPE().save(tokenizer)
    model = ModelConfig(context_length=8, n_layers=1, n_heads=2, d_model=16, dropout=0.2)
    config = TrainingConfig(sequence_length=4, batch_size=1, gradient_accumulation=1,
                            max_steps=2, warmup_steps=1, eval_every=1,
                            checkpoint_every=1, threads=1, min_available_mb=0)
    run = tmp_path / "run"
    train(model, config, data, tokenizer, run)
    return run / "best.pt", tokenizer, data


def test_load_exact_weights_and_read_only(artifacts):
    checkpoint, tokenizer, _ = artifacts
    previous = sha256(checkpoint)
    loaded = load_model(checkpoint, tokenizer, torch.device("cpu"))
    saved = torch.load(checkpoint, weights_only=True, map_location="cpu")
    assert not loaded.model.training
    assert all(not p.requires_grad for p in loaded.model.parameters())
    for k, weight in loaded.model.state_dict().items():
        assert torch.equal(weight, saved["model"][k])
    assert loaded.model.tokens.weight is loaded.model.head.weight
    assert loaded.step == saved["step"] and sha256(checkpoint) == previous


def test_wrong_tokenizer_rejected(artifacts, tmp_path):
    checkpoint, _, _ = artifacts
    another = tmp_path / "another.json"
    ByteBPE().save(another, stats={"different": True})
    with pytest.raises(ValueError, match="SHA-256"):
        load_model(checkpoint, another, torch.device("cpu"))


@pytest.mark.parametrize("kind", ["version", "step", "shape", "nonfinite", "keys", "tied", "vocab"])
def test_invalid_checkpoint(artifacts, tmp_path, kind):
    checkpoint, tokenizer, _ = artifacts
    state = torch.load(checkpoint, weights_only=True, map_location="cpu")
    if kind == "version":
        state["version"] = 99
    elif kind == "step":
        state["step"] = 0
    elif kind == "shape":
        state["model"]["positions.weight"] = torch.zeros(1, 1)
    elif kind == "nonfinite":
        state["model"]["norm.weight"][0] = float("nan")
    elif kind == "keys":
        del state["model"]["positions.weight"]
    elif kind == "tied":
        state["model"]["head.weight"] = state["model"]["head.weight"].clone() + 1
    elif kind == "vocab":
        state["identity"]["model"]["vocab_size"] += 1
    bad = tmp_path / "bad.pt"
    torch.save(state, bad)
    with pytest.raises(ValueError):
        load_model(bad, tokenizer, torch.device("cpu"))


class UnsafePickle:
    def __reduce__(self):
        return (eval, ("1 + 1",))


def test_unsafe_pickle_rejected(artifacts, tmp_path):
    _, tokenizer, _ = artifacts
    path = tmp_path / "unsafe.pt"
    torch.save({"payload": UnsafePickle()}, path)
    with pytest.raises(ValueError, match="safely load"):
        load_model(path, tokenizer, torch.device("cpu"))


@pytest.mark.parametrize("kwargs", [{"temperature": -1}, {"temperature": float("nan")},
    {"temperature": 1e-50}, {"top_k": -1}, {"top_p": 0}, {"top_p": 1.1},
    {"repetition_penalty": 0.9}, {"max_new_tokens": 0}, {"seed": -1}])
def test_sampling_validation(kwargs):
    with pytest.raises(ValueError):
        SamplingConfig(**kwargs)


def rng():
    return torch.Generator(device="cpu").manual_seed(42)


def test_special_tokens_and_greedy():
    logits = torch.zeros(260)
    logits[PAD], logits[BOS], logits[UNK], logits[EOS], logits[97] = 100, 99, 98, 90, 5
    config = SamplingConfig(temperature=0)
    assert sample_next(logits, [], config, rng()) == EOS
    assert sample_next(logits, [], config, rng(), stop_on_eos=False) == 97


def test_repetition_penalty_both_signs():
    config = SamplingConfig(temperature=0, repetition_penalty=2)
    logits = torch.full((260,), -100.)
    logits[1], logits[2] = 4, 3
    assert sample_next(logits, [1], config, rng()) == 2
    logits[1], logits[2] = -2, -3
    assert sample_next(logits, [1], config, rng()) == 2
    assert sample_next(logits, [1], replace(config, repetition_window=0), rng()) == 1


def test_top_k_and_top_p_threshold():
    logits = torch.full((260,), -100.)
    logits[10], logits[11], logits[12] = 3, 2, 1
    config = SamplingConfig(temperature=1, top_k=1, top_p=1)
    r = rng()
    assert {sample_next(logits, [], config, r) for _ in range(50)} == {10}
    config = replace(config, top_k=0, top_p=0.8)
    # Token 11 crosses 0.8 but must remain eligible; token 12 is removed.
    assert {sample_next(logits, [], config, r) for _ in range(100)} == {10, 11}
    config = replace(config, top_p=0.01)
    assert sample_next(logits, [], config, r) == 10
    with pytest.raises(ValueError, match="non-finite"):
        sample_next(logits * float("nan"), [], config, r)


def test_generation_seed_and_context(artifacts):
    checkpoint, tokenizer, _ = artifacts
    loaded = load_model(checkpoint, tokenizer, torch.device("cpu"))
    c = SamplingConfig(max_new_tokens=10, top_k=5, seed=99)
    before = torch.get_rng_state().clone()
    result = generate_text(loaded, "a very long prompt", c)
    again = generate_text(loaded, "a very long prompt", c)
    assert result["token_ids"] == again["token_ids"]
    assert torch.equal(before, torch.get_rng_state())
    assert result["prompt_truncated"]
    assert 1 <= result["generated_tokens"] <= 10
    assert result["tokens_per_second"] > 0
    assert all(t not in (PAD, BOS, UNK) for t in result["token_ids"])
    with pytest.raises(ValueError, match="64 KiB"):
        prompt_ids(loaded.tokenizer, "x" * 65537)


def test_eos_stops_and_fixed_length():
    class Fixed(torch.nn.Module):
        config = ModelConfig(vocab_size=260, context_length=4, n_layers=1, n_heads=1, d_model=4)

        def forward(self, ids):
            logits = torch.zeros(1, ids.shape[1], 260)
            logits[..., EOS] = 10
            logits[..., 97] = 5
            return logits, None

    loaded = LoadedModel(Fixed(), ByteBPE(), torch.device("cpu"), {}, 1)
    c = SamplingConfig(max_new_tokens=4, temperature=0, repetition_penalty=1)
    assert generate_ids(loaded, [BOS], c)["token_ids"] == [EOS]
    result = generate_ids(loaded, [BOS], c, stop_on_eos=False)
    assert result["token_ids"] == [97] * 4 and result["stop_reason"] == "max_new_tokens"


def test_eval_is_token_weighted_and_test_only(artifacts, tmp_path):
    checkpoint, tokenizer, dataset = artifacts
    loaded = load_model(checkpoint, tokenizer, torch.device("cpu"))
    before = sha256(checkpoint)
    a = evaluate(loaded, dataset, batch_size=1)
    b = evaluate(loaded, dataset, batch_size=2)
    assert a["documents"] == 2 and a["test_tokens"] == 11
    assert a["test_loss"] == pytest.approx(b["test_loss"], abs=1e-6)
    assert a["perplexity"] == pytest.approx(math.exp(a["test_loss"]))
    assert 0 <= a["next_token_accuracy"] <= 1
    assert a["sequence_length"] == 4
    assert sha256(checkpoint) == before
    with pytest.raises(ValueError, match="Training accepts"):
        tokenize_split(dataset, "test", loaded.tokenizer, tmp_path / "should-not-exist")
    with (dataset / "test.jsonl").open("ab") as f:
        f.write(b'{"text": "tampered"}\n')
    with pytest.raises(ValueError, match="hash"):
        evaluate(loaded, dataset)


def test_eval_rejects_training_provenance_mismatch(artifacts):
    checkpoint, tokenizer, dataset = artifacts
    loaded = load_model(checkpoint, tokenizer, torch.device("cpu"))
    (dataset / "train.jsonl").write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="provenance"):
        evaluate(loaded, dataset)


def test_benchmark_exact_token_count(artifacts):
    checkpoint, tokenizer, _ = artifacts
    loaded = load_model(checkpoint, tokenizer, torch.device("cpu"))
    result = benchmark(loaded, "abc", SamplingConfig(max_new_tokens=3, temperature=0),
                       warmup=1, repeats=2)
    assert result["total_generated_tokens"] == 6
    assert result["tokens_per_second"] > 0
    assert result["median_first_token_seconds"] > 0


def test_chat_reset_exit_and_terminal_escape(artifacts, monkeypatch, capsys):
    checkpoint, tokenizer, _ = artifacts
    loaded = load_model(checkpoint, tokenizer, torch.device("cpu"))
    inputs = iter(["hello", "/reset", "/exit"])
    monkeypatch.setattr("builtins.input", lambda _: next(inputs))
    chat(loaded, SamplingConfig(max_new_tokens=1, temperature=0))
    out = capsys.readouterr().out
    assert "OutrixLM:" in out and "History cleared." in out
    assert terminal_text("\x1b[2J\n") == "\\u001b[2J\n"


@pytest.mark.parametrize("device", ["xpu", "cuda"])
def test_accelerator_checkpoint_inference(device, artifacts):
    if not probe_device(device):
        pytest.skip(f"{device} compute unavailable")
    checkpoint, tokenizer, dataset = artifacts
    loaded = load_model(checkpoint, tokenizer, torch.device(device))
    result = generate_text(loaded, "hi", SamplingConfig(max_new_tokens=3, top_k=5))
    assert result["generated_tokens"] >= 1
    assert evaluate(loaded, dataset)["test_tokens"] == 11
    assert benchmark(loaded, "hi", SamplingConfig(max_new_tokens=2, temperature=0),
                     repeats=1, warmup=0)["total_generated_tokens"] == 2


def test_bpe_oversized_merge_rejected():
    pairs = [(97, 97)]
    for i in range(260, 268):
        pairs.append((i, i))
    with pytest.raises(ValueError, match="chunk limit"):
        ByteBPE(pairs)
