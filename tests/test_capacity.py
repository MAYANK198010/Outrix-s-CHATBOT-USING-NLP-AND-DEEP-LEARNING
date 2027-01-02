import json
from pathlib import Path

import pytest

from outrixlm import capacity
from outrixlm.answer_benchmark import DEFAULT_SUITE, load_suite, normalize, score, verify_disjoint
from outrixlm.config import ModelConfig
from outrixlm.instruction_data import MASK, SPLITS, encode_example
from outrixlm.instruction_mix import DEFAULT_MANIFEST, mix
from outrixlm.tokenizer import ByteBPE
from outrixlm.train import train
from outrixlm.training_config import TrainingConfig
from outrixlm.training_data import IGNORE, sha256


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    p = tmp_path_factory.mktemp("capacity")
    tok = p / "tokenizer.json"
    ByteBPE().save(tok)
    dataset = p / "instructions"
    report = mix([DEFAULT_MANIFEST, "data/instruction_capacity/sources.json"], dataset, tok, 256)
    return p, tok, dataset, report


@pytest.fixture(scope="module")
def base(prepared):
    p, tok, _, _ = prepared
    corpus = p / "corpus"
    corpus.mkdir()
    hashes = {}
    for split in SPLITS:
        path = corpus / f"{split}.jsonl"
        path.write_bytes((json.dumps({"text": (split + " ") * 20}) + "\n").encode())
        hashes[split] = sha256(path)
    (corpus / "manifest.json").write_text(json.dumps({"schema_version": 1,
        "sha256": hashes, "splits": {s: 1 for s in SPLITS}}))
    config = TrainingConfig(sequence_length=8, max_steps=2, warmup_steps=1,
        eval_every=1, eval_batches=1, checkpoint_every=1, gradient_accumulation=1,
        threads=1, min_available_mb=0)
    train(ModelConfig(vocab_size=260, context_length=256, n_layers=1, n_heads=2,
        d_model=32, dropout=0), config, corpus, tok, p / "base", stop_after=1)
    return p / "base" / "best.pt"


def test_expansion_balance_and_benchmark_independence(prepared):
    _, _, dataset, report = prepared
    assert report["counts"] == {"read": 616, "accepted": 616}
    assert report["splits"] == {"train": 440, "validation": 88, "test": 88}
    assert all(list(report["category_counts"][s].values()) == [n] * 11
               for s, n in (("train", 40), ("validation", 8), ("test", 8)))
    old, new = load_suite(DEFAULT_SUITE)[0], load_suite(capacity.SUITE)[0]
    assert len(new) == 44
    assert not {normalize(c["prompt"]) for c in old} & {normalize(c["prompt"]) for c in new}
    assert all(sum(c["split"] == s and c["kind"] == k for c in new) == 11
               for s in ("dev", "final") for k in ("exact", "rubric"))
    assert all(score(c, c["reference"])["passed"] for c in new)
    assert verify_disjoint(old + new, [dataset])


def test_shift_mask_unicode_and_corruption():
    tok = ByteBPE([(32, 72)])
    row = {"user": "Hello नमस्ते", "assistant": "Hi 世界"}
    x, y, n = encode_example(tok, row, 96)
    y = [IGNORE if z == MASK else int(z) for z in y]
    assert capacity.check_tokens(tok, row, 96, x.tolist(), y, n)["answer_targets"] == n
    y[0] = 1
    with pytest.raises(ValueError, match="mask"):
        capacity.check_tokens(tok, row, 96, x.tolist(), y, n)


def test_audit_actual_checkpoint_readonly(prepared, base, tmp_path):
    _, tok, dataset, _ = prepared
    # The diagnostic is intentionally unable to access the held-out test file.
    import shutil
    copy = tmp_path / "no-test"
    shutil.copytree(dataset, copy)
    (copy / "test.jsonl").unlink()
    before = sha256(base)
    result = capacity.audit(base, tok, copy, 256, 1)
    assert result["passed"] and result["model_checks"]["passed"]
    assert not result["test_accessed"]
    assert result["splits"]["train"]["verified_rows"] == 440
    assert result["splits"]["validation"]["verified_rows"] == 88
    assert sha256(base) == before
    with pytest.raises(ValueError, match="match curriculum"):
        capacity.audit(base, tok, copy, 192, 1)


def test_controlled_updates_and_same_start(prepared, base):
    _, tok, _, _ = prepared
    before = sha256(base)
    result = capacity.memorization(base, tok, rates=(0.001, 0.01), steps=8, interval=8,
                                  threads=1, min_available_mb=0)
    assert result["status"] == "completed"
    a, b = result["trials"]
    assert a["samples"][0] == b["samples"][0]
    assert all(t["samples"][-1]["step"] == 8 for t in (a, b))
    assert b["samples"][-1]["teacher_forced_loss"] < b["samples"][0]["teacher_forced_loss"]
    assert sha256(base) == before
    with pytest.raises(ValueError, match="bounded"):
        capacity.memorization(base, tok, rates=(0.1,), steps=1)


def test_low_memory_guard(prepared, base, monkeypatch):
    _, tok, _, _ = prepared
    monkeypatch.setattr(capacity, "low_memory", lambda *args: True)
    result = capacity.memorization(base, tok, steps=1, threads=1)
    assert result["status"] == "paused_low_memory" and not result["trials"]


def test_scale_estimates_and_measured(prepared):
    _, tok, _, _ = prepared
    result = capacity.scaling(tok, ["nano-v2", "micro-20"], threads=1, estimate_only=True)
    a, b = result["candidates"]
    assert a["status"] == b["status"] == "estimated_only"
    assert a["parameters"] < b["parameters"]
    assert a["fp32_weights_gradients_adam_moments_bytes"] == a["parameters"] * 16
    result = capacity.scaling(tok, ["nano-v2"], steps=1, threads=1, min_available_mb=0)
    row = result["candidates"][0]
    assert row["status"] == "completed" and row["measurement"]["measured_steps"] == 1


def test_correctness_full_tie_partial_and_final(prepared, base):
    _, tok, dataset, _ = prepared
    models = [("first", base), ("second", base)]
    result = capacity.correctness(models, tok, [dataset], threads=1, max_new_tokens=1)
    assert result["selection"]["status"] == "tie_no_winner"
    assert result["case_count"] == 22
    assert result["models"][0]["generation_diagnostics"]["unique_normalized_responses"] >= 1
    result = capacity.correctness(models, tok, [dataset], threads=1, max_new_tokens=1, limit=2)
    assert result["selection"]["status"] == "not_applicable"
    result = capacity.correctness(models, tok, [dataset], split="final", threads=1, max_new_tokens=1)
    assert result["selection"]["status"] == "not_applicable"
