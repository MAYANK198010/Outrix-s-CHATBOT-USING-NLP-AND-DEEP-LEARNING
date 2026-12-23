import pytest
import torch

from outrixlm.config import ModelConfig
from outrixlm.corpus import prepare
from outrixlm.pretrain import build_cache, plan, verify_cache
from outrixlm.tokenizer import train as fit, training_texts, ByteBPE
from outrixlm.train import train
from outrixlm.training_config import TrainingConfig


@pytest.fixture
def prepared(tmp_path):
    dataset = tmp_path / "dataset"
    report = prepare("data/corpus_examples/sources.json", dataset, seed="outrix-corpus-starter")
    tokenizer, stats = fit(training_texts(dataset), 512)
    stats["training_split_sha256"] = report["sha256"]["train"]
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path, stats)
    return dataset, path


def test_cache_reuse_no_test_access(prepared, tmp_path):
    dataset, tok = prepared
    (dataset / "test.jsonl").unlink()
    cache = tmp_path / "cache"
    metadata = build_cache(dataset, tok, cache)
    assert metadata == verify_cache(dataset, tok, cache)
    assert set(p.name for p in cache.iterdir()) == {"cache.json", "train.u16", "validation.u16"}
    with pytest.raises(FileExistsError):
        build_cache(dataset, tok, cache)
    estimate = plan(dataset, tok, cache, ModelConfig(), TrainingConfig())
    assert estimate["nominal_sampled_targets"] == 25600
    assert estimate["training_stream_targets"] == metadata["splits"]["train"]["tokens"] - 1
    assert estimate["fp32_weights_gradients_adam_bytes"] == 16 * estimate["parameters"]


@pytest.mark.parametrize("target", ["train.u16", "validation.u16", "dataset", "tokenizer"])
def test_cache_tampering(prepared, tmp_path, target):
    dataset, tok = prepared
    cache = tmp_path / "cache"
    build_cache(dataset, tok, cache)
    path = {"dataset": dataset / "train.jsonl", "tokenizer": tok}.get(target, cache / target)
    raw = path.read_bytes()
    path.write_bytes(raw + b" ")
    with pytest.raises(ValueError, match="mismatch"):
        verify_cache(dataset, tok, cache)


def test_cache_requires_train_provenance(prepared, tmp_path):
    dataset, _ = prepared
    old = tmp_path / "old.json"
    ByteBPE().save(old)
    with pytest.raises(ValueError, match="fresh tokenizer"):
        build_cache(dataset, old, tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def test_cached_resume_matches_uncached(prepared, tmp_path):
    dataset, tok = prepared
    cache = tmp_path / "cache"
    build_cache(dataset, tok, cache)
    model = ModelConfig(context_length=16, d_model=16, n_heads=2, n_layers=1)
    profile = TrainingConfig(sequence_length=16, gradient_accumulation=2,
                             max_steps=4, warmup_steps=1, eval_every=2,
                             checkpoint_every=2, eval_batches=2, threads=1, min_available_mb=0)
    train(model, profile, dataset, tok, tmp_path / "full")
    paused = train(model, profile, dataset, tok, tmp_path / "paused",
                   token_cache=cache, stop_after=2)
    resumed = train(model, profile, dataset, tok, tmp_path / "paused",
                    token_cache=cache, resume=True)
    assert paused["status"] == "paused" and resumed["status"] == "completed"
    a, b = (torch.load(tmp_path / name / "latest.pt", weights_only=True, map_location="cpu")
            for name in ("full", "paused"))
    assert a["identity"] == b["identity"] and a["tokens_seen"] == b["tokens_seen"]
    assert a["best"] == b["best"]
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])


@pytest.mark.parametrize("name", ["corpus-cpu", "corpus-xpu", "corpus-mini-xpu"])
def test_corpus_profiles(name):
    profile = TrainingConfig.load(f"configs/training/{name}.yaml")
    assert profile.batch_size == 1 and profile.min_available_mb >= 1024
    model = ModelConfig.load("configs/mini-corpus.yaml" if "mini" in name else "configs/nano-corpus.yaml")
    assert model.context_length >= profile.sequence_length
