import hashlib
import json
import pytest
from outrixlm.tokenizer import ByteBPE, train, training_texts, BOS, EOS, BASE

@pytest.mark.parametrize("text", ["Hello world!", "नमस्ते दुनिया", "你好🙂", "def f():\n    return 1\t", "", "a"*1000])
def test_roundtrip(text):
    obj, _ = train(["Hello world! Hello world! "]*3, 300)
    assert obj.decode(obj.encode(text, bos=True, eos=True)) == text

def test_merges_and_determinism():
    a, stats = train(["banana banana"]*10, 300)
    b, _ = train(["banana banana"]*10, 300)
    assert a.merges == b.merges
    assert BASE < a.vocab_size <= 300
    assert len(a.encode("banana")) < 6
    assert stats["training_tokens"] < stats["training_bytes"]

def test_special():
    obj = ByteBPE()
    assert obj.encode("a", True, True) == [BOS, 97, EOS]
    assert obj.decode([BOS,97,EOS], False) == "<BOS>a<EOS>"
    with pytest.raises(ValueError):
        obj.decode([999])

def test_save_load(tmp_path):
    obj, stats = train(["banana"]*10, 300)
    path = tmp_path / "tokenizer.json"
    obj.save(path, stats)
    assert ByteBPE.load(path).encode("banana") == obj.encode("banana")
    with pytest.raises(FileExistsError):
        obj.save(path)

def test_limits():
    obj, stats = train(["abc "*100], 300, max_bytes=20)
    assert stats["training_bytes"] <= 20
    with pytest.raises(ValueError):
        train([""], 300)
    with pytest.raises(ValueError):
        train(["abc"], 259)

def test_dataset_integrity(tmp_path):
    raw = b'{"text":"training only"}\n'
    (tmp_path / "train.jsonl").write_bytes(raw)
    (tmp_path / "validation.jsonl").write_text('{"text":"held out"}')
    (tmp_path / "manifest.json").write_text(json.dumps({"sha256":{"train":hashlib.sha256(raw).hexdigest()}}))
    assert list(training_texts(tmp_path)) == ["training only"]
    (tmp_path / "train.jsonl").write_bytes(raw+b" ")
    with pytest.raises(ValueError):
        list(training_texts(tmp_path))

def test_invalid_merge():
    with pytest.raises(ValueError):
        ByteBPE([(BOS, 1)])
