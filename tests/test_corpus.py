import json
from pathlib import Path

import pytest

from outrixlm.corpus import file_hash, normalize, prepare, quality


def fixture_manifest(tmp_path):
    root = Path("data/corpus_examples")
    sources = json.loads((root / "sources.json").read_text(encoding="utf-8"))
    for item in sources:
        (tmp_path / item["path"]).write_bytes((root / item["path"]).read_bytes())
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps(sources), encoding="utf-8")
    return manifest, sources


def test_phase7_corpus_deterministic(tmp_path):
    manifest, _ = fixture_manifest(tmp_path)
    first, second = tmp_path / "first", tmp_path / "second"
    report = prepare(manifest, first, seed="outrix-corpus-starter")
    assert report == prepare(manifest, second, seed="outrix-corpus-starter")
    assert report["counts"] == {"read": 80, "accepted": 80}
    assert report["splits"] == {"train": 74, "validation": 3, "test": 3}
    assert json.loads((first / "quality.json").read_text()) == report["quality"]
    ids = set()
    for split in ("train", "validation", "test"):
        assert file_hash(first / f"{split}.jsonl") == report["sha256"][split]
        for line in (first / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            assert row["id"] not in ids
            ids.add(row["id"])
            assert row["license"] == "CC0-1.0"
        assert all(report["quality"]["category_splits"][c][split] > 0
                   for c in ("english", "programming"))
    with pytest.raises(FileExistsError):
        prepare(manifest, first)


def test_rejections_and_cross_source_dedup(tmp_path):
    manifest, sources = fixture_manifest(tmp_path)
    english = tmp_path / sources[0]["path"]
    original = json.loads(english.read_text().splitlines()[0])["text"]
    rows = [{"text": original.upper().replace(" ", "  ")},
            {"text": "This paragraph contains a personal email address: person@example.com."},
            {"text": "tiny"}, {"text": "repeat " * 30}, {"text": "!" * 45}]
    with english.open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row) + "\n")
        stream.write("not-json\n")
    sources[0]["sha256"] = file_hash(english)
    code = tmp_path / sources[1]["path"]
    with code.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"text": original}) + "\n")
    sources[1]["sha256"] = file_hash(code)
    manifest.write_text(json.dumps(sources))
    report = prepare(manifest, tmp_path / "result", seed="outrix-corpus-starter")
    assert report["counts"] == {"read": 87, "accepted": 80, "duplicate": 2,
                                "privacy_rejected": 1, "too_short": 1, "repetitive": 1,
                                "low_text_quality": 1, "invalid": 1}


@pytest.mark.parametrize("changes", [
    {"license": "unknown"}, {"reviewed": False}, {"sha256": "0" * 64},
    {"category": "other"}, {"license_evidence": ""}, {"language": "unknown"},
])
def test_license_and_source_validation(tmp_path, changes):
    manifest, sources = fixture_manifest(tmp_path)
    sources[0].update(changes)
    manifest.write_text(json.dumps(sources))
    output = tmp_path / "result"
    with pytest.raises(ValueError):
        prepare(manifest, output)
    assert not output.exists()


def test_code_preserves_case_and_indent():
    text = "\r\n    if VALUE:\r\n        print(VALUE)  \r\n"
    assert normalize(text, "programming") == "    if VALUE:\n        print(VALUE)  "
    assert quality("x" * 101, "english", 1, 100) == "too_long"
    assert quality("x", "english", 2, 100) == "too_short"


def test_empty_holdout_does_not_publish(tmp_path):
    manifest, sources = fixture_manifest(tmp_path)
    source = tmp_path / sources[0]["path"]
    source.write_text(json.dumps({"text": "A single document cannot form three independent splits."}) + "\n")
    sources[0]["sha256"] = file_hash(source)
    manifest.write_text(json.dumps(sources[:1]))
    with pytest.raises(ValueError, match="all contain"):
        prepare(manifest, tmp_path / "empty")
    assert not (tmp_path / "empty").exists()
