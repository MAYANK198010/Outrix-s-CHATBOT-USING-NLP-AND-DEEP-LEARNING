import json
import pytest
from outrixlm.dataset import clean, digest, split_for, prepare

def fixture(tmp_path, rows):
    (tmp_path / "input.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps([{"id":"demo","path":"input.jsonl","license":"CC0-1.0",
        "origin":"synthetic","attribution":"test","reviewed":True}]), encoding="utf-8")
    return manifest

def test_clean_preserves_indentation():
    assert clean("def f():\r\n    return 1  \r\n") == "def f():\n    return 1"

def test_pipeline(tmp_path):
    text = "An original document for testing the pipeline."
    manifest = fixture(tmp_path, [{"text":text}, {"text":text+" "},
        {"text":"Contact person@example.invalid for details."}, {"text":"short"}, {"bad":1}])
    report = prepare(manifest, tmp_path / "out")
    assert report["counts"] == {"read":5,"accepted":1,"duplicate":1,"privacy_rejected":1,"too_short":1,"invalid":1}
    split = split_for(digest(text))
    row = json.loads((tmp_path / "out" / (split+".jsonl")).read_text())
    assert row["text"] == text and row["license"] == "CC0-1.0"
    assert prepare(manifest, tmp_path / "other") == report

def test_split_distribution():
    splits = {split_for(digest(str(i))) for i in range(1000)}
    assert splits == {"train","validation","test"}

def test_unreviewed_source(tmp_path):
    manifest = fixture(tmp_path, [{"text":"An original document for testing."}])
    data = json.loads(manifest.read_text())
    data[0]["reviewed"] = False
    manifest.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        prepare(manifest, tmp_path / "out")

def test_existing_output(tmp_path):
    manifest = fixture(tmp_path, [{"text":"An original document for testing."}])
    output = tmp_path / "out"
    output.mkdir()
    with pytest.raises(FileExistsError):
        prepare(manifest, output)

def test_no_accepted_documents(tmp_path):
    manifest = fixture(tmp_path, [{"text":"short"}])
    with pytest.raises(ValueError):
        prepare(manifest, tmp_path / "out")
    assert not (tmp_path / "out").exists()
