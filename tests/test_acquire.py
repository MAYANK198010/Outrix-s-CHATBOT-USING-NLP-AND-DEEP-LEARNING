import hashlib
import io
import json
from pathlib import Path
import stat
import zipfile

import pytest

from outrixlm import acquire as module
from outrixlm.corpus import file_hash, prepare, read_sources
from outrixlm.training_config import TrainingConfig


NOTICE = b"Original synthetic test fixture; CC0 or MIT as declared for tests.\n"


def source(category):
    return module.Source("fixture-" + category, "example/fixture", "a" * 40,
                         category, "CC0-1.0" if category == "english" else "MIT",
                         "Original test fixture", hashlib.sha256(NOTICE).hexdigest())


def write_zip(path, items):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, text in items.items():
            archive.writestr(name, text)


def fixture_fetch(src, path):
    items = {"fixture/LICENSE.md": NOTICE}
    if src.category == "english":
        for i in range(1, 81):
            items[f"fixture/src/epub/text/chapter-{i}.xhtml"] = (
                f"<html><body><p>Chapter {i}: an original educational example of a stream "
                f"and its bounded processing operation. The sequence identifier is item{i}.</p>"
                "<p>Every reader should be able to understand the example without external resources.</p></body></html>")
        items["fixture/src/epub/text/colophon.xhtml"] = "<p>Excluded publication metadata.</p>"
    else:
        for i in range(1, 81):
            items[f"fixture/sorts/function_{i}.py"] = (
                f"# Original synthetic example {i}\ndef transform_{i}(items):\n"
                f"    return [item + {i} for item in items]\n")
        items["fixture/ciphers/excluded.py"] = "Excluded non-selected topic"
        items["fixture/sorts/other_license.py"] = "# SPDX-License-Identifier: GPL-3.0-only\n" + "pass\n" * 20
    write_zip(path, items)
    return path.stat().st_size


def test_registry_pinned():
    assert {s.category for s in module.SOURCES} == {"english", "programming"}
    for s in module.SOURCES:
        assert len(s.revision) == 40 and len(s.license_sha256) == 64
        assert s.url.startswith("https://codeload.github.com/") and s.url.endswith(s.revision)
        assert s.license in {"CC0-1.0", "MIT"}


def test_acquire_pipeline_and_preservation(tmp_path):
    sources = (source("english"), source("programming"))
    out = tmp_path / "raw"
    report = module.acquire(out, max_bytes_per_category=50_000, fetch=fixture_fetch, sources=sources)
    assert report["total_documents"] == 160
    assert all(n <= 50_000 for n in report["category_text_bytes"].values())
    assert report["sources"][1]["counts"]["conflicting_license"] == 1
    assert json.loads((out / "acquisition.json").read_text()) == report
    entries = list(read_sources(out / "sources.json"))
    assert len(entries) == 2
    for item, path in entries:
        assert item["reviewed"] and item["sha256"] == file_hash(path)
        assert item["split_by"] == "file"
        assert (out / item["license_notice"]).read_bytes() == NOTICE
    corpus = tmp_path / "corpus"
    prepared = prepare(out / "sources.json", corpus)
    assert prepared["counts"]["accepted"] == 160
    assert all(prepared["splits"][split] > 0 for split in ("train", "validation", "test"))
    for item, _ in entries:
        assert (corpus / item["license_notice"]).read_bytes() == NOTICE
    seen = {}
    for split in ("train", "validation", "test"):
        for line in (corpus / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            assert seen.setdefault(row["group_id"], split) == split
            assert row["source_path"]
    with pytest.raises(FileExistsError):
        module.acquire(out, 50_000, fetch=fixture_fetch, sources=sources)
    assert json.loads((out / "acquisition.json").read_text()) == report


def test_chapter_chunks_stay_in_same_split(tmp_path):
    src = source("english")
    def fetch(s, path):
        rows = {"fixture/LICENSE.md": NOTICE}
        for i in range(1, 101):
            rows[f"fixture/src/epub/text/chapter-{i}.xhtml"] = (
                "<html><body>" + "".join(
                    f"<p>Example {i}-{j}: Hello, these distinct original training paragraphs discuss "
                    "the importance of grouping excerpts from a common source file together. "
                    "A separate example shows a useful validation strategy for educational text. </p>"
                    for j in range(30)) + "</body></html>")
        write_zip(path, rows)
    raw = tmp_path / "raw"
    module.acquire(raw, 800_000, fetch=fetch, sources=(src,))
    processed = tmp_path / "processed"
    prepare(raw / "sources.json", processed)
    groups = {}
    counts = {}
    for split in ("train", "validation", "test"):
        for line in (processed / f"{split}.jsonl").read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            assert groups.setdefault(row["group_id"], split) == split
            counts[row["group_id"]] = counts.get(row["group_id"], 0) + 1
    assert max(counts.values()) >= 2


def test_notice_tampering(tmp_path):
    out = tmp_path / "raw"
    module.acquire(out, 50_000, fetch=fixture_fetch, sources=(source("english"),))
    (out / "licenses/fixture-english.txt").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="License notice missing or hash mismatch"):
        prepare(out / "sources.json", tmp_path / "corpus")
    assert not (tmp_path / "corpus").exists()


def test_wrong_license_aborts_atomic_export(tmp_path):
    out = tmp_path / "raw"
    wrong = module.Source("test", "example/fixture", "a" * 40, "english",
                          "CC0-1.0", "fixture", "0" * 64)
    with pytest.raises(ValueError, match="license hash mismatch"):
        module.acquire(out, 50_000, fetch=fixture_fetch, sources=(wrong,))
    assert not out.exists()
    assert not list(tmp_path.glob(".acquire-*"))


@pytest.mark.parametrize("name", ["root/../escape", "/absolute", "root/./file", "root\\escape"])
def test_reject_unsafe_archive_paths(tmp_path, name):
    p = tmp_path / "archive.zip"
    if "\\" in name:
        # The writer normalizes backslashes on Windows. Modify the equal-length
        # local and central directory names to exercise the real malformed ZIP.
        valid_name = name.replace("\\", "/")
        write_zip(p, {valid_name: "data"})
        p.write_bytes(p.read_bytes().replace(valid_name.encode(), name.encode()))
    else:
        write_zip(p, {name: "data"})
    with zipfile.ZipFile(p) as archive, pytest.raises(ValueError, match="Unsafe"):
        module.archive_members(archive)


def test_reject_symlink(tmp_path):
    p = tmp_path / "archive.zip"
    with zipfile.ZipFile(p, "w") as archive:
        info = zipfile.ZipInfo("root/link")
        info.create_system = 3
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        archive.writestr(info, "target")
    with zipfile.ZipFile(p) as archive, pytest.raises(ValueError, match="Unexpected"):
        module.archive_members(archive)


def test_reject_archive_limits(tmp_path, monkeypatch):
    p = tmp_path / "archive.zip"
    write_zip(p, {"root/a": "a" * 100})
    monkeypatch.setattr(module, "MAX_UNPACKED", 99)
    with zipfile.ZipFile(p) as archive, pytest.raises(ValueError, match="unpacked"):
        module.archive_members(archive)


def test_download_budget(monkeypatch, tmp_path):
    class Response(io.BytesIO):
        headers = {}
        def geturl(self):
            return module.SOURCES[0].url
    class Opener:
        def open(self, request, timeout):
            assert request.full_url == module.SOURCES[0].url and timeout == 30
            return Response(b"a" * 100)
    monkeypatch.setattr(module, "build_opener", lambda *args: Opener())
    with pytest.raises(ValueError, match="download limit"):
        module.download(module.SOURCES[0], tmp_path / "big.zip", max_bytes=99)
    assert module.download(module.SOURCES[0], tmp_path / "ok.zip", max_bytes=100) == 100
    assert (tmp_path / "ok.zip").read_bytes() == b"a" * 100
    with pytest.raises(ValueError, match="built-in"):
        module.download(source("english"), tmp_path / "not-allowed.zip")


def test_prose_and_balanced_code_order():
    raw = b"<html><head><title>Ignored</title></head><body><p>Hello <em>world</em> &amp; reader.</p><p>Next paragraph.</p></body></html>"
    assert list(module.prose_documents(raw)) == ["Hello world & reader.\n\nNext paragraph."]
    names = ["sorts/a.py", "sorts/b.py", "graphs/a.py", "searches/a.py", "ciphers/a.py"]
    result = list(module.ordered_paths(names, source("programming")))
    assert result == ["graphs/a.py", "searches/a.py", "sorts/a.py", "sorts/b.py"]
    paths = ["src/epub/text/chapter-10.xhtml", "src/epub/text/chapter-2.xhtml"]
    assert list(module.ordered_paths(paths, source("english"))) == paths[::-1]


def test_low_memory_profile():
    config = TrainingConfig.load("configs/training/corpus-xpu-low-memory.yaml")
    assert (config.batch_size, config.sequence_length, config.gradient_accumulation, config.threads) == (1, 64, 4, 4)
    assert config.precision == "fp32" and config.min_available_mb == 1024
