"""Exercise transient Windows rename failures without platform dependencies."""
from pathlib import Path

import pytest

from outrixlm import storage


def denied(winerror=None):
    error = PermissionError("simulated directory lock")
    if winerror is not None:
        error.winerror = winerror
    return error


@pytest.mark.parametrize("winerror", [5, 32, 33])
def test_transient_lock_recovers(tmp_path, monkeypatch, winerror):
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "document.txt").write_text("data", encoding="utf-8")
    output = tmp_path / "output"
    real_rename = Path.rename
    calls = []
    delays = []

    def rename(self, target):
        calls.append(target)
        if len(calls) <= 2:
            raise denied(winerror)
        return real_rename(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "rename", rename)
        patch.setattr(storage.time, "sleep", delays.append)
        storage.publish_directory(stage, output)
    assert len(calls) == 3
    assert delays == list(storage.RETRY_DELAYS[:2])
    assert (output / "document.txt").read_text(encoding="utf-8") == "data"
    assert not stage.exists()


def test_permanent_lock_has_bounded_retry(tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    stage.mkdir()
    output = tmp_path / "output"
    delays = []

    def rename(self, target):
        raise denied(5)

    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr(storage.time, "sleep", delays.append)
    with pytest.raises(PermissionError):
        storage.publish_directory(stage, output)
    assert delays == list(storage.RETRY_DELAYS)
    assert stage.exists() and not output.exists()


@pytest.mark.parametrize("winerror", [None, 87])
def test_unrelated_permission_failure_is_not_retried(tmp_path, monkeypatch, winerror):
    stage = tmp_path / "stage"
    stage.mkdir()
    calls = []

    def rename(self, target):
        calls.append(target)
        raise denied(winerror)

    monkeypatch.setattr(Path, "rename", rename)
    with pytest.raises(PermissionError):
        storage.publish_directory(stage, tmp_path / "out")
    assert len(calls) == 1


def test_existing_output_not_overwritten(tmp_path):
    stage = tmp_path / "stage"
    stage.mkdir()
    (stage / "file").write_text("new")
    output = tmp_path / "out"
    output.mkdir()
    (output / "file").write_text("old")
    with pytest.raises(FileExistsError):
        storage.publish_directory(stage, output)
    assert (output / "file").read_text() == "old"
    assert stage.exists()


def test_destination_appears_during_retry(tmp_path, monkeypatch):
    stage = tmp_path / "stage"
    stage.mkdir()
    output = tmp_path / "output"
    calls = []

    def rename(self, target):
        calls.append(target)
        raise denied(32)

    def sleep(delay):
        output.mkdir()
        (output / "keep").write_text("existing")

    monkeypatch.setattr(Path, "rename", rename)
    monkeypatch.setattr(storage.time, "sleep", sleep)
    with pytest.raises(FileExistsError):
        storage.publish_directory(stage, output)
    assert len(calls) == 1
    assert (output / "keep").read_text() == "existing"
    assert stage.exists()
