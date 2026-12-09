import pytest
from outrixlm import device, hardware

def test_auto(monkeypatch):
    monkeypatch.setattr(device, "probe_device", lambda n: n in ("xpu","cpu"))
    assert device.resolve_device("auto").type == "xpu"

def test_fallback(monkeypatch):
    monkeypatch.setattr(device, "probe_device", lambda n: n == "cpu")
    assert device.resolve_device("xpu", fallback=True).type == "cpu"
    with pytest.raises(ValueError):
        device.resolve_device("xpu")

def test_cpu_probe():
    assert device.probe_device("cpu")

def test_profile():
    p = hardware.load_profile("configs/hardware/ci.yaml")
    assert p["threads"] == 2

def test_bad_profile(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("threads: -1")
    with pytest.raises(ValueError):
        hardware.load_profile(p)

def test_benchmark():
    r = hardware.benchmark("cpu", hardware.load_profile("configs/hardware/ci.yaml"))
    assert r["tokens_per_second"] > 0
    assert r["loss"] > 0
