import torch

def probe_device(name):
    try:
        if name != "cpu" and not getattr(torch, name).is_available():
            return False
        x = torch.ones((2, 2), device=name, requires_grad=True)
        (x @ x).sum().backward()
        return bool(torch.isfinite(x.grad).all().item())
    except (RuntimeError, AttributeError, OSError, NotImplementedError, AssertionError):
        return False

def resolve_device(requested="cpu", fallback=False):
    if requested not in ("auto", "cpu", "cuda", "xpu"):
        raise ValueError(f"Unsupported device: {requested}")
    candidates = ("cuda", "xpu", "cpu") if requested == "auto" else (requested, "cpu") if fallback else (requested,)
    for name in candidates:
        if probe_device(name):
            return torch.device(name)
    raise ValueError(f"Unsupported or unavailable device: {requested}")
