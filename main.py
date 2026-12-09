import argparse
import json
from dataclasses import asdict
import torch
from outrixlm.config import ModelConfig
from outrixlm.device import resolve_device

def main():
    parser = argparse.ArgumentParser(description="OutrixLM environment check")
    parser.add_argument("--config", default="configs/nano.yaml")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "xpu", "auto"])
    args = parser.parse_args()
    config = ModelConfig.load(args.config)
    device = resolve_device(args.device)
    assert (torch.ones(2, device=device) + 1).tolist() == [2, 2]
    print(json.dumps({"torch": torch.__version__, "device": str(device),
                      "config": asdict(config), "estimated_parameters": config.estimated_parameters(),
                      "status": "foundation ready; model not implemented"}, indent=2))

if __name__ == "__main__":
    main()
