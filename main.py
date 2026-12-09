import argparse
import json
from dataclasses import asdict, replace
import torch
from outrixlm.config import ModelConfig
from outrixlm.device import resolve_device
from outrixlm.model import OutrixLM
from outrixlm.tokenizer import ByteBPE, EOS

def main():
    parser = argparse.ArgumentParser(description="OutrixLM untrained architecture smoke test")
    parser.add_argument("--config", default="configs/nano.yaml")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "xpu", "auto"])
    parser.add_argument("--fallback", action="store_true")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--tokenizer")
    parser.add_argument("--prompt", default="Hello OutrixLM")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    args = parser.parse_args()
    config = ModelConfig.load(args.config)
    if args.threads is not None:
        if args.threads < 1:
            parser.error('--threads must be positive')
        torch.set_num_threads(args.threads)
    device = resolve_device(args.device, fallback=args.fallback)
    tokenizer = ByteBPE.load(args.tokenizer) if args.tokenizer else None
    if tokenizer:
        config = replace(config, vocab_size=tokenizer.vocab_size)
    torch.manual_seed(42)
    model = OutrixLM(config).to(device)
    sample = torch.randint(config.vocab_size, (1, min(8, config.context_length)+1), device=device)
    logits, loss = model(sample[:, :-1], sample[:, 1:])
    loss.backward()
    result = {"torch": torch.__version__, "device": str(device), "config": asdict(config),
              "parameters": model.parameter_count(), "estimated_parameters": config.estimated_parameters(),
              "logits_shape": list(logits.shape), "loss": loss.item(),
              "status": "untrained model; forward and backward smoke test completed"}
    if tokenizer:
        ids = torch.tensor([tokenizer.encode(args.prompt, bos=True)], dtype=torch.long, device=device)
        generated = model.generate(ids, args.max_new_tokens, temperature=0, eos_id=EOS)
        result["generated_ids"] = generated[0].tolist()
        result["generated_text"] = tokenizer.decode(result["generated_ids"])
    print(json.dumps(result, indent=2, ensure_ascii=True))

if __name__ == "__main__":
    main()
