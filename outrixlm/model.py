"""Decoder-only Transformer with independently initialized weights."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

class CausalAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.heads = config.n_heads
        self.dim = config.d_model // config.n_heads
        self.qkv = nn.Linear(config.d_model, 3 * config.d_model)
        self.proj = nn.Linear(config.d_model, config.d_model)
        self.dropout = config.dropout

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, self.heads, self.dim).permute(2, 0, 3, 1, 4).unbind(0)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.proj(y.transpose(1, 2).contiguous().reshape(b, t, d))

class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.d_model
        self.norm1 = nn.LayerNorm(d)
        self.attention = CausalAttention(config)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Linear(4*d, d))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = x + self.dropout(self.attention(self.norm1(x)))
        return x + self.dropout(self.ff(self.norm2(x)))

class OutrixLM(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.activation_checkpointing = False
        d = config.d_model
        self.tokens = nn.Embedding(config.vocab_size, d)
        self.positions = nn.Embedding(config.context_length, d)
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(Block(config) for _ in range(config.n_layers))
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, config.vocab_size, bias=False)
        self.apply(self._init)
        self.head.weight = self.tokens.weight

    @staticmethod
    def _init(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    def forward(self, ids, targets=None):
        if ids.ndim != 2 or ids.dtype != torch.long or not 0 < ids.shape[1] <= self.config.context_length or ids.shape[0] == 0:
            raise ValueError("Expected nonempty long tensor [batch, time] within context length")
        x = self.dropout(self.tokens(ids) + self.positions(torch.arange(ids.shape[1], device=ids.device)))
        for block in self.blocks:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False, preserve_rng_state=True)
            else:
                x = block(x)
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            if targets.shape != ids.shape or targets.dtype != torch.long:
                raise ValueError("Targets must match input shape and dtype")
            # Targets are already shifted one position by the caller.
            loss = F.cross_entropy(logits.reshape(-1, self.config.vocab_size), targets.reshape(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, ids, max_new_tokens=20, temperature=1.0, top_k=None, eos_id=None):
        if type(max_new_tokens) is not int or max_new_tokens < 0 or not math.isfinite(temperature) or temperature < 0:
            raise ValueError("Invalid generation limits")
        if top_k is not None and (type(top_k) is not int or not 1 <= top_k <= self.config.vocab_size):
            raise ValueError("Invalid top_k")
        if eos_id is not None and not 0 <= eos_id < self.config.vocab_size:
            raise ValueError("Invalid EOS ID")
        if ids.ndim != 2 or ids.dtype != torch.long or ids.shape[0] == 0 or ids.shape[1] == 0:
            raise ValueError("Expected nonempty long tensor [batch, time]")
        was_training = self.training
        self.eval()
        try:
            finished = torch.zeros(ids.shape[0], dtype=torch.bool, device=ids.device)
            for _ in range(max_new_tokens):
                logits, _ = self(ids[:, -self.config.context_length:])
                scores = logits[:, -1, :]
                if temperature == 0:
                    nxt = scores.argmax(dim=-1, keepdim=True)
                else:
                    scores = scores / temperature
                    if top_k is not None:
                        values, indices = scores.topk(top_k)
                        nxt = indices.gather(1, torch.multinomial(values.softmax(-1), 1))
                    else:
                        nxt = torch.multinomial(scores.softmax(-1), 1)
                if eos_id is not None:
                    nxt = torch.where(finished[:, None], eos_id, nxt)
                    finished |= nxt[:, 0].eq(eos_id)
                ids = torch.cat((ids, nxt), dim=1)
                if eos_id is not None and bool(finished.all()):
                    break
            return ids
        finally:
            self.train(was_training)
