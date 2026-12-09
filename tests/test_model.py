import pytest
import torch
from outrixlm.config import ModelConfig
from outrixlm.model import OutrixLM
from outrixlm.tokenizer import ByteBPE

def tiny():
    return OutrixLM(ModelConfig(vocab_size=260, context_length=8, n_layers=2, n_heads=2, d_model=16, dropout=0.0))

def test_shape_and_loss():
    m = tiny()
    x = torch.randint(260, (2, 5))
    logits, loss = m(x, x)
    assert logits.shape == (2, 5, 260)
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())

def test_weight_tying_and_count():
    m = tiny()
    assert m.head.weight is m.tokens.weight
    assert m.parameter_count() == m.config.estimated_parameters()

def test_causal_mask():
    m = tiny().eval()
    x = torch.tensor([[1, 2, 3, 4]])
    y = torch.tensor([[1, 2, 8, 9]])
    with torch.no_grad():
        torch.testing.assert_close(m(x)[0][:,:2], m(y)[0][:,:2])

def test_generation_context_and_mode():
    m = tiny()
    x = torch.tensor([[1,2,3,4,5,6,7,8,9]])
    y = m.generate(x, 3, temperature=0)
    assert y.shape == (1,12)
    assert torch.equal(y[:,:9], x)
    assert m.training

def test_generation_eos():
    m = tiny()
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
    assert m.generate(torch.tensor([[1]]), 5, temperature=0, eos_id=0).tolist() == [[1,0]]

def test_sampling():
    m = tiny()
    y = m.generate(torch.tensor([[1],[2]]), 2, top_k=3)
    assert y.shape == (2,3)
    assert ((y >= 0) & (y < 260)).all()

def test_invalid_shapes():
    m = tiny()
    with pytest.raises(ValueError):
        m(torch.ones(1,9,dtype=torch.long))
    with pytest.raises(ValueError):
        m(torch.ones(1,2))
    with pytest.raises(ValueError):
        m(torch.ones(1,2,dtype=torch.long), torch.ones(1,1,dtype=torch.long))

def test_tokenizer_integration():
    t = ByteBPE()
    m = tiny()
    ids = torch.tensor([t.encode("Hi", bos=True)])
    output = m.generate(ids, 1, temperature=0)
    assert t.decode(output[0,:3].tolist()) == "Hi"
