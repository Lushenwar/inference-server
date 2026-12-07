"""Small mathematical checks that do not require model weights."""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_server.model import Attention, RMSNorm, apply_rope


def test_rms_norm_matches_definition():
    x = torch.tensor([[1.0, 2.0, -3.0, 4.0]])
    layer = RMSNorm(4, 1e-6)
    expected = x / torch.sqrt(torch.mean(x.square(), dim=-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(layer(x), expected)


def test_rope_preserves_length_and_position_zero():
    torch.manual_seed(0)
    q = torch.randn(1, 2, 3, 4)
    k = torch.randn(1, 1, 3, 4)
    rotated_q, rotated_k = apply_rope(q, k, 10_000.0)
    torch.testing.assert_close(rotated_q[..., 0, :], q[..., 0, :])
    torch.testing.assert_close(rotated_k[..., 0, :], k[..., 0, :])
    torch.testing.assert_close(rotated_q.norm(dim=-1), q.norm(dim=-1))
    torch.testing.assert_close(rotated_k.norm(dim=-1), k.norm(dim=-1))


def test_attention_does_not_see_future_tokens():
    torch.manual_seed(0)
    attention = Attention({"hidden_size": 8, "num_attention_heads": 2,
                           "num_key_value_heads": 1, "rope_theta": 10_000.0}).eval()
    original = torch.randn(1, 4, 8)
    changed = original.clone()
    changed[:, 2:, :] += 100
    with torch.inference_mode():
        before = attention(original)
        after = attention(changed)
    torch.testing.assert_close(before[:, :2, :], after[:, :2, :], atol=1e-6, rtol=0)
    assert not torch.allclose(before[:, 2:, :], after[:, 2:, :])
