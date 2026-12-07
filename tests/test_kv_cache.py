"""Focused cache invariants using a small transformer and deterministic inputs."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_server.model import QwenForCausalLM


def make_tiny_model():
    torch.manual_seed(7)
    return QwenForCausalLM({
        "model_type": "qwen2", "tie_word_embeddings": True, "hidden_act": "silu",
        "hidden_size": 8, "intermediate_size": 16, "num_attention_heads": 2,
        "num_key_value_heads": 1, "num_hidden_layers": 2, "vocab_size": 32,
        "rms_norm_eps": 1e-6, "rope_theta": 10000.0, "max_position_embeddings": 32,
    }).eval()


def test_chunked_cache_matches_full_forward():
    model = make_tiny_model()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
    cache = model.create_cache(6)
    with torch.inference_mode():
        full = model(ids)
        chunks = [model(ids[:, :3], cache=cache), model(ids[:, 3:5], cache=cache),
                  model(ids[:, 5:], cache=cache)]
    torch.testing.assert_close(torch.cat(chunks, dim=1), full, atol=1e-6, rtol=1e-5)
    assert cache.length == ids.shape[1]
    assert cache.keys.shape == (2, 1, 6, 4)


def test_reset_reuses_storage_without_leaking_history():
    model = make_tiny_model()
    first = torch.tensor([[1, 2, 3, 4]])
    second = torch.tensor([[9, 8]])
    cache = model.create_cache(8)
    pointer = cache.keys.data_ptr()
    with torch.inference_mode():
        model(first, cache=cache)
        cache.reset()
        assert cache.length == 0 and cache.keys.data_ptr() == pointer
        torch.testing.assert_close(model(second, cache=cache), model(second), atol=1e-6, rtol=1e-5)
    assert cache.length == second.shape[1]


def test_overflow_is_rejected_before_mutation():
    model = make_tiny_model()
    cache = model.create_cache(3)
    with torch.inference_mode():
        model(torch.tensor([[1, 2]]), cache=cache)
        saved = cache.keys[:, :, :cache.length].clone()
        with pytest.raises(ValueError, match="capacity"):
            model(torch.tensor([[3, 4]]), cache=cache)
    assert cache.length == 2
    assert torch.equal(saved, cache.keys[:, :, :cache.length])


def test_cache_rejects_batches_gradients_and_context_overflow():
    model = make_tiny_model()
    with pytest.raises(ValueError, match="context length"):
        model.create_cache(33)
    cache = model.create_cache(5)
    with pytest.raises(RuntimeError, match="inference-only"):
        model(torch.tensor([[1]]), cache=cache)
    with torch.inference_mode(), pytest.raises(ValueError, match="one sequence"):
        model(torch.tensor([[1], [2]]), cache=cache)
    assert cache.length == 0
