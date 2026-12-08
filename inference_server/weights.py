"""Read a Qwen config and assign safetensors weights without HF model classes."""
import json
from pathlib import Path

import torch
from safetensors.torch import load_file

from inference_server.model import QwenForCausalLM


def load_model(model_dir, device="cpu", dtype=torch.float32):
    model_dir = Path(model_dir)
    with (model_dir / "config.json").open(encoding="utf-8") as file:
        config = json.load(file)

    # Meta construction avoids first allocating and initializing a full random model.
    with torch.device("meta"):
        model = QwenForCausalLM(config)
    tensors = load_file(str(model_dir / "model.safetensors"), device="cpu")
    state = {name: value.to(device=device, dtype=dtype) for name, value in tensors.items()}
    model.load_state_dict(state, strict=True, assign=True)
    return model.eval()
