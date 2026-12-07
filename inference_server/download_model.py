"""Download the exact Qwen checkpoint used by the milestone 1 tests."""
from huggingface_hub import snapshot_download

MODEL_ID = "Qwen/Qwen2.5-0.5B"
REVISION = "060db6499f32faf8b98477b0a26969ef7d8b9987"
ALLOW_PATTERNS = ["config.json", "model.safetensors", "tokenizer.json",
                  "tokenizer_config.json", "vocab.json", "merges.txt"]

if __name__ == "__main__":
    path = snapshot_download(
        repo_id=MODEL_ID,
        revision=REVISION,
        local_dir="models/Qwen2.5-0.5B",
        allow_patterns=ALLOW_PATTERNS,
    )
    print(f"Downloaded {MODEL_ID} at {REVISION} to {path}")
