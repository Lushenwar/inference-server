"""Run the learning server with a loopback-only cache diagnostics endpoint."""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import uvicorn
from transformers import AutoTokenizer

from inference_server.server import ServerSettings, create_app
from inference_server.weights import load_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attention-backend', choices=['torch', 'triton'], required=True)
    parser.add_argument('--model-dir', default='models/Qwen2.5-0.5B')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--pool-blocks', type=int, default=640)
    parser.add_argument('--max-active', type=int, default=64)
    parser.add_argument('--max-output-tokens', type=int, default=32)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    model = load_model(args.model_dir, device='cuda')
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    settings = ServerSettings(pool_blocks=args.pool_blocks, max_active=args.max_active,
                              max_output_tokens=args.max_output_tokens, pool_backend='pooled',
                              attention_backend=args.attention_backend)
    app = create_app(model, tokenizer, settings)

    @app.get('/benchmark/cache')
    async def cache_snapshot():
        worker = app.state.worker
        snapshot = await asyncio.wrap_future(worker.snapshot())
        snapshot['reserved_bytes'] = worker.scheduler.allocator.live_tensor_bytes
        return snapshot

    uvicorn.run(app, host='127.0.0.1', port=args.port, workers=1)


if __name__ == '__main__':
    main()
