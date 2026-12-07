"""Serial Hugging Face greedy reference server for serving benchmarks.

Run from the repository root: python benchmarks/hf_reference_server.py --device cuda
Only the token-ID-returning subset of the completions API is supported.
"""
import argparse
import asyncio
import json
import logging
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList
from transformers.generation.streamers import BaseStreamer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inference_server.download_model import MODEL_ID, REVISION
from inference_server.incremental_decoder import IncrementalDecoder

LOGGER = logging.getLogger(__name__)


def _sse(payload):
    return f"data: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n"


def _error(message, status=400, param=None):
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": "invalid_request_error", "param": param, "code": None}})


def _validate(payload, model_id, max_output_tokens):
    if not isinstance(payload, dict):
        raise ValueError("body", "Expected a JSON object")
    unknown = set(payload) - {"model", "prompt", "max_tokens", "temperature", "n", "stream", "return_token_ids"}
    if unknown:
        raise ValueError(sorted(unknown)[0], "Unsupported parameter")
    if payload.get("model") != model_id:
        raise ValueError("model", f"Unknown model; expected {model_id}")
    if not isinstance(payload.get("prompt"), str) or not payload["prompt"]:
        raise ValueError("prompt", "prompt must be a nonempty string")
    count = payload.get("max_tokens", 16)
    if type(count) is not int or not 1 <= count <= max_output_tokens:
        raise ValueError("max_tokens", f"max_tokens must be an integer from 1 to {max_output_tokens}")
    temperature = payload.get("temperature", 0)
    if type(temperature) not in (int, float) or temperature != 0:
        raise ValueError("temperature", "Only temperature=0 is supported")
    if type(payload.get("n", 1)) is not int or payload.get("n", 1) != 1:
        raise ValueError("n", "Only n=1 is supported")
    stream = payload.get("stream", False)
    if type(stream) is not bool:
        raise ValueError("stream", "stream must be a boolean")
    if payload.get("return_token_ids") is not True:
        raise ValueError("return_token_ids", "return_token_ids must be true")
    return payload["prompt"], count, stream


class _Cancelled(StoppingCriteria):
    def __init__(self, cancelled):
        self.cancelled = cancelled

    def __call__(self, input_ids, scores, **kwargs):
        return torch.full((input_ids.shape[0],), self.cancelled.is_set(), dtype=torch.bool, device=input_ids.device)


class _TokenStreamer(BaseStreamer):
    """Forward the actual IDs from generate, skipping its initial prompt callback."""
    def __init__(self, tokenizer, emit, cancelled):
        self.decoder = IncrementalDecoder(tokenizer)
        self.emit = emit
        self.cancelled = cancelled
        self.prompt_received = False
        self.last_token = None
        self.count = 0

    def put(self, value):
        if not self.prompt_received:
            self.prompt_received = True
            return
        if self.cancelled.is_set():
            return
        if value.numel() != 1:
            raise ValueError("Only batch-size-one, single-token generation is supported")
        token_id = int(value.reshape(-1)[0].item())
        self.last_token = token_id
        self.count += 1
        self.emit({"kind": "token", "token_id": token_id, "text": self.decoder.push(token_id)})

    def end(self):
        pass  # Flush only after generate returns; exceptions are reported separately.


def _generate(model, tokenizer, prompt, max_tokens, emit, cancelled):
    try:
        if cancelled.is_set():
            return
        ids = tokenizer.encode(prompt, add_special_tokens=True)
        if not ids:
            raise ValueError("prompt produced no tokens")
        if cancelled.is_set():
            return
        input_ids = torch.tensor([ids], dtype=torch.long, device=model.device)
        emit({"kind": "prompt", "token_ids": ids})
        streamer = _TokenStreamer(tokenizer, emit, cancelled)
        with torch.inference_mode():
            model.generate(input_ids=input_ids, max_new_tokens=max_tokens, do_sample=False,
                           use_cache=True, eos_token_id=tokenizer.eos_token_id,
                           pad_token_id=tokenizer.pad_token_id, streamer=streamer,
                           stopping_criteria=StoppingCriteriaList([_Cancelled(cancelled)]))
        if not cancelled.is_set():
            reason = "stop" if streamer.last_token == tokenizer.eos_token_id else "length"
            emit({"kind": "finished", "reason": reason, "text": streamer.decoder.finish()})
    except Exception as exc:
        LOGGER.exception("Reference generation failed")
        if not cancelled.is_set():
            emit({"kind": "error", "message": f"{type(exc).__name__}: {exc}"})


def create_app(model, tokenizer, model_id=MODEL_ID, max_output_tokens=256):
    """Use a single FIFO executor so simultaneous HTTP requests run serially."""
    if max_output_tokens < 1:
        raise ValueError("max_output_tokens must be positive")
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="hf-reference")
    live = set()

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            for cancelled in list(live):
                cancelled.set()
            await asyncio.to_thread(executor.shutdown, wait=True, cancel_futures=True)

    app = FastAPI(lifespan=lifespan)

    @app.post("/v1/completions")
    async def completions(request: Request):
        try:
            payload = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            return _error("Request body must be valid JSON", param="body")
        try:
            prompt, max_tokens, stream = _validate(payload, model_id, max_output_tokens)
        except ValueError as exc:
            param, message = exc.args
            return _error(message, status=404 if param == "model" else 400, param=param)
        queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        cancelled = threading.Event()
        live.add(cancelled)
        completion_id = "cmpl-" + uuid.uuid4().hex
        created = int(time.time())

        def emit(event):
            loop.call_soon_threadsafe(queue.put_nowait, event)

        future = executor.submit(_generate, model, tokenizer, prompt, max_tokens, emit, cancelled)

        def chunk(text, token_ids, finish_reason=None):
            return {"id": completion_id, "object": "text_completion", "created": created, "model": model_id,
                    "choices": [{"text": text, "index": 0, "logprobs": None,
                                 "finish_reason": finish_reason, "token_ids": token_ids}]}

        def close():
            cancelled.set()
            future.cancel()
            live.discard(cancelled)

        async def events():
            prompt_ids = None
            first_token = True
            try:
                while True:
                    event = await queue.get()
                    if event["kind"] == "prompt":
                        prompt_ids = event["token_ids"]
                    elif event["kind"] == "token":
                        item = chunk(event["text"], [event["token_id"]])
                        if first_token:
                            item["prompt_token_ids"] = prompt_ids
                            first_token = False
                        yield _sse(item)
                    elif event["kind"] == "finished":
                        yield _sse(chunk(event["text"], [], event["reason"]))
                        yield "data: [DONE]\n\n"
                        return
                    else:
                        yield _sse({"error": {"message": event["message"], "type": "server_error", "param": None, "code": "generation_error"}})
                        yield "data: [DONE]\n\n"
                        return
            finally:
                close()

        if stream:
            return StreamingResponse(events(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        pieces, output_ids, prompt_ids = [], [], None
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.2)
                except TimeoutError:
                    if await request.is_disconnected():
                        raise asyncio.CancelledError("Client disconnected")
                    continue
                if event["kind"] == "prompt":
                    prompt_ids = event["token_ids"]
                elif event["kind"] == "token":
                    pieces.append(event["text"])
                    output_ids.append(event["token_id"])
                elif event["kind"] == "finished":
                    pieces.append(event["text"])
                    item = chunk("".join(pieces), output_ids, event["reason"])
                    item["prompt_token_ids"] = prompt_ids
                    return JSONResponse(item)
                else:
                    return JSONResponse(status_code=503, content={"error": {"message": event["message"], "type": "server_error", "param": None, "code": "generation_error"}})
        finally:
            close()

    return app


def main():
    import transformers
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="models/Qwen2.5-0.5B")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument("--max-output-tokens", type=int, default=256)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.float32,
                                                 attn_implementation="eager", local_files_only=True).to(args.device).eval()
    print(f"HF reference: expected_model={MODEL_ID} expected_revision={REVISION} local_path={args.model_dir} "
          f"torch={torch.__version__} transformers={transformers.__version__} device={args.device} "
          "dtype=float32 attention=eager greedy=true workers=1", flush=True)
    uvicorn.run(create_app(model, tokenizer, max_output_tokens=args.max_output_tokens),
                host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
