"""A small OpenAI-compatible greedy completions API over the learning scheduler."""
import argparse
import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass

import torch
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoTokenizer

from inference_server.download_model import MODEL_ID
from inference_server.incremental_decoder import IncrementalDecoder
from inference_server.scheduler import ContinuousScheduler
from inference_server.server_worker import ClientChannel, SchedulerWorker
from inference_server.weights import load_model


@dataclass(frozen=True)
class ServerSettings:
    model_id: str = MODEL_ID
    pool_blocks: int = 256
    max_active: int = 16
    prefill_token_budget: int = 256
    prefill_chunk_size: int = 32
    max_output_tokens: int = 256
    max_inflight: int = 128
    event_buffer: int = 128
    pool_backend: str = "pooled"
    attention_backend: str = "torch"


def api_error(message, *, status=400, param=None, code=None, error_type="invalid_request_error"):
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": error_type,
                                                               "param": param, "code": code}})


def validate_payload(payload, settings):
    """Return supported request fields, or raise ValueError with a parameter name."""
    if not isinstance(payload, dict):
        raise ValueError("body", "Expected a JSON object")
    allowed = {"model", "prompt", "max_tokens", "temperature", "n", "stream", "return_token_ids"}
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ValueError(unknown[0], f"Unsupported parameter: {unknown[0]}")
    if payload.get("model") != settings.model_id:
        raise ValueError("model", f"Unknown model; expected {settings.model_id}")
    prompt = payload.get("prompt")
    if not isinstance(prompt, str) or not prompt:
        raise ValueError("prompt", "prompt must be a nonempty string")
    max_tokens = payload.get("max_tokens", 16)
    if type(max_tokens) is not int or not 1 <= max_tokens <= settings.max_output_tokens:
        raise ValueError("max_tokens", f"max_tokens must be an integer from 1 to {settings.max_output_tokens}")
    temperature = payload.get("temperature", 0)
    if type(temperature) not in (int, float) or temperature != 0:
        raise ValueError("temperature", "Only greedy decoding with temperature 0 is supported")
    n = payload.get("n", 1)
    if type(n) is not int or n != 1:
        raise ValueError("n", "Only n=1 is supported")
    stream = payload.get("stream", False)
    if type(stream) is not bool:
        raise ValueError("stream", "stream must be a boolean")
    return_token_ids = payload.get("return_token_ids", False)
    if type(return_token_ids) is not bool:
        raise ValueError("return_token_ids", "return_token_ids must be a boolean")
    return {"prompt": prompt, "max_tokens": max_tokens, "stream": stream,
            "return_token_ids": return_token_ids}


def completion_chunk(completion_id, created, model_id, text, finish_reason=None):
    return {"id": completion_id, "object": "text_completion", "created": created, "model": model_id,
            "choices": [{"text": text, "index": 0, "logprobs": None, "finish_reason": finish_reason}]}


def sse(data):
    return f"data: {json.dumps(data, ensure_ascii=False, separators=(',', ':'))}\n\n"


async def next_event(channel, request):
    """Wait without leaking a non-streaming request after a client disconnects."""
    while True:
        try:
            return await asyncio.wait_for(channel.events.get(), timeout=0.2)
        except TimeoutError:
            if await request.is_disconnected():
                raise asyncio.CancelledError("Client disconnected")


def resolve_attention_backend(choice, device, pool_backend):
    """auto picks Triton on CUDA with the fixed pool when Triton is installed, else PyTorch."""
    if choice != "auto":
        return choice
    import importlib.util
    if device == "cuda" and pool_backend == "pooled" and importlib.util.find_spec("triton"):
        return "triton"
    return "torch"


def create_app(model, tokenizer, settings=ServerSettings()):
    """Construct an app around an already-loaded model and Qwen tokenizer."""
    if min(settings.pool_blocks, settings.max_active, settings.prefill_token_budget,
           settings.prefill_chunk_size, settings.max_output_tokens, settings.max_inflight,
           settings.event_buffer) < 1:
        raise ValueError("All server limits must be positive")
    if settings.pool_backend == "lazy" and settings.attention_backend == "torch":
        pool = model.create_paged_allocator(settings.pool_blocks)
    else:
        pool = model.create_paged_allocator(settings.pool_blocks, pool_backend=settings.pool_backend,
                                            attention_backend=settings.attention_backend)
    scheduler = ContinuousScheduler(model, pool, max_active=settings.max_active,
                                    prefill_token_budget=settings.prefill_token_budget,
                                    prefill_chunk_size=settings.prefill_chunk_size)
    worker = SchedulerWorker(scheduler)
    live_requests = set()

    @asynccontextmanager
    async def lifespan(app):
        worker.start()
        try:
            yield
        finally:
            await asyncio.to_thread(worker.close)

    app = FastAPI(lifespan=lifespan)
    app.state.worker = worker
    app.state.live_requests = live_requests

    @app.post("/v1/completions")
    async def completions(request: Request):
        try:
            payload = await request.json()
        except (json.JSONDecodeError, UnicodeDecodeError):
            return api_error("Request body must be valid JSON", param="body")
        try:
            fields = validate_payload(payload, settings)
        except ValueError as exc:
            param, message = exc.args
            return api_error(message, param=param, status=404 if param == "model" else 400,
                             code="model_not_found" if param == "model" else None)
        prompt_ids = await asyncio.to_thread(tokenizer.encode, fields["prompt"], add_special_tokens=True)
        if not prompt_ids:
            return api_error("prompt produced no tokens", param="prompt")
        if len(live_requests) >= settings.max_inflight:
            return api_error("Too many outstanding requests", status=503, error_type="server_error", code="overloaded")
        completion_id = "cmpl-" + uuid.uuid4().hex
        created = int(time.time())
        channel = ClientChannel(asyncio.get_running_loop(), worker, completion_id, settings.event_buffer)
        live_requests.add(completion_id)
        try:
            acknowledgement = worker.submit(completion_id, prompt_ids, fields["max_tokens"],
                                            tokenizer.eos_token_id, channel)
            await asyncio.shield(asyncio.wrap_future(acknowledgement))
        except ValueError as exc:
            channel.close()
            live_requests.discard(completion_id)
            return api_error(str(exc), param="max_tokens")
        except BaseException:
            channel.close()
            live_requests.discard(completion_id)
            raise

        async def stream_events():
            decoder = IncrementalDecoder(tokenizer)
            first_token = True
            try:
                while True:
                    event = await channel.events.get()
                    if event["kind"] == "token":
                        text = decoder.push(event["token_id"])
                        if text or fields["return_token_ids"]:
                            chunk = completion_chunk(completion_id, created, settings.model_id, text)
                            if fields["return_token_ids"]:
                                chunk["choices"][0]["token_ids"] = [event["token_id"]]
                                if first_token:
                                    chunk["prompt_token_ids"] = prompt_ids
                            first_token = False
                            yield sse(chunk)
                    elif event["kind"] == "finished":
                        tail = decoder.finish()
                        if tail:
                            chunk = completion_chunk(completion_id, created, settings.model_id, tail)
                            if fields["return_token_ids"]:
                                chunk["choices"][0]["token_ids"] = []
                            yield sse(chunk)
                        chunk = completion_chunk(completion_id, created, settings.model_id, "", event["reason"])
                        if fields["return_token_ids"]:
                            chunk["choices"][0]["token_ids"] = []
                        yield sse(chunk)
                        yield "data: [DONE]\n\n"
                        return
                    else:
                        yield sse({"error": {"message": event["message"], "type": "server_error", "param": None, "code": None}})
                        yield "data: [DONE]\n\n"
                        return
            finally:
                channel.close()
                live_requests.discard(completion_id)

        if fields["stream"]:
            return StreamingResponse(stream_events(), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        decoder = IncrementalDecoder(tokenizer)
        parts = []
        token_ids = []
        try:
            while True:
                event = await next_event(channel, request)
                if event["kind"] == "token":
                    token_ids.append(event["token_id"])
                    parts.append(decoder.push(event["token_id"]))
                elif event["kind"] == "finished":
                    parts.append(decoder.finish())
                    result = completion_chunk(completion_id, created, settings.model_id,
                                              "".join(parts), event["reason"])
                    result["usage"] = {"prompt_tokens": event["prompt_tokens"],
                                       "completion_tokens": event["completion_tokens"],
                                       "total_tokens": event["prompt_tokens"] + event["completion_tokens"]}
                    if fields["return_token_ids"]:
                        result["prompt_token_ids"] = prompt_ids
                        result["choices"][0]["token_ids"] = token_ids
                    return JSONResponse(result)
                else:
                    return api_error(event["message"], status=503, error_type="server_error", code="worker_error")
        finally:
            channel.close()
            live_requests.discard(completion_id)

    return app


def main():
    import uvicorn
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", default="models/Qwen2.5-0.5B")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--pool-blocks", type=int, default=256)
    parser.add_argument("--pool-backend", choices=["lazy", "pooled"], default="pooled",
                        help="KV cache allocator; pooled (one fixed pool at startup) is the default")
    parser.add_argument("--attention-backend", choices=["auto", "torch", "triton"], default="auto",
                        help="auto (default): Triton on CUDA with the fixed pool, otherwise PyTorch")
    parser.add_argument("--max-active", type=int, default=16)
    parser.add_argument("--max-output-tokens", type=int, default=256)
    parser.add_argument("--prefill-token-budget", type=int, default=ServerSettings.prefill_token_budget,
                        help="most prompt tokens prefilled per scheduler step")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="float32",
                        help="model, KV cache and activation dtype; float32 is the correctness reference")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    model = load_model(args.model_dir, device=args.device, dtype=getattr(torch, args.dtype))
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    settings = ServerSettings(pool_blocks=args.pool_blocks, max_active=args.max_active,
                              max_output_tokens=args.max_output_tokens, pool_backend=args.pool_backend,
                              prefill_token_budget=args.prefill_token_budget,
                              attention_backend=resolve_attention_backend(
                                  args.attention_backend, args.device, args.pool_backend))
    print(f"attention backend: {settings.attention_backend}, dtype: {args.dtype}", flush=True)
    uvicorn.run(create_app(model, tokenizer, settings), host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
