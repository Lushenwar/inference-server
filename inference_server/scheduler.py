"""Iteration-level, single-worker continuous batching with recompute preemption.

The scheduler is synchronous and not thread-safe. A future API layer can submit
requests between calls to step() and consume the emitted token events.
"""
from dataclasses import dataclass, field

import torch

from inference_server.paged_cache import BLOCK_SIZE, OutOfBlocks


@dataclass
class Request:
    request_id: str
    prompt_ids: tuple[int, ...]
    max_new_tokens: int
    stop_token_id: int | None
    order: int
    cache: object
    status: str = "waiting"
    generated: list[int] = field(default_factory=list)
    prefill_tokens: list[int] = field(default_factory=list)
    prefill_cursor: int = 0
    eligible_iteration: int = 0
    finish_reason: str | None = None


class ContinuousScheduler:
    """One worker, one exclusive block pool, deterministic age-based priority."""
    def __init__(self, model, allocator, *, max_active=8, prefill_token_budget=128, prefill_chunk_size=32):
        if min(max_active, prefill_token_budget, prefill_chunk_size) < 1:
            raise ValueError("Scheduler limits must be positive")
        if allocator.allocated_blocks:
            raise ValueError("The scheduler requires an empty, exclusively owned block allocator")
        self.model = model
        self.allocator = allocator
        self.max_active = max_active
        self.prefill_token_budget = prefill_token_budget
        self.prefill_chunk_size = prefill_chunk_size
        self.requests = {}
        self.trace = []
        self.iteration = 0
        self._next_order = 0
        self.device = model.model.embed_tokens.weight.device

    def _emit(self, kind, **fields):
        self.trace.append({"iteration": self.iteration, "kind": kind, **fields})

    def submit(self, request_id, prompt_ids, max_new_tokens, stop_token_id=None):
        if not isinstance(request_id, str) or not request_id or request_id in self.requests:
            raise ValueError("Request ID must be a new nonempty string")
        prompt_ids = tuple(prompt_ids)
        vocab_size = self.model.model.embed_tokens.num_embeddings
        if not prompt_ids or any(type(token) is not int or token < 0 or token >= vocab_size for token in prompt_ids):
            raise ValueError("Prompt must contain valid integer token IDs")
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if stop_token_id is not None and (type(stop_token_id) is not int or not 0 <= stop_token_id < vocab_size):
            raise ValueError("stop_token_id must be a valid token ID")
        # The final generated token is selected but never needs to be processed.
        capacity = len(prompt_ids) + max_new_tokens - 1
        if capacity > self.model.max_positions:
            raise ValueError("Request exceeds the model context limit")
        if (capacity + BLOCK_SIZE - 1) // BLOCK_SIZE > self.allocator.max_blocks:
            raise ValueError("Request cannot fit in the block pool even when running alone")
        cache = self.model.create_paged_cache(self.allocator, capacity)
        request = Request(request_id, prompt_ids, max_new_tokens, stop_token_id,
                          self._next_order, cache)
        self._next_order += 1
        self.requests[request_id] = request
        self._emit("queued", request_id=request_id)
        return request

    def cancel(self, request_id):
        """Cancel at an iteration boundary and release the request's blocks."""
        request = self.requests.get(request_id)
        if request is None or request.status in ("finished", "cancelled"):
            return False
        request.cache.reset()
        request.status = "cancelled"
        request.finish_reason = "cancelled"
        self._emit("cancelled", request_id=request_id)
        return True

    def forget(self, request_id):
        """Discard terminal request state after its consumer has been notified."""
        request = self.requests[request_id]
        if request.status not in ("finished", "cancelled"):
            raise ValueError("Cannot forget an unfinished request")
        del self.requests[request_id]

    def _active(self):
        return [request for request in self.requests.values() if request.status in ("prefill", "decode")]

    def _admit(self):
        available = self.max_active - len(self._active())
        waiting = (r for r in self.requests.values()
                   if r.status == "waiting" and r.eligible_iteration <= self.iteration)
        for request in sorted(waiting, key=lambda r: r.order)[:available]:
            # Generated[-1] is pending for the next decode and is not cached yet.
            request.prefill_tokens = list(request.prompt_ids) + request.generated[:-1]
            request.prefill_cursor = 0
            request.status = "prefill"
            self._emit("admitted", request_id=request.request_id, resuming=bool(request.generated))

    def _preempt(self, request):
        blocks = len(request.cache.block_table)
        request.cache.reset()
        request.status = "waiting"
        request.prefill_cursor = 0
        request.prefill_tokens = []
        request.eligible_iteration = self.iteration + 1
        self._emit("preempted", request_id=request.request_id, released_blocks=blocks)

    def _finish(self, request, reason):
        request.cache.reset()
        request.status = "finished"
        request.finish_reason = reason
        self._emit("finished", request_id=request.request_id, reason=reason)

    def _accept_token(self, request, token):
        request.generated.append(token)
        self._emit("token", request_id=request.request_id, token_id=token,
                   token_index=len(request.generated) - 1)
        if request.stop_token_id is not None and token == request.stop_token_id:
            self._finish(request, "stop")
        elif len(request.generated) >= request.max_new_tokens:
            self._finish(request, "length")
        else:
            request.status = "decode"

    def _run_iteration(self, planned):
        """Run decode tokens and prefill chunks in one packed forward.

        One forward per iteration pays the per-forward kernel-launch cost once instead
        of once per phase. On OutOfBlocks, evict the youngest active request and retry.
        """
        while planned:
            items = [(torch.tensor(tokens, device=self.device, dtype=torch.long), request.cache)
                     for request, tokens in planned]
            try:
                with torch.inference_mode():
                    logits = self.model.forward_packed(items)
            except OutOfBlocks:
                active = self._active()
                if len(active) <= 1:
                    raise RuntimeError("A request that fits alone could not reserve its blocks")
                victim = max(active, key=lambda request: request.order)
                self._preempt(victim)
                planned = [(request, tokens) for request, tokens in planned if request is not victim]
                continue
            choices = logits.argmax(dim=-1).tolist()
            for phase in ("decode", "prefill"):
                group = [(request, tokens) for request, tokens in planned if request.status == phase]
                if group:
                    self._emit("batch", phase=phase, request_ids=[r.request_id for r, _ in group],
                               token_counts=[len(tokens) for _, tokens in group])
            for (request, tokens), token in zip(planned, choices):
                if request.status == "decode":
                    self._accept_token(request, token)
                else:
                    request.prefill_cursor += len(tokens)
                    self._emit("prefill_chunk", request_id=request.request_id,
                               token_count=len(tokens), cursor=request.prefill_cursor)
                    if request.prefill_cursor == len(request.prefill_tokens):
                        if request.generated:
                            # Cache rebuilt through generated[-2]; do not emit it again.
                            request.status = "decode"
                            self._emit("recomputed", request_id=request.request_id)
                        else:
                            self._accept_token(request, token)
            return

    def step(self):
        """Admit, then run every decode token and a bounded prefill in one forward; return events.

        A slot freed by a request finishing in this step is filled in the next step.
        """
        if all(request.status in ("finished", "cancelled") for request in self.requests.values()):
            return []
        start = len(self.trace)
        self.iteration += 1
        self._admit()
        planned = [(request, [request.generated[-1]]) for request in self._active() if request.status == "decode"]
        remaining = self.prefill_token_budget
        for request in self._active():
            if request.status != "prefill" or remaining == 0:
                continue
            count = min(self.prefill_chunk_size, remaining,
                        len(request.prefill_tokens) - request.prefill_cursor)
            tokens = request.prefill_tokens[request.prefill_cursor:request.prefill_cursor + count]
            planned.append((request, tokens))
            remaining -= count
        self._run_iteration(planned)
        return self.trace[start:]

    def run_until_complete(self, max_iterations):
        """Run a finite workload, raising instead of looping forever."""
        if max_iterations < 1:
            raise ValueError("max_iterations must be positive")
        for _ in range(max_iterations):
            if all(request.status in ("finished", "cancelled") for request in self.requests.values()):
                return
            self.step()
        raise RuntimeError("Scheduler did not finish within max_iterations")
