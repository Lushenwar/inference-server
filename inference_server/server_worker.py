"""Single-owner scheduler worker and bounded per-client async event queues."""
import asyncio
import logging
import queue
import threading
from concurrent.futures import Future, InvalidStateError

log = logging.getLogger(__name__)


class ClientChannel:
    """Deliver worker events on the owning asyncio loop without blocking it."""
    def __init__(self, loop, worker, request_id, max_buffer):
        self.loop = loop
        self.worker = worker
        self.request_id = request_id
        self.events = asyncio.Queue(maxsize=max_buffer)
        self.closed = False
        self.failed = False
        self.closed_event = threading.Event()

    def post(self, event):
        post_all([(self, event)])

    def _deliver(self, event):
        if self.closed or self.failed:
            return
        if self.events.full():
            # Do not block the shared worker on one slow/disconnected consumer.
            self.failed = True
            while not self.events.empty():
                self.events.get_nowait()
            self.events.put_nowait({"kind": "error", "message": "Client event buffer overflow"})
            self.worker.cancel(self.request_id)
            return
        self.events.put_nowait(event)

    def close(self):
        if not self.closed:
            self.closed = True
            self.closed_event.set()
            self.worker.cancel(self.request_id)


def _deliver_all(posts):
    for channel, event in posts:
        channel._deliver(event)


def post_all(posts):
    """Hand a step's events to their loops with one thread-safe call per loop, not one per event."""
    by_loop = {}
    for channel, event in posts:
        by_loop.setdefault(channel.loop, []).append((channel, event))
    for loop, items in by_loop.items():
        try:
            loop.call_soon_threadsafe(_deliver_all, items)
        except RuntimeError:
            # The loop can already be closed while the worker is stopping.
            for channel, _ in items:
                channel.worker.cancel(channel.request_id)


def _resolve(future, result=None, error=None):
    """A disconnected client may cancel its acknowledgement future."""
    try:
        if error is None:
            future.set_result(result)
        else:
            future.set_exception(error)
    except InvalidStateError:
        pass


class SchedulerWorker:
    """The only thread that calls submit, step, cancel, or forget on a scheduler."""
    def __init__(self, scheduler, max_commands_per_iteration=64):
        self.scheduler = scheduler
        self.commands = queue.Queue()
        self.channels = {}
        self.max_commands_per_iteration = max_commands_per_iteration
        self._thread = threading.Thread(target=self._run, name="inference-worker", daemon=True)
        self._stopping = False

    def start(self):
        self._thread.start()

    def submit(self, request_id, prompt_ids, max_tokens, stop_token_id, channel):
        future = Future()
        self.commands.put(("submit", (request_id, prompt_ids, max_tokens, stop_token_id, channel), future))
        return future

    def cancel(self, request_id):
        self.commands.put(("cancel", request_id, None))

    def snapshot(self):
        """Return a thread-safe diagnostic snapshot for tests and operations."""
        future = Future()
        self.commands.put(("snapshot", None, future))
        return future

    def close(self):
        self.commands.put(("stop", None, None))
        self._thread.join()

    def _handle(self, command):
        kind, data, future = command
        if kind == "submit":
            request_id, prompt_ids, max_tokens, stop_token_id, channel = data
            try:
                self.scheduler.submit(request_id, prompt_ids, max_tokens, stop_token_id=stop_token_id)
                self.channels[request_id] = channel
            except Exception as exc:
                _resolve(future, error=exc)
            else:
                _resolve(future)
        elif kind == "cancel":
            if data in self.scheduler.requests:
                self.scheduler.cancel(data)
                self.scheduler.forget(data)
            self.channels.pop(data, None)
        elif kind == "snapshot":
            _resolve(future, {"live_requests": len(self.channels),
                              "live_blocks": self.scheduler.allocator.allocated_blocks,
                              "iteration": self.scheduler.iteration})
        elif kind == "stop":
            self._stopping = True
        else:
            raise ValueError(f"Unknown worker command: {kind}")

    def _deliver_step(self, events):
        posts = []
        for event in events:
            kind = event["kind"]
            if kind == "token":
                channel = self.channels.get(event["request_id"])
                if channel is not None:
                    posts.append((channel, {"kind": "token", "token_id": event["token_id"]}))
            elif kind == "finished":
                request_id = event["request_id"]
                request = self.scheduler.requests[request_id]
                channel = self.channels.pop(request_id, None)
                if channel is not None:
                    posts.append((channel, {"kind": "finished", "reason": event["reason"],
                                            "prompt_tokens": len(request.prompt_ids),
                                            "completion_tokens": len(request.generated)}))
                self.scheduler.forget(request_id)
        post_all(posts)

    def _fail_active(self):
        log.exception("Scheduler iteration failed")
        for request_id, channel in list(self.channels.items()):
            channel.post({"kind": "error", "message": "Inference worker failed"})
            self.scheduler.cancel(request_id)
            self.scheduler.forget(request_id)
        self.channels.clear()

    def _run(self):
        while not self._stopping:
            # Block only when idle; otherwise process commands between iterations.
            if not self.channels:
                self._handle(self.commands.get())
            for _ in range(self.max_commands_per_iteration):
                try:
                    command = self.commands.get_nowait()
                except queue.Empty:
                    break
                self._handle(command)
            if self._stopping:
                break
            if self.channels:
                try:
                    self._deliver_step(self.scheduler.step())
                except Exception:
                    self._fail_active()
            # Trace is useful for standalone tests but must not grow indefinitely in a server.
            self.scheduler.trace.clear()
        for request_id, channel in list(self.channels.items()):
            self.scheduler.cancel(request_id)
            self.scheduler.forget(request_id)
            channel.post({"kind": "error", "message": "Inference worker stopped"})
        self.channels.clear()
