"""Bounded chat work, FIFO admission, deadlines and upstream socket cancellation."""

import asyncio
import os
import socket
import threading
import time
from collections import deque
from concurrent.futures import TimeoutError as FutureTimeoutError

import anyio


class Interrupted(Exception):
    pass


class Job:
    def __init__(self, request_id, timeout):
        self.id = request_id
        self.timeout = timeout
        self.deadline = None
        self.stopped = threading.Event()
        self.reason = "cancelled"
        self.socket = None
        self.lock = threading.Lock()
        self.active = False

    def check(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            self.stop("timeout")
        if self.stopped.is_set():
            raise Interrupted(self.reason)

    def bind(self, sock):
        with self.lock:
            self.socket = sock
        self.check()

    def stop(self, reason="cancelled"):
        with self.lock:
            if not self.stopped.is_set():
                self.reason = reason
            self.stopped.set()
            sock = self.socket
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class ChatQueue:
    def __init__(self, concurrency=1, capacity=4, wait_seconds=30, timeout=120):
        self.concurrency = concurrency
        self.capacity = capacity
        self.wait_seconds = wait_seconds
        self.timeout = timeout
        self.jobs = {}
        self.waiting = deque()

    def reserve(self, request_id):
        if request_id in self.jobs:
            raise ValueError("duplicate")
        if len(self.jobs) >= self.concurrency + self.capacity:
            raise ValueError("full")
        job = Job(request_id, self.timeout)
        self.jobs[request_id] = job
        self.waiting.append(job)
        return job

    async def acquire(self, job):
        began = time.monotonic()
        while True:
            job.check()
            active = sum(j.active for j in self.jobs.values())
            if self.waiting and self.waiting[0] is job and active < self.concurrency:
                self.waiting.popleft()
                job.active = True
                job.deadline = time.monotonic() + self.timeout
                return
            if time.monotonic() - began >= self.wait_seconds:
                raise Interrupted("queue_timeout")
            await asyncio.sleep(0.05)

    def release(self, job):
        self.jobs.pop(job.id, None)
        if job in self.waiting:
            self.waiting.remove(job)

    def status(self):
        return dict(
            active=sum(j.active for j in self.jobs.values()),
            queued=len(self.waiting),
            concurrency=self.concurrency,
            queue_capacity=self.capacity,
            timeout_seconds=self.timeout,
            queue_timeout_seconds=self.wait_seconds,
        )


def configured_queue():
    def bounded(name, default, lower, upper):
        try:
            return max(lower, min(upper, int(os.environ.get(name, default))))
        except ValueError:
            return default

    return ChatQueue(
        bounded("PHASE2_AGENT_CONCURRENCY", 1, 1, 4),
        bounded("PHASE2_AGENT_QUEUE_SIZE", 4, 0, 16),
        bounded("PHASE2_AGENT_QUEUE_TIMEOUT", 30, 1, 120),
        bounded("PHASE2_AGENT_TIMEOUT", 120, 10, 300),
    )


async def events(job, producer):
    """A bounded bridge; cancellation interrupts the active HTTP socket, not just the UI."""
    channel = asyncio.Queue(maxsize=32)
    loop = asyncio.get_running_loop()
    finished = threading.Event()

    def work():
        def send(event):
            future = asyncio.run_coroutine_threadsafe(channel.put(event), loop)
            while True:
                try:
                    # Wake as soon as the consumer accepts the event. Waiting on
                    # job.stopped instead imposed a 50ms sleep on almost every token.
                    future.result(timeout=0.05)
                    return True
                except FutureTimeoutError:
                    if job.stopped.is_set():
                        future.cancel()
                        return False

        iterator = None
        try:
            iterator = iter(producer())
            for event in iterator:
                job.check()
                if not send(event):
                    return
        except Interrupted:
            pass
        except Exception:
            # No prompts, tool results or raw exceptions in logs/UI.
            if not job.stopped.is_set():
                send(dict(type="error", message="请求处理失败，请重试。"))
        finally:
            try:
                if iterator is not None and hasattr(iterator, "close"):
                    iterator.close()
            finally:
                finished.set()

    worker = threading.Thread(target=work, name="phase2-agent", daemon=True)
    worker.start()
    try:
        while not finished.is_set() or not channel.empty():
            job.check()
            try:
                yield await asyncio.wait_for(channel.get(), timeout=0.1)
            except asyncio.TimeoutError:
                pass
    finally:
        job.stop()
        # Keep the admission slot until the worker actually exits (including a data query).
        with anyio.CancelScope(shield=True):
            while not finished.is_set():
                await asyncio.sleep(0.05)
