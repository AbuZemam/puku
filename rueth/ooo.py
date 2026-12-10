"""The out-of-order gap coordinator (strict sequential execution)."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from .strict import strict_json_equal


@dataclass
class PendingEvent:
    seq: int
    payload: dict[str, Any]
    future: asyncio.Future
    resolved: bool = False


@dataclass
class GapCoordinator:
    next_expected_seq: int = 1
    pending: dict[int, PendingEvent] = field(default_factory=dict)
    gap_timeout_ms: int = 1500
    _timer: asyncio.Task | None = None
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    _processing: bool = False
    _active: dict[int, PendingEvent] = field(default_factory=dict)
    _process_fn: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None = None

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    def _arm_timer(self) -> None:
        self._cancel_timer()
        self._timer = asyncio.ensure_future(self._fire_gap())

    async def _fire_gap(self) -> None:
        try:
            await asyncio.sleep(self.gap_timeout_ms / 1000.0)
        except asyncio.CancelledError:
            return

        should_run = False
        async with self._lock:
            self._timer = None
            if not self.pending or self._processing:
                return
            lowest = min(self.pending.keys())
            if lowest > self.next_expected_seq:
                self.next_expected_seq = lowest
            if self.next_expected_seq in self.pending:
                self._processing = True
                should_run = True

        if should_run:
            await self._run_loop()

    async def _run_loop(self) -> None:
        while True:
            entry: PendingEvent | None = None
            process_fn = self._process_fn
            async with self._lock:
                if self.next_expected_seq in self.pending:
                    entry = self.pending.pop(self.next_expected_seq)
                    self._active[entry.seq] = entry
                    self._cancel_timer()
                else:
                    self._processing = False
                    if self.pending and self._timer is None:
                        self._arm_timer()
                    return

            assert entry is not None and process_fn is not None
            try:
                response = await process_fn(entry.payload)
            except Exception as exc:
                async with self._lock:
                    self._active.pop(entry.seq, None)
                    self.next_expected_seq = entry.seq + 1
                if not entry.future.done():
                    entry.future.set_exception(exc)
                continue

            async with self._lock:
                self._active.pop(entry.seq, None)
                self.next_expected_seq = entry.seq + 1
            if not entry.future.done():
                entry.future.set_result(response)

    async def submit(
        self,
        seq: int,
        payload: dict[str, Any],
        process: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    ) -> dict[str, Any]:
        should_run = False
        wait_future: asyncio.Future | None = None

        async with self._lock:
            self._process_fn = process

            # In-flight duplicate (currently executing)
            active_entry = self._active.get(seq)
            if active_entry is not None:
                if not strict_json_equal(active_entry.payload, payload):
                    return {"__mismatch__": True, "seq": seq}
                wait_future = active_entry.future
            elif seq < self.next_expected_seq:
                return {"__stale__": True, "seq": seq}
            else:
                existing = self.pending.get(seq)
                if existing is not None:
                    if not strict_json_equal(existing.payload, payload):
                        return {"__mismatch__": True, "seq": seq}
                    wait_future = existing.future
                else:
                    fut = asyncio.get_running_loop().create_future()
                    self.pending[seq] = PendingEvent(seq=seq, payload=payload, future=fut)
                    wait_future = fut
                    if seq == self.next_expected_seq:
                        if not self._processing:
                            self._processing = True
                            self._cancel_timer()
                            should_run = True
                    else:
                        if not self._processing and self._timer is None:
                            self._arm_timer()

        if should_run:
            await self._run_loop()

        assert wait_future is not None
        return await wait_future

    def cancel(self) -> None:
        self._cancel_timer()
