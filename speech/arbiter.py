"""Centralized priority-based speech queue and arbitration for ELENA."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from enum import IntEnum
import time
from typing import Any, Awaitable, Callable


class Priority(IntEnum):
    """Speech priority levels (lower numerical value = higher priority)."""

    URGENT = 0
    DRIVER = 1
    ALERT = 2
    CHATTER = 3


@dataclass
class Cue:
    """Single queued outbound speech cue."""

    priority: Priority
    expires_at: float
    key: str
    text: str


class SpeechArbiter:
    """Single centralized queue governing when ELENA speaks.

    Coordinates priority ordering, TTL expiration, key deduplication, straight
    gating, driver-talking suppression, real urgent preemption, and a 20-second
    anti-wedge watchdog without introducing busy-waiting or extra threads.
    """

    WATCHDOG_SEC: float = 20.0

    def __init__(
        self,
        send: Callable[[str], Awaitable[Any]],
        on_straight: Callable[[], bool] = lambda: True,
        clock: Callable[[], float] = time.monotonic,
        interrupt: Callable[[], Awaitable[Any]] | None = None,
    ) -> None:
        self.send = send
        self.on_straight = on_straight
        self.clock = clock
        self.interrupt = interrupt

        self.queue: list[Cue] = []
        self.speaking: Priority | None = None
        self.since: float | None = None
        self.driver_talking: bool = False

        self._dispatching: bool = False
        self._turn_seq: int = 0
        self._active_turn_id: int | None = None
        self.last_error: Exception | None = None

    def submit(
        self,
        text: str,
        priority: Priority,
        ttl_s: float,
        key: str,
    ) -> Cue:
        """Enqueue a cue, replacing any existing queued cue with the same key."""
        now = self.clock()
        cue = Cue(
            priority=Priority(priority),
            expires_at=now + float(ttl_s),
            key=key,
            text=text,
        )
        self.queue = [c for c in self.queue if c.key != key]
        self.queue.append(cue)
        return cue

    def clear_key(self, key: str) -> int:
        """Remove any queued cue matching an exact key. Returns count removed."""
        before = len(self.queue)
        self.queue = [c for c in self.queue if c.key != key]
        return before - len(self.queue)

    def clear_namespace(self, prefix: str) -> int:
        """Remove queued cues whose key starts with `prefix` (e.g. 'race:')."""
        before = len(self.queue)
        self.queue = [c for c in self.queue if not c.key.startswith(prefix)]
        return before - len(self.queue)

    def reset_state(self) -> None:
        """Clear active speaking state and driver-talking flag cleanly (e.g. on reconnect/shutdown)."""
        self.speaking = None
        self.since = None
        self._active_turn_id = None
        self.driver_talking = False

    def turn_started(self) -> int | None:
        """Track incoming model audio when not already initiated by the arbiter."""
        if self.speaking is None:
            self.speaking = Priority.DRIVER
            self.since = self.clock()
            self._turn_seq += 1
            self._active_turn_id = self._turn_seq
        return self._active_turn_id

    def turn_finished(self, turn_id: int | None = None) -> None:
        """Clear speaking state idempotently, ignoring stale completion events."""
        if turn_id is not None and self._active_turn_id is not None and turn_id != self._active_turn_id:
            return
        self.speaking = None
        self.since = None
        self._active_turn_id = None

    async def pump(self) -> bool:
        """Process one queue tick. Returns True if a cue was dispatched."""
        if self._dispatching:
            return False

        now = self.clock()

        # A. Remove expired cues
        self.queue = [c for c in self.queue if c.expires_at > now]

        # B. 20-second watchdog recovery
        if self.speaking is not None and self.since is not None and (now - self.since) > self.WATCHDOG_SEC:
            self.speaking = None
            self.since = None
            self._active_turn_id = None

        if not self.queue:
            return False

        # C. Select highest-priority cue (Python min preserves FIFO among ties)
        cue = min(self.queue, key=lambda c: c.priority)

        # D. Urgent interruption vs. active speaking guard
        needs_interrupt = False
        if self.speaking is not None:
            if cue.priority == Priority.URGENT and self.speaking > Priority.URGENT:
                needs_interrupt = True
            else:
                return False

        # E. Non-urgent gating (driver talking or cornering/braking)
        if cue.priority > Priority.URGENT:
            if self.driver_talking or not self.on_straight():
                return False

        # F. Dispatch (serialized so two sends can never be active simultaneously)
        self._dispatching = True
        try:
            if needs_interrupt:
                if self.interrupt is not None:
                    try:
                        await self.interrupt()
                    except asyncio.CancelledError:
                        self.speaking = None
                        self.since = None
                        self._active_turn_id = None
                        raise
                    except Exception as exc:
                        self.last_error = exc
                self.speaking = None
                self.since = None
                self._active_turn_id = None

                # Re-prune after await in case clock advanced or a newer cue replaced this key
                now = self.clock()
                self.queue = [c for c in self.queue if c.expires_at > now]
                if not self.queue:
                    return False
                cue = min(self.queue, key=lambda c: c.priority)
                if cue.priority > Priority.URGENT and (self.driver_talking or not self.on_straight()):
                    return False

            if cue in self.queue:
                self.queue.remove(cue)
            else:
                return False

            self._turn_seq += 1
            turn_id = self._turn_seq
            self._active_turn_id = turn_id
            self.speaking = cue.priority
            self.since = self.clock()

            try:
                await self.send(cue.text)
            except asyncio.CancelledError:
                if self._active_turn_id == turn_id:
                    self.speaking = None
                    self.since = None
                    self._active_turn_id = None
                raise
            except Exception as exc:
                self.last_error = exc
                if self._active_turn_id == turn_id:
                    self.speaking = None
                    self.since = None
                    self._active_turn_id = None
                return False

            return True
        finally:
            self._dispatching = False
