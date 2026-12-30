"""Offline unit tests for SpeechArbiter (speech/arbiter.py)."""

from __future__ import annotations

import asyncio

from speech import Cue, Priority, SpeechArbiter


class _FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_priority_preemption_interrupts_chatter_and_alert_without_overlap() -> None:
    """URGENT preempts active CHATTER and ALERT via real interrupt callback with zero overlap."""
    clock = _FakeClock(100.0)
    events: list[str] = []
    in_flight = 0
    max_concurrent = 0

    async def _interrupt() -> None:
        events.append("interrupt_start")
        await asyncio.sleep(0)
        events.append("interrupt_done")

    async def _send(text: str) -> None:
        nonlocal in_flight, max_concurrent
        in_flight += 1
        max_concurrent = max(max_concurrent, in_flight)
        events.append(f"send:{text}")
        await asyncio.sleep(0)
        in_flight -= 1

    arbiter = SpeechArbiter(_send, on_straight=lambda: True, clock=clock, interrupt=_interrupt)

    async def _run() -> None:
        # 1. Active CHATTER preempted by URGENT
        arbiter.submit("lap note", Priority.CHATTER, ttl_s=20.0, key="race:lap_note")
        assert await arbiter.pump() is True
        assert arbiter.speaking == Priority.CHATTER

        arbiter.submit("Red flag!", Priority.URGENT, ttl_s=10.0, key="race:red_flag")
        assert await arbiter.pump() is True
        assert arbiter.speaking == Priority.URGENT
        assert events == ["send:lap note", "interrupt_start", "interrupt_done", "send:Red flag!"]

        # Another URGENT must NOT interrupt an already active URGENT
        arbiter.submit("Safety car!", Priority.URGENT, ttl_s=10.0, key="race:safety_car")
        assert await arbiter.pump() is False
        assert arbiter.speaking == Priority.URGENT

        arbiter.turn_finished()
        assert await arbiter.pump() is True
        assert events[-1] == "send:Safety car!"
        arbiter.turn_finished()

        # 2. Active ALERT preempted by URGENT
        arbiter.submit("Wing damage 15%", Priority.ALERT, ttl_s=30.0, key="race:aero_damage")
        assert await arbiter.pump() is True
        assert arbiter.speaking == Priority.ALERT

        arbiter.submit("VSC deployed!", Priority.URGENT, ttl_s=10.0, key="race:vsc")
        assert await arbiter.pump() is True
        assert arbiter.speaking == Priority.URGENT
        assert events[-3:] == ["interrupt_start", "interrupt_done", "send:VSC deployed!"]

    asyncio.run(_run())
    assert max_concurrent == 1


def test_driver_priority_protection_and_urgent_override() -> None:
    """ALERT and CHATTER wait for DRIVER speech; URGENT can interrupt DRIVER; turn_finished releases."""
    clock = _FakeClock(100.0)
    sent: list[str] = []
    interrupted: list[bool] = []

    async def _send(text: str) -> None:
        sent.append(text)

    async def _interrupt() -> None:
        interrupted.append(True)

    arbiter = SpeechArbiter(_send, on_straight=lambda: True, clock=clock, interrupt=_interrupt)

    async def _run() -> None:
        # Simulate incoming model audio answering the driver directly
        arbiter.turn_started()
        assert arbiter.speaking == Priority.DRIVER

        arbiter.submit("Rain in 5 min", Priority.ALERT, ttl_s=30.0, key="race:weather")
        arbiter.submit("Nice lap", Priority.CHATTER, ttl_s=20.0, key="race:lap_note")
        assert await arbiter.pump() is False
        assert sent == []

        # turn_finished releases state; ALERT outranks CHATTER
        arbiter.turn_finished()
        assert arbiter.speaking is None
        assert await arbiter.pump() is True
        assert sent == ["Rain in 5 min"]
        assert arbiter.speaking == Priority.ALERT
        arbiter.turn_finished()

        # Start DRIVER speech again; URGENT must interrupt DRIVER
        arbiter.turn_started()
        assert arbiter.speaking == Priority.DRIVER
        arbiter.submit("Red flag!", Priority.URGENT, ttl_s=10.0, key="race:red_flag")
        assert await arbiter.pump() is True
        assert interrupted == [True]
        assert sent[-1] == "Red flag!"
        assert arbiter.speaking == Priority.URGENT

    asyncio.run(_run())


def test_driver_talking_blocks_non_urgent_until_released() -> None:
    """Non-urgent cues wait while driver_talking is True and dispatch once False; URGENT bypasses."""
    clock = _FakeClock(200.0)
    sent: list[str] = []

    async def _send(text: str) -> None:
        sent.append(text)

    arbiter = SpeechArbiter(_send, on_straight=lambda: True, clock=clock)

    async def _run() -> None:
        arbiter.driver_talking = True
        arbiter.submit("Tyre wear 65%", Priority.ALERT, ttl_s=30.0, key="race:tyre_wear")
        assert await arbiter.pump() is False
        assert sent == []

        # URGENT is NOT blocked by driver_talking
        arbiter.submit("Full Safety Car!", Priority.URGENT, ttl_s=10.0, key="race:safety_car")
        assert await arbiter.pump() is True
        assert sent == ["Full Safety Car!"]
        arbiter.turn_finished()

        # Alert still waits while driver is talking
        assert await arbiter.pump() is False
        assert sent == ["Full Safety Car!"]

        # Once driver stops talking, queued alert dispatches
        arbiter.driver_talking = False
        assert await arbiter.pump() is True
        assert sent == ["Full Safety Car!", "Tyre wear 65%"]

    asyncio.run(_run())


def test_straight_gating_blocks_non_urgent_but_not_urgent() -> None:
    """Non-urgent speech waits off-straight and dispatches on-straight; URGENT ignores straight gate."""
    clock = _FakeClock(300.0)
    sent: list[str] = []
    straight = {"value": False}

    async def _send(text: str) -> None:
        sent.append(text)

    arbiter = SpeechArbiter(_send, on_straight=lambda: straight["value"], clock=clock)

    async def _run() -> None:
        arbiter.submit("Strategy update", Priority.ALERT, ttl_s=20.0, key="race:strategy")
        assert await arbiter.pump() is False
        assert sent == []

        # URGENT still fires mid-corner
        arbiter.submit("Red Flag!", Priority.URGENT, ttl_s=10.0, key="race:red_flag")
        assert await arbiter.pump() is True
        assert sent == ["Red Flag!"]
        arbiter.turn_finished()

        # Alert still waits mid-corner
        assert await arbiter.pump() is False

        # Car enters straight -> alert dispatches
        straight["value"] = True
        assert await arbiter.pump() is True
        assert sent == ["Red Flag!", "Strategy update"]

    asyncio.run(_run())


def test_expired_cue_is_pruned_and_never_sent() -> None:
    clock = _FakeClock(400.0)
    sent: list[str] = []

    async def _send(text: str) -> None:
        sent.append(text)

    arbiter = SpeechArbiter(_send, on_straight=lambda: False, clock=clock)

    async def _run() -> None:
        arbiter.submit("Ephemeral battle", Priority.ALERT, ttl_s=5.0, key="race:battle")
        assert len(arbiter.queue) == 1

        clock.advance(5.1)
        arbiter.on_straight = lambda: True
        assert await arbiter.pump() is False
        assert arbiter.queue == []
        assert sent == []

    asyncio.run(_run())


def test_duplicate_key_replaces_existing_queued_cue_and_preserves_fifo() -> None:
    clock = _FakeClock(500.0)
    sent: list[str] = []

    async def _send(text: str) -> None:
        sent.append(text)

    arbiter = SpeechArbiter(_send, on_straight=lambda: True, clock=clock)

    async def _run() -> None:
        arbiter.submit("Damage 15%", Priority.ALERT, ttl_s=30.0, key="race:aero_damage")
        arbiter.submit("Rain incoming", Priority.ALERT, ttl_s=30.0, key="race:weather")
        arbiter.submit("Damage 40%", Priority.ALERT, ttl_s=30.0, key="race:aero_damage")

        assert len(arbiter.queue) == 2
        assert [c.text for c in arbiter.queue] == ["Rain incoming", "Damage 40%"]

        assert await arbiter.pump() is True
        arbiter.turn_finished()
        assert await arbiter.pump() is True
        arbiter.turn_finished()
        assert sent == ["Rain incoming", "Damage 40%"]

    asyncio.run(_run())


def test_watchdog_recovers_after_20_seconds() -> None:
    clock = _FakeClock(600.0)
    sent: list[str] = []

    async def _send(text: str) -> None:
        sent.append(text)

    arbiter = SpeechArbiter(_send, on_straight=lambda: True, clock=clock)

    async def _run() -> None:
        arbiter.submit("First cue", Priority.ALERT, ttl_s=30.0, key="race:one")
        assert await arbiter.pump() is True
        assert arbiter.speaking == Priority.ALERT

        # Still wedged at 19.5s
        clock.advance(19.5)
        assert await arbiter.pump() is False
        assert arbiter.speaking == Priority.ALERT

        # Past 20s -> watchdog clears speaking state and resumes queue
        clock.advance(1.0)
        assert await arbiter.pump() is False
        assert arbiter.speaking is None
        assert arbiter.since is None

        arbiter.submit("Recovered cue", Priority.ALERT, ttl_s=30.0, key="race:two")
        assert await arbiter.pump() is True
        assert sent == ["First cue", "Recovered cue"]

    asyncio.run(_run())


def test_interrupted_turn_cleanup_stale_finish_and_dispatch_failure_recovery() -> None:
    """Cleanup is idempotent, stale turn IDs don't clear newer turns, and send failures don't wedge."""
    clock = _FakeClock(700.0)
    sent: list[str] = []
    should_fail = {"flag": True}

    async def _send(text: str) -> None:
        if should_fail["flag"]:
            should_fail["flag"] = False
            raise RuntimeError("transient websocket error")
        sent.append(text)

    arbiter = SpeechArbiter(_send, on_straight=lambda: True, clock=clock)

    async def _run() -> None:
        # 1. Dispatch failure resets state and does not wedge subsequent cues
        arbiter.submit("Fails once", Priority.ALERT, ttl_s=20.0, key="race:fail")
        assert await arbiter.pump() is False
        assert arbiter.speaking is None
        assert arbiter.since is None

        arbiter.submit("Succeeds next", Priority.ALERT, ttl_s=20.0, key="race:ok")
        assert await arbiter.pump() is True
        assert sent == ["Succeeds next"]
        assert arbiter.speaking == Priority.ALERT

        # 2. Idempotent turn_finished and stale turn_id protection
        stale_id = arbiter._active_turn_id
        arbiter.turn_finished()
        arbiter.turn_finished()  # repeated cleanup is safe
        assert arbiter.speaking is None

        new_id = arbiter.turn_started()
        assert new_id != stale_id
        arbiter.turn_finished(turn_id=stale_id)  # stale completion must NOT clear newer turn
        assert arbiter.speaking == Priority.DRIVER
        arbiter.turn_finished(turn_id=new_id)
        assert arbiter.speaking is None

        # 3. Namespace clearing drops only race:* cues
        arbiter.submit("Battle cue", Priority.ALERT, ttl_s=10.0, key="race:battle")
        arbiter.submit("Damage cue", Priority.ALERT, ttl_s=10.0, key="race:aero_damage")
        arbiter.submit("Driver check", Priority.DRIVER, ttl_s=15.0, key="ui:radio_test")
        removed = arbiter.clear_namespace("race:")
        assert removed == 2
        assert [c.key for c in arbiter.queue] == ["ui:radio_test"]

    asyncio.run(_run())
