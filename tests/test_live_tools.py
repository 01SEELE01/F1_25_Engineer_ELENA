"""Offline regression tests for the unified tool registry and immediate async dispatch (Audit Step 4)."""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import types

from factory_engineer import FactoryTicketQueue
import live.tools as live_tools
from live.tools import (
    TOOLS,
    ToolContext,
    build_gemini_tools,
    cancel_all_tool_tasks,
    dispatch,
    process_live_tool_events,
    tool,
)
import main
from memory_store import DriverMemoryStore, TrackPBStore
import preflight


class _FakeTelemetry:
    def __init__(self, track: str = "Melbourne") -> None:
        self._track = track
        self.saved_setups: list[tuple[str, str, Path]] = []

    def get_current_track(self) -> str:
        return self._track

    async def get_race_snapshot(self, scope: str = "player") -> str:
        return json.dumps({"scope": scope, "track": self._track})

    async def inspect_controls_health(self) -> str:
        return json.dumps({"status": "healthy"})

    async def inspect_current_setup(self) -> str:
        return json.dumps({"source": "udp_car_setup", "front_wing": 28})

    async def save_recommended_setup(self, track: str, adjustments: str, setups_dir: Path) -> str:
        self.saved_setups.append((track, adjustments, setups_dir))
        setups_dir.mkdir(parents=True, exist_ok=True)
        out = setups_dir / f"{track.lower()}_recommended.txt"
        out.write_text(adjustments, encoding="utf-8")
        return json.dumps({"saved": True, "file": f"setups/{out.name}"})

    async def call_tool(self, name: str, args: dict[str, Any]) -> str:
        return json.dumps({"mcp_tool": name, "args": args})


class _FakeController:
    def __init__(self) -> None:
        self.logs: list[str] = []
        self.pending_tickets: int = 0

    def log(self, msg: str) -> None:
        self.logs.append(msg)

    def update_status(self, **kwargs: Any) -> None:
        if "pending_tickets" in kwargs:
            self.pending_tickets = int(kwargs["pending_tickets"])


def _make_ctx(
    tmp_path: Path,
    *,
    dry_run: bool = False,
    screen_capture: Any = None,
    strategy_desk_dispatch: Any = None,
    mcp_fallback: Any = None,
) -> tuple[ToolContext, DriverMemoryStore, TrackPBStore, FactoryTicketQueue, _FakeTelemetry, _FakeController]:
    cfg = SimpleNamespace(
        setups_dir=tmp_path / "setups",
        png_data_dir=tmp_path / "png_data",
        factory_engineer_name="Marco",
    )
    telemetry = _FakeTelemetry("Melbourne")
    memory = DriverMemoryStore(tmp_path / "driver_memory.json")
    pb_store = TrackPBStore(tmp_path / "track_pbs.json")
    queue = FactoryTicketQueue(tmp_path / "factory_queue.json")
    controller = _FakeController()
    ctx = ToolContext(
        cfg=cfg,
        telemetry=telemetry,
        memory=memory,
        factory_queue=queue,
        controller=controller,
        engineer_name="Elena",
        driver_name="Driver",
        dry_run=dry_run,
        screen_capture=screen_capture,
        strategy_desk_dispatch=strategy_desk_dispatch,
        mcp_fallback=mcp_fallback,
        pb_store=pb_store,
    )
    return ctx, memory, pb_store, queue, telemetry, controller


# ---------------------------------------------------------------------------
# 1. Registry Completeness, Schema Parity, and 9/8 Tool Budget
# ---------------------------------------------------------------------------


def test_registry_completeness_parity_and_tool_budget() -> None:
    expected_order = [
        "get_race_snapshot",
        "inspect_controls_health",
        "inspect_current_setup",
        "save_recommended_setup",
        "inspect_game_screen",
        "save_driver_note",
        "get_driver_memory",
        "send_to_factory",
        "ask_strategy_desk",
    ]
    assert len(TOOLS) == 9
    assert list(TOOLS.keys()) == expected_order

    # Every tool has valid declaration matching key and an async handler
    for name, reg in TOOLS.items():
        assert reg.declaration["name"] == name
        assert callable(reg.run)
        assert inspect.iscoroutinefunction(reg.run)

    # 9-tool build
    tools_9 = build_gemini_tools(include_strategy_tool=True, driver_name="Driver")
    decls_9 = [fd for t in tools_9 for fd in (t.function_declarations or [])]
    names_9 = [fd.name for fd in decls_9]
    assert len(decls_9) == 9
    assert len(set(names_9)) == 9
    assert names_9 == expected_order

    # 8-tool build excludes only requires_strategy=True
    tools_8 = build_gemini_tools(include_strategy_tool=False, driver_name="Driver")
    decls_8 = [fd for t in tools_8 for fd in (t.function_declarations or [])]
    names_8 = [fd.name for fd in decls_8]
    assert len(decls_8) == 8
    assert names_8 == [n for n in expected_order if not TOOLS[n].requires_strategy]
    assert "ask_strategy_desk" not in names_8

    # Dynamic driver_name placeholder rendering never mutates registry declarations
    custom = build_gemini_tools(include_strategy_tool=True, driver_name="Alex")
    custom_descs = {fd.name: fd.description for fd in custom[0].function_declarations}
    assert "Alex" in custom_descs["save_driver_note"]
    assert "{driver_name}" in TOOLS["save_driver_note"].declaration["description"]

    # Backward-compatible re-export in main.py and no legacy duplicated dispatchers
    assert main.build_gemini_tools is build_gemini_tools
    main_src = Path(main.__file__).read_text(encoding="utf-8")
    assert "_execute_live_tool" not in main_src
    assert "pending_tool_calls" not in main_src
    preflight_src = Path(preflight.__file__).read_text(encoding="utf-8")
    assert "_execute_test_tool" not in preflight_src


def test_duplicate_tool_registration_fails_loudly() -> None:
    with pytest.raises(ValueError, match="Duplicate tool registration"):
        @tool(declaration={"name": "get_race_snapshot", "description": "dup"})
        async def _dup(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
            return {}


# ---------------------------------------------------------------------------
# 2. Production Handler Behavior & Dry-Run Zero-Mutation Guarantee
# ---------------------------------------------------------------------------


def test_production_handlers_and_callbacks(tmp_path: Path) -> None:
    captured_screens: list[str] = []
    dispatched_strategy: list[tuple[str, str]] = []

    async def _fake_screen(focus: str) -> dict[str, Any]:
        captured_screens.append(focus)
        return {"captured": True, "focus": focus}

    def _fake_strategy(question: str, focus: str) -> None:
        dispatched_strategy.append((question, focus))

    ctx, memory, _pb, queue, telemetry, _ctrl = _make_ctx(
        tmp_path,
        dry_run=False,
        screen_capture=_fake_screen,
        strategy_desk_dispatch=_fake_strategy,
    )
    sent: list[types.FunctionResponse] = []

    async def _send(resps: list[types.FunctionResponse]) -> bool:
        sent.extend(resps)
        return True

    async def _run() -> None:
        await dispatch(ctx, _send, SimpleNamespace(id="t1", name="save_driver_note", args={"category": "setup", "note": "Soft rear ARB"}))
        await dispatch(ctx, _send, SimpleNamespace(id="t2", name="get_driver_memory", args={"track": "Melbourne"}))
        await dispatch(ctx, _send, SimpleNamespace(id="t3", name="send_to_factory", args={"kind": "bug", "summary": "Test bug", "details": "Details", "priority": "high"}))
        await dispatch(ctx, _send, SimpleNamespace(id="t4", name="save_recommended_setup", args={"track": "Melbourne", "adjustments": "FW +2"}))
        await dispatch(ctx, _send, SimpleNamespace(id="t5", name="inspect_game_screen", args={"focus": "FFB"}))
        await dispatch(ctx, _send, SimpleNamespace(id="t6", name="ask_strategy_desk", args={"question": "Undercut?", "focus": "undercut"}))

    asyncio.run(_run())

    assert len(sent) == 6
    assert all(r.scheduling is None for r in sent)
    assert "Soft rear ARB" in json.dumps(memory.get_memory("Melbourne"))
    assert len(queue.pending_tickets()) == 1
    assert len(telemetry.saved_setups) == 1
    assert captured_screens == ["FFB"]
    assert dispatched_strategy == [("Undercut?", "undercut")]


def test_dry_run_all_nine_tools_produces_zero_persistent_mutations(tmp_path: Path) -> None:
    screen_called = False
    strategy_called = False

    async def _never_screen(focus: str) -> dict[str, Any]:
        nonlocal screen_called
        screen_called = True
        return {"captured": True}

    def _never_strategy(q: str, f: str) -> None:
        nonlocal strategy_called
        strategy_called = True

    ctx, _memory, _pb, _queue, telemetry, _ctrl = _make_ctx(
        tmp_path,
        dry_run=True,
        screen_capture=_never_screen,
        strategy_desk_dispatch=_never_strategy,
    )
    persona = tmp_path / "persona.md"
    persona.write_text("# Clean persona\n", encoding="utf-8")

    # Record exact bytes before dry-run
    mem_before = (tmp_path / "driver_memory.json").read_bytes()
    pb_before = (tmp_path / "track_pbs.json").read_bytes()
    q_before = (tmp_path / "factory_queue.json").read_bytes()
    persona_before = persona.read_bytes()

    sample_args = {
        "get_race_snapshot": {"scope": "player"},
        "inspect_controls_health": {},
        "inspect_current_setup": {},
        "save_recommended_setup": {"track": "Melbourne", "adjustments": "FW +1"},
        "inspect_game_screen": {"focus": "calibration"},
        "save_driver_note": {"category": "setup", "note": "should not write"},
        "get_driver_memory": {"track": "Melbourne"},
        "send_to_factory": {"kind": "bug", "summary": "should not write", "details": "none"},
        "ask_strategy_desk": {"question": "should not call cloud"},
    }
    sent: list[types.FunctionResponse] = []

    async def _send(resps: list[types.FunctionResponse]) -> bool:
        sent.extend(resps)
        return True

    async def _run() -> None:
        for idx, name in enumerate(TOOLS.keys(), start=1):
            resp = await dispatch(ctx, _send, SimpleNamespace(id=f"dry-{idx}", name=name, args=sample_args[name]))
            assert "error" not in resp.response

    asyncio.run(_run())

    assert len(sent) == 9
    assert (tmp_path / "driver_memory.json").read_bytes() == mem_before
    assert (tmp_path / "track_pbs.json").read_bytes() == pb_before
    assert (tmp_path / "factory_queue.json").read_bytes() == q_before
    assert persona.read_bytes() == persona_before
    assert not (tmp_path / "persona.proposed.md").exists()
    assert not (tmp_path / "setups").exists()
    assert telemetry.saved_setups == []
    assert screen_called is False
    assert strategy_called is False


# ---------------------------------------------------------------------------
# 3. Bug B5 Regression — Immediate Dispatch Survives Model Interruption
# ---------------------------------------------------------------------------


def test_b5_tool_call_survives_immediate_model_interruption(tmp_path: Path) -> None:
    """Tool call followed immediately by server_content.interrupted=True must still execute and respond."""
    ctx, memory, *_ = _make_ctx(tmp_path, dry_run=False)
    sent: list[types.FunctionResponse] = []
    active_tool_tasks: dict[str, asyncio.Task[Any]] = {}

    async def _send(resps: list[types.FunctionResponse]) -> bool:
        sent.extend(resps)
        return True

    async def _run() -> None:
        msg_call = SimpleNamespace(
            tool_call=SimpleNamespace(
                function_calls=[
                    SimpleNamespace(
                        id="b5-call-1",
                        name="save_driver_note",
                        args={"category": "error", "note": "Late apex Turn 9", "track": "Melbourne"},
                    )
                ]
            ),
            tool_call_cancellation=None,
            server_content=None,
        )
        msg_interrupt = SimpleNamespace(
            tool_call=None,
            tool_call_cancellation=None,
            server_content=SimpleNamespace(interrupted=True),
        )

        # Immediately schedules task on msg_call
        tasks = process_live_tool_events(
            msg_call, ctx=ctx, send_tool_response=_send, active_tool_tasks=active_tool_tasks
        )
        assert "b5-call-1" in active_tool_tasks
        assert len(tasks) == 1

        # Interruption arrives immediately before turn_complete — must NOT cancel or drop b5-call-1
        process_live_tool_events(
            msg_interrupt, ctx=ctx, send_tool_response=_send, active_tool_tasks=active_tool_tasks
        )
        assert not tasks[0].cancelled()

        await asyncio.gather(*tasks)
        await asyncio.sleep(0)  # allow done_callback cleanup
        assert active_tool_tasks == {}

    asyncio.run(_run())

    assert len(sent) == 1
    assert sent[0].id == "b5-call-1"
    assert sent[0].name == "save_driver_note"
    assert "Late apex Turn 9" in json.dumps(memory.get_memory("Melbourne"))


# ---------------------------------------------------------------------------
# 4. Targeted Cancellation, Concurrent Identical Calls & Reconnect Cleanup
# ---------------------------------------------------------------------------


def test_targeted_tool_call_cancellation_only_cancels_matching_id(tmp_path: Path, monkeypatch) -> None:
    ctx, *_ = _make_ctx(tmp_path, dry_run=False)
    sent: list[types.FunctionResponse] = []
    active_tool_tasks: dict[str, asyncio.Task[Any]] = {}
    started: dict[str, asyncio.Event] = {"c1": asyncio.Event(), "c2": asyncio.Event()}
    release_c2 = asyncio.Event()

    async def _slow_snapshot(scope: str = "player") -> str:
        if scope == "player":
            started["c1"].set()
            await asyncio.sleep(10.0)
            return '{"scope":"player"}'
        started["c2"].set()
        await release_c2.wait()
        return '{"scope":"rivals"}'

    monkeypatch.setattr(ctx.telemetry, "get_race_snapshot", _slow_snapshot)

    async def _send(resps: list[types.FunctionResponse]) -> bool:
        sent.extend(resps)
        return True

    async def _run() -> None:
        msg_calls = SimpleNamespace(
            tool_call=SimpleNamespace(
                function_calls=[
                    SimpleNamespace(id="c1", name="get_race_snapshot", args={"scope": "player"}),
                    SimpleNamespace(id="c2", name="get_race_snapshot", args={"scope": "rivals"}),
                ]
            ),
            tool_call_cancellation=None,
        )
        tasks = process_live_tool_events(
            msg_calls, ctx=ctx, send_tool_response=_send, active_tool_tasks=active_tool_tasks
        )
        await started["c1"].wait()
        await started["c2"].wait()

        # Cancel ONLY c1
        msg_cancel = SimpleNamespace(
            tool_call=None,
            tool_call_cancellation=SimpleNamespace(ids=["c1"]),
        )
        process_live_tool_events(
            msg_cancel, ctx=ctx, send_tool_response=_send, active_tool_tasks=active_tool_tasks
        )
        release_c2.set()

        results = await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.sleep(0)
        assert isinstance(results[0], asyncio.CancelledError)
        assert isinstance(results[1], types.FunctionResponse)
        assert active_tool_tasks == {}

    asyncio.run(_run())

    assert [r.id for r in sent] == ["c2"]


def test_concurrent_identical_calls_are_not_deduplicated(tmp_path: Path) -> None:
    ctx, memory, *_ = _make_ctx(tmp_path, dry_run=False)
    sent: list[types.FunctionResponse] = []
    active_tool_tasks: dict[str, asyncio.Task[Any]] = {}

    async def _send(resps: list[types.FunctionResponse]) -> bool:
        sent.extend(resps)
        return True

    async def _run() -> None:
        msg = SimpleNamespace(
            tool_call=SimpleNamespace(
                function_calls=[
                    SimpleNamespace(id="n1", name="save_driver_note", args={"category": "setup", "note": "Note A", "track": "Spa"}),
                    SimpleNamespace(id="n2", name="save_driver_note", args={"category": "setup", "note": "Note B", "track": "Spa"}),
                ]
            ),
            tool_call_cancellation=None,
        )
        tasks = process_live_tool_events(
            msg, ctx=ctx, send_tool_response=_send, active_tool_tasks=active_tool_tasks
        )
        assert len(tasks) == 2
        await asyncio.gather(*tasks)

    asyncio.run(_run())

    assert sorted(r.id for r in sent) == ["n1", "n2"]
    spa_notes = memory.get_memory("Spa")["track_notes"]["setup_notes"]
    assert "Note A" in spa_notes and "Note B" in spa_notes


def test_cancel_all_tool_tasks_cleans_up_on_reconnect_or_shutdown(tmp_path: Path, monkeypatch) -> None:
    ctx, *_ = _make_ctx(tmp_path, dry_run=False)
    active_tool_tasks: dict[str, asyncio.Task[Any]] = {}
    started = asyncio.Event()

    async def _hang(scope: str = "player") -> str:
        started.set()
        await asyncio.sleep(30.0)
        return "{}"

    monkeypatch.setattr(ctx.telemetry, "get_race_snapshot", _hang)

    async def _send(resps: list[types.FunctionResponse]) -> bool:
        return True

    async def _run() -> None:
        msg = SimpleNamespace(
            tool_call=SimpleNamespace(
                function_calls=[
                    SimpleNamespace(id="h1", name="get_race_snapshot", args={"scope": "player"}),
                    SimpleNamespace(id="h2", name="get_race_snapshot", args={"scope": "player"}),
                ]
            ),
            tool_call_cancellation=None,
        )
        tasks = process_live_tool_events(
            msg, ctx=ctx, send_tool_response=_send, active_tool_tasks=active_tool_tasks
        )
        await started.wait()
        await cancel_all_tool_tasks(active_tool_tasks)
        assert active_tool_tasks == {}
        assert all(t.done() and t.cancelled() for t in tasks)

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 5. Unknown Tool, Handler Exceptions, Secret Sanitization & Closed WebSocket
# ---------------------------------------------------------------------------


def test_unknown_tool_uses_mcp_fallback_or_returns_error(tmp_path: Path) -> None:
    fb_calls: list[tuple[str, dict[str, Any]]] = []

    async def _fallback(name: str, args: dict[str, Any]) -> str:
        fb_calls.append((name, args))
        return json.dumps({"delegated": name})

    ctx_with_fb, *_ = _make_ctx(tmp_path, mcp_fallback=_fallback)
    ctx_no_fb, *_ = _make_ctx(tmp_path, mcp_fallback=None)
    sent: list[types.FunctionResponse] = []

    async def _send(resps: list[types.FunctionResponse]) -> bool:
        sent.extend(resps)
        return True

    async def _run() -> None:
        r1 = await dispatch(ctx_with_fb, _send, SimpleNamespace(id="u1", name="custom_mcp_tool", args={"x": 1}))
        r2 = await dispatch(ctx_no_fb, _send, SimpleNamespace(id="u2", name="missing_tool", args={}))
        assert "delegated" in r1.response["result"]
        assert r2.response == {"error": "Unknown tool: missing_tool"}

    asyncio.run(_run())
    assert fb_calls == [("custom_mcp_tool", {"x": 1})]


def test_handler_exception_is_sanitized_and_closed_ws_fails_softly(tmp_path: Path, monkeypatch) -> None:
    ctx, *_ = _make_ctx(tmp_path)
    synthetic_token = ("AI" + "za") + "SyDummyLeakedSecretKey987654321"

    async def _boom(scope: str = "player") -> str:
        raise RuntimeError(f"Upstream error with {synthetic_token}")

    monkeypatch.setattr(ctx.telemetry, "get_race_snapshot", _boom)

    async def _closed_ws(resps: list[types.FunctionResponse]) -> bool:
        raise ConnectionError("WebSocket already closed")

    resp = asyncio.run(
        dispatch(ctx, _closed_ws, SimpleNamespace(id="err-1", name="get_race_snapshot", args={"scope": "player"}))
    )
    assert isinstance(resp, types.FunctionResponse)
    assert "error" in resp.response
    assert synthetic_token not in resp.response["error"]
    assert "[REDACTED]" in resp.response["error"]


def test_cancelled_error_is_not_swallowed_by_dispatch(tmp_path: Path, monkeypatch) -> None:
    ctx, *_ = _make_ctx(tmp_path)

    async def _cancelled(scope: str = "player") -> str:
        raise asyncio.CancelledError()

    monkeypatch.setattr(ctx.telemetry, "get_race_snapshot", _cancelled)

    async def _send(resps: list[types.FunctionResponse]) -> bool:
        return True

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(
            dispatch(ctx, _send, SimpleNamespace(id="can-1", name="get_race_snapshot", args={"scope": "player"}))
        )
