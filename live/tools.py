"""Single source of truth for ELENA's 9 Gemini Live tool declarations, handlers & async dispatch.

Consolidates all tool schemas, dependency-injected async handlers (`ToolContext`),
immediate per-call dispatch (`dispatch`), targeted cancellation, and dry-run safety
so `main.py` and `preflight.py` execute the exact same production code path.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import inspect
import json
from pathlib import Path
import re
from typing import Any, Awaitable, Callable

from google.genai import types

from factory_engineer import log_runtime_error
from memory_store import (
    DriverMemoryStore,
    TrackPBStore,
    canonicalize_track,
    list_recent_png_sessions,
)
from telemetry_client import PRE_TELEMETRY_HONESTY_NOTE, compact_json

TOOL_MICRO_BATCH_WINDOW_S = 0.060

_GOOGLE_KEY_PREFIX = "AI" + "za"
_SECRET_PATTERNS = (
    re.compile(rf"{_GOOGLE_KEY_PREFIX}[0-9A-Za-z_\-]{{10,}}"),
    re.compile(r"(?i)(x-goog-api-key|api[_-]?key|authorization)\s*[:=]\s*[^\s,;\"']+"),
    re.compile(r"(?i)Bearer\s+[0-9A-Za-z._\-]+"),
)


def _sanitize_error_text(text: str) -> str:
    """Redact credential-shaped substrings without reading environment or `.env`."""
    cleaned = str(text or "")
    for pat in _SECRET_PATTERNS:
        cleaned = pat.sub("[REDACTED]", cleaned)
    return cleaned


def _render_driver_placeholders(obj: Any, driver_name: str) -> Any:
    """Recursively substitute `{driver_name}` in a copied declaration spec."""
    if isinstance(obj, str):
        return obj.replace("{driver_name}", driver_name)
    if isinstance(obj, list):
        return [_render_driver_placeholders(item, driver_name) for item in obj]
    if isinstance(obj, dict):
        return {k: _render_driver_placeholders(v, driver_name) for k, v in obj.items()}
    return obj


def get_enriched_driver_memory(
    memory: DriverMemoryStore,
    pb_store: TrackPBStore | None,
    png_data_dir: Path,
    track: str,
    include_past_sessions: bool = False,
) -> dict[str, Any]:
    """Combine driver_memory.json + track_pbs.json + optional recent Pits n' Giggles sessions."""
    payload = memory.get_memory(track)
    canon_track = canonicalize_track(track)
    if canon_track and pb_store is not None:
        pb = pb_store.get_compact_pb(canon_track)
        if pb:
            payload["alltime_track_pb"] = pb
    if include_past_sessions:
        payload["past_sessions"] = list_recent_png_sessions(png_data_dir, track=canon_track, limit=5)
    return payload


@dataclass
class ToolContext:
    """Explicit dependency container passed to every registered tool handler."""

    cfg: Any
    telemetry: Any
    memory: Any
    factory_queue: Any
    controller: Any
    engineer_name: str
    driver_name: str
    dry_run: bool = False

    screen_capture: Callable[[str], Awaitable[dict[str, Any]]] | None = None
    strategy_desk_dispatch: Callable[[str, str], Any] | None = None
    mcp_fallback: Callable[[str, dict[str, Any]], Awaitable[Any]] | None = None
    pb_store: Any = None
    err_logger: Any = None


@dataclass(frozen=True)
class Tool:
    """Immutable registration entry pairing a Gemini declaration with its async handler."""

    declaration: dict[str, Any]
    run: Callable[[ToolContext, dict[str, Any]], Awaitable[dict[str, Any]]]
    requires_strategy: bool = False


TOOLS: dict[str, Tool] = {}


def tool(
    *,
    declaration: dict[str, Any],
    requires_strategy: bool = False,
) -> Callable[
    [Callable[[ToolContext, dict[str, Any]], Awaitable[dict[str, Any]]]],
    Callable[[ToolContext, dict[str, Any]], Awaitable[dict[str, Any]]],
]:
    """Register a Gemini Live tool declaration and its async handler in `TOOLS`."""
    if not isinstance(declaration, dict):
        raise TypeError("Tool declaration must be a dict.")
    name = declaration.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Tool declaration must include a non-empty string 'name'.")
    if name in TOOLS:
        raise ValueError(f"Duplicate tool registration: '{name}'.")

    def _decorator(
        fn: Callable[[ToolContext, dict[str, Any]], Awaitable[dict[str, Any]]],
    ) -> Callable[[ToolContext, dict[str, Any]], Awaitable[dict[str, Any]]]:
        if not inspect.iscoroutinefunction(fn):
            raise TypeError(f"Tool handler for '{name}' must be an async function.")
        if name in TOOLS:
            raise ValueError(f"Duplicate tool registration: '{name}'.")
        TOOLS[name] = Tool(
            declaration=declaration,
            run=fn,
            requires_strategy=bool(requires_strategy),
        )
        return fn

    return _decorator


def _annotate_pre_telemetry_response(
    ctx: ToolContext,
    raw_text: str,
    *,
    max_chars: int = 2400,
) -> str:
    """Guarantee honest car-class metadata whenever live telemetry is not yet connected."""
    is_conn_fn = getattr(ctx.telemetry, "is_telemetry_connected", None)
    if callable(is_conn_fn):
        telem_connected: bool | None = bool(is_conn_fn())
    elif hasattr(ctx.telemetry, "active"):
        telem_connected = bool(getattr(ctx.telemetry, "active"))
    else:
        telem_connected = None

    cleaned = str(raw_text or "").strip()
    if not cleaned:
        parsed: dict[str, Any] = {}
        disconnected = True
    else:
        try:
            loaded = json.loads(cleaned)
        except Exception:
            return raw_text
        if not isinstance(loaded, dict):
            return raw_text
        parsed = dict(loaded)
        disconnected = (
            (telem_connected is False)
            or (parsed.get("telemetry_connected") is False)
            or (parsed.get("source") == "waiting")
            or (parsed.get("status") in ("no_telemetry_yet", "no_udp_telemetry_received"))
            or (not parsed)
        )

    if not disconnected:
        return raw_text

    parsed["telemetry_connected"] = False
    parsed["formula"] = "Unknown"
    if parsed.get("has_ers") is True:
        parsed.pop("has_ers", None)
    parsed["note"] = PRE_TELEMETRY_HONESTY_NOTE
    return compact_json(parsed, max_chars=max_chars)


# ---------------------------------------------------------------------------
# Registered Production Tools (Exact 9-Tool Budget — Preserved Order & Schemas)
# ---------------------------------------------------------------------------


@tool(
    declaration={
        "name": "get_race_snapshot",
        "description": (
            "Instant live F1 25 telemetry snapshot. Use scope='player' (default, <1 ms cached) "
            "for track, lap, position, gaps, tyres, fuel, ERS, damage, weather, safety car, pit rejoin, last lap summary, "
            "and 1-line deterministic pit_wall_brief verdicts; "
            "scope='models' for full structured 10-model deterministic outputs (tyre cliff, thermals, fuel, ERS, "
            "gaps, weather horizon, car health, driver inputs, overtake/defense, pit strategy); "
            "scope='rivals' for Practice/Quali best-lap deltas or Race gaps; "
            "scope='lap_analysis' for 20-zone corner time-loss (biggest_losses), best corners (biggest_gains), "
            "and the corner just driven mid-lap (current_lap_last_zone); "
            "scope='events' for penalties/race control."
        ),
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "scope": {
                    "type": "string",
                    "enum": ["player", "rivals", "events", "lap_analysis", "models"],
                    "description": "Telemetry scope: 'player' (default), 'models', 'rivals', 'lap_analysis', or 'events'.",
                },
            },
        },
    },
)
async def _handle_get_race_snapshot(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    scope = str(args.get("scope") or "player")
    result_text = await ctx.telemetry.get_race_snapshot(scope)
    max_chars = 4000 if scope.strip().lower() in ("models", "strategy") else 2400
    return {"result": _annotate_pre_telemetry_response(ctx, result_text, max_chars=max_chars)}


@tool(
    declaration={
        "name": "inspect_controls_health",
        "description": (
            "Read-only telemetry check of recent throttle, brake, and steering inputs to catch "
            "calibration issues (throttle <99% max, phantom brake drag >1-2%, steering clipping, "
            "lockup/wheelspin patterns) and recommend exact F1 25 Calibration/Deadzone fixes."
        ),
    },
)
async def _handle_inspect_controls_health(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    result_text = await ctx.telemetry.inspect_controls_health()
    return {"result": result_text}


@tool(
    declaration={
        "name": "inspect_current_setup",
        "description": (
            "Read {driver_name}'s live F1 25 CarSetupData (wings, on/off diff, camber, toe, suspension, "
            "ARB, ride height, brake pressure/bias, engine braking, tyre pressures) to call "
            "exact click-by-click MFD or garage setup adjustments."
        ),
    },
)
async def _handle_inspect_current_setup(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    result_text = await ctx.telemetry.inspect_current_setup()
    return {"result": _annotate_pre_telemetry_response(ctx, result_text, max_chars=2400)}


@tool(
    declaration={
        "name": "save_recommended_setup",
        "description": (
            "Save a before -> after garage setup sheet to setups/<track>_recommended.txt "
            "with concrete click-by-click adjustments for {driver_name} to apply in the garage."
        ),
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "track": {"type": "string", "description": "Circuit name (e.g., Jeddah, Spa)."},
                "adjustments": {"type": "string", "description": "Recommended setup changes (before -> after)."},
            },
            "required": ["track", "adjustments"],
        },
    },
)
async def _handle_save_recommended_setup(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    track_arg = str(args.get("track") or "").strip() or ctx.telemetry.get_current_track()
    adj_text = str(args.get("adjustments") or "").strip()
    if ctx.dry_run:
        return {
            "result": compact_json(
                {
                    "saved": True,
                    "dry_run": True,
                    "track": track_arg or "General",
                    "adjustments": adj_text,
                }
            )
        }
    result_text = await ctx.telemetry.save_recommended_setup(track_arg, adj_text, ctx.cfg.setups_dir)
    if adj_text and ctx.memory is not None:
        await asyncio.to_thread(
            ctx.memory.save_note, "setup", f"Recommended setup: {adj_text[:150]}", track_arg
        )
    return {"result": result_text}


@tool(
    declaration={
        "name": "inspect_game_screen",
        "description": (
            "Capture ONE single compressed screenshot of {driver_name}'s primary display (F1 25 menu, "
            "Wheel Calibration, Force Feedback, or Car Setup screen) so you can read visible "
            "slider numbers and recommend exact adjustments. Strictly read-only."
        ),
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "focus": {
                    "type": "string",
                    "description": "What screen or menu to look at (e.g., 'F1 25 wheel calibration').",
                },
            },
        },
    },
)
async def _handle_inspect_game_screen(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    focus = str(args.get("focus") or "F1 25 menu")
    if ctx.dry_run:
        return {
            "result": compact_json(
                {
                    "captured": True,
                    "dry_run": True,
                    "focus": focus,
                }
            )
        }
    if ctx.screen_capture is None:
        return {
            "result": compact_json(
                {
                    "captured": False,
                    "error": "Screen capture callback unavailable.",
                }
            )
        }
    res = await ctx.screen_capture(focus)
    return {"result": compact_json(res)}


@tool(
    declaration={
        "name": "save_driver_note",
        "description": (
            "Save a concise persistent note about {driver_name}'s car setup, recurring driving error, "
            "race strategy/tyre lesson, or general preference to local driver memory."
        ),
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "enum": ["setup", "error", "strategy", "preference"],
                    "description": "Note type: setup, error, strategy, or preference.",
                },
                "note": {"type": "string", "description": "Concise 1-sentence note to remember."},
                "track": {
                    "type": "string",
                    "description": "Optional circuit name (e.g., Jeddah, Spa). Auto-filled from telemetry if omitted.",
                },
            },
            "required": ["category", "note"],
        },
    },
)
async def _handle_save_driver_note(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    category = str(args.get("category", ""))
    note = str(args.get("note", ""))
    track_arg = str(args.get("track") or "").strip() or ctx.telemetry.get_current_track()
    if ctx.dry_run:
        return {
            "result": compact_json(
                {
                    "saved": True,
                    "dry_run": True,
                    "category": category,
                    "track": track_arg or "General",
                    "note": note,
                }
            )
        }
    res = await asyncio.to_thread(ctx.memory.save_note, category, note, track_arg)
    return {"result": compact_json(res)}


@tool(
    declaration={
        "name": "get_driver_memory",
        "description": (
            "Retrieve {driver_name}'s saved preferences, track setup/error/strategy notes, all-time track PB & setup, "
            "and optionally compact summaries of recent saved Pits n' Giggles sessions for that circuit."
        ),
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "track": {"type": "string", "description": "Optional circuit name; defaults to active track."},
                "include_past_sessions": {
                    "type": "boolean",
                    "description": "Set true when {driver_name} asks about previous sessions, past PBs, or prior setups.",
                },
            },
        },
    },
)
async def _handle_get_driver_memory(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    track_arg = str(args.get("track") or "").strip() or ctx.telemetry.get_current_track()
    inc_past = bool(args.get("include_past_sessions", False))
    png_data_dir = getattr(ctx.cfg, "png_data_dir", Path("."))
    res = await asyncio.to_thread(
        get_enriched_driver_memory,
        ctx.memory,
        ctx.pb_store,
        png_data_dir,
        track_arg,
        inc_past,
    )
    return {"result": compact_json(res)}


@tool(
    declaration={
        "name": "send_to_factory",
        "description": (
            "Send a software/telemetry feature request or app bug ticket to Marco, the factory SOFTWARE "
            "and telemetry systems engineer, for post-session code patching without interrupting driving. "
            "When the driver says 'tell Marco to fix that' after a missing metric, broken readout, or app bug, "
            "log the EXACT software/telemetry gap (e.g., 'missing best_corners in lap_analysis'), "
            "NEVER driving pace losses or corner mistakes."
        ),
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "kind": {"type": "string", "enum": ["feature", "bug"]},
                "summary": {"type": "string", "description": "Short 1-line software/telemetry ticket title."},
                "details": {"type": "string", "description": "Concrete software bug or missing telemetry/feature details."},
                "priority": {"type": "string", "enum": ["normal", "high"]},
            },
            "required": ["kind", "summary", "details"],
        },
    },
)
async def _handle_send_to_factory(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    kind = str(args.get("kind", "feature"))
    summary = str(args.get("summary", ""))
    details = str(args.get("details", ""))
    priority = str(args.get("priority", "normal"))
    track = ctx.telemetry.get_current_track()
    if ctx.dry_run:
        return {
            "result": compact_json(
                {
                    "queued": True,
                    "dry_run": True,
                    "kind": kind,
                    "priority": priority,
                    "summary": summary,
                    "track": track,
                }
            )
        }
    res = await asyncio.to_thread(
        ctx.factory_queue.enqueue,
        kind,
        summary,
        details,
        priority,
        track,
        ctx.engineer_name,
    )
    if ctx.controller is not None:
        ctx.controller.update_status(pending_tickets=len(ctx.factory_queue.pending_tickets()))
        factory_name = getattr(ctx.cfg, "factory_engineer_name", "Marco")
        ctx.controller.log(
            f"[Factory] Ticket queued for {factory_name}: {res.get('ticket_id')} — {res.get('summary')}"
        )
    return {"result": compact_json(res)}


@tool(
    declaration={
        "name": "ask_strategy_desk",
        "description": (
            "Non-blocking background delegation to the Pit-Wall Strategy Desk ONLY for "
            "multi-lap strategy math, undercut/overcut simulations, or deep setup analysis. "
            "Returns immediately while the desk crunches; report arrives automatically."
        ),
        "parameters_json_schema": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "Specific strategy or setup question to analyze."},
                "focus": {
                    "type": "string",
                    "description": "Optional focus area (e.g., 'undercut', 'stint_math', 'wet_crossover', 'setup').",
                },
            },
            "required": ["question"],
        },
    },
    requires_strategy=True,
)
async def _handle_ask_strategy_desk(ctx: ToolContext, args: dict[str, Any]) -> dict[str, Any]:
    question = str(args.get("question") or "").strip()
    focus = str(args.get("focus") or "").strip()
    if not ctx.dry_run and ctx.strategy_desk_dispatch is not None:
        dispatched = ctx.strategy_desk_dispatch(question, focus)
        if inspect.isawaitable(dispatched):
            await dispatched
    payload: dict[str, Any] = {
        "status": "dispatched",
        "desk": "Strategy Desk",
        "instruction": (
            f"Tell {ctx.driver_name} in 1 short sentence you're checking with the strategy desk "
            "and keep talking normally; the answer will come through in a few seconds."
        ),
    }
    if ctx.dry_run:
        payload["dry_run"] = True
    return {"result": compact_json(payload)}


# ---------------------------------------------------------------------------
# Gemini Tool Declaration Builder
# ---------------------------------------------------------------------------


def build_gemini_tools(
    include_strategy_tool: bool = True,
    driver_name: str = "Driver",
) -> list[types.Tool]:
    """Build Gemini Live FunctionDeclarations from the unified `TOOLS` registry.

    Returns 9 declarations when `include_strategy_tool=True`, or 8 when `False`.
    """
    resolved_driver = (driver_name or "Driver").strip() or "Driver"
    decls: list[types.FunctionDeclaration] = []
    for registered in TOOLS.values():
        if registered.requires_strategy and not include_strategy_tool:
            continue
        rendered = _render_driver_placeholders(registered.declaration, resolved_driver)
        decls.append(types.FunctionDeclaration(**rendered))
    return [types.Tool(function_declarations=decls)]


# ---------------------------------------------------------------------------
# Centralized Async Tool Dispatcher, Micro-Batcher & Immediate Task Lifecycle
# ---------------------------------------------------------------------------


async def execute_tool_call(ctx: ToolContext, call: Any) -> types.FunctionResponse:
    """Execute one Gemini Live function call and build its FunctionResponse (without sending).

    - Runs registered handlers via `TOOLS[call.name].run(ctx, args)`.
    - Delegates unknown tools to `ctx.mcp_fallback(name, args)` or returns an error dict.
    - Sanitizes handler exceptions without swallowing `asyncio.CancelledError`.
    - Omits `scheduling` on `FunctionResponse` (standard blocking declarations).
    """
    call_name = str(getattr(call, "name", "") or "")
    call_id = getattr(call, "id", None)
    call_args = dict(getattr(call, "args", None) or {})

    if ctx.controller is not None:
        ctx.controller.log(f"[Tool] -> {call_name}({call_args or ''})")

    try:
        if call_name in TOOLS:
            result = await TOOLS[call_name].run(ctx, call_args)
            if not isinstance(result, dict):
                result = {"result": compact_json(result)}
        elif ctx.mcp_fallback is not None:
            fb = await ctx.mcp_fallback(call_name, call_args)
            result = fb if isinstance(fb, dict) else {"result": str(fb)}
        else:
            result = {"error": f"Unknown tool: {call_name}"}
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        safe_err = _sanitize_error_text(str(exc))
        if ctx.err_logger is not None:
            log_runtime_error(ctx.err_logger, f"Tool '{call_name}' failed", safe_err)
        result = {"error": safe_err}

    return types.FunctionResponse(
        id=call_id,
        name=call_name,
        response=result,
    )


async def dispatch(
    ctx: ToolContext,
    send_tool_response: Callable[[list[types.FunctionResponse]], Awaitable[Any]],
    call: Any,
) -> types.FunctionResponse:
    """Execute one Gemini Live function call and transmit its FunctionResponse."""
    fn_resp = await execute_tool_call(ctx, call)
    call_name = str(getattr(call, "name", "") or "")

    _delivered = False
    try:
        send_res = await send_tool_response([fn_resp])
        _delivered = send_res is not False
    except asyncio.CancelledError:
        raise
    except Exception as send_exc:
        _delivered = False
        safe_send_err = _sanitize_error_text(str(send_exc))
        if ctx.err_logger is not None:
            log_runtime_error(ctx.err_logger, f"Tool '{call_name}' response send skipped (session closed)", safe_send_err)

    if not _delivered and ctx.controller is not None:
        ctx.controller.log(f"[Tool] Response for '{call_name}' not delivered (session closed).")

    return fn_resp


class _ToolResponseBatch:
    """Single micro-batched group of same-turn tool calls flushed via one send_tool_response."""

    def __init__(
        self,
        *,
        batcher: "ToolResponseBatcher",
        ctx: ToolContext,
        send_tool_response: Callable[[list[types.FunctionResponse]], Awaitable[Any]],
        window_s: float,
    ) -> None:
        self._batcher = batcher
        self._ctx = ctx
        self._send_tool_response = send_tool_response
        self._window_s = max(0.0, float(window_s))
        self.sealed: bool = False
        self.order: list[str] = []
        self.exec_tasks: dict[str, asyncio.Task[types.FunctionResponse]] = {}
        self.responses: dict[str, types.FunctionResponse] = {}
        self.cancelled_ids: set[str] = set()
        self.flush_task: asyncio.Task[None] = asyncio.create_task(
            self._run_flush(),
            name="tool_batch_flush",
        )

    def add(self, call_key: str, exec_task: asyncio.Task[types.FunctionResponse]) -> None:
        self.order.append(call_key)
        self.exec_tasks[call_key] = exec_task

    def mark_response(self, call_key: str, resp: types.FunctionResponse) -> None:
        if call_key not in self.cancelled_ids:
            self.responses[call_key] = resp

    def mark_cancelled(self, call_key: str) -> None:
        self.cancelled_ids.add(call_key)
        self.responses.pop(call_key, None)

    async def _run_flush(self) -> None:
        try:
            if self._window_s > 0.0:
                await asyncio.sleep(self._window_s)
            self.sealed = True
            if self._batcher._open_batch is self:
                self._batcher._open_batch = None

            for call_key in list(self.order):
                if call_key in self.cancelled_ids:
                    continue
                t = self.exec_tasks.get(call_key)
                if t is None:
                    continue
                try:
                    resp = await asyncio.shield(t)
                    if call_key not in self.cancelled_ids:
                        self.responses[call_key] = resp
                except asyncio.CancelledError:
                    cur = asyncio.current_task()
                    if cur is not None and cur.cancelling():
                        raise
                    self.mark_cancelled(call_key)

            to_send = [
                self.responses[cid]
                for cid in self.order
                if cid not in self.cancelled_ids and cid in self.responses
            ]
            if not to_send:
                return

            delivered = False
            try:
                send_res = await self._send_tool_response(to_send)
                delivered = send_res is not False
            except asyncio.CancelledError:
                raise
            except Exception as send_exc:
                delivered = False
                safe_send_err = _sanitize_error_text(str(send_exc))
                if self._ctx.err_logger is not None:
                    log_runtime_error(
                        self._ctx.err_logger,
                        "Batched tool response send skipped (session closed)",
                        safe_send_err,
                    )

            if not delivered and self._ctx.controller is not None:
                names = ", ".join(str(r.name or "") for r in to_send)
                self._ctx.controller.log(f"[Tool] Response for '{names}' not delivered (session closed).")
        finally:
            self.sealed = True
            if self._batcher._open_batch is self:
                self._batcher._open_batch = None
            self._batcher._batches.discard(self)
            self._batcher._cleanup_if_idle()


class ToolResponseBatcher:
    """Coalesces concurrent same-turn tool calls into ONE `send_tool_response(responses)` frame.

    - Launches each tool call IMMEDIATELY upon arrival (B5 safe: unaffected by `interrupted=True`).
    - Collects all calls in the same `msg.tool_call` frame plus any sibling `msg.tool_call`
      arriving within `window_s` (default 60 ms) before sealing and emitting one response frame.
    - Respects per-call targeted cancellation (`msg.tool_call_cancellation`) cleanly.
    """

    def __init__(
        self,
        window_s: float = TOOL_MICRO_BATCH_WINDOW_S,
        *,
        _registry_key: int | None = None,
    ) -> None:
        self.window_s = max(0.0, float(window_s))
        self._open_batch: _ToolResponseBatch | None = None
        self._batches: set[_ToolResponseBatch] = set()
        self._registry_key = _registry_key

    def _cleanup_if_idle(self) -> None:
        if self._registry_key is not None and not self._batches:
            if _IMPLICIT_BATCHERS.get(self._registry_key) is self:
                _IMPLICIT_BATCHERS.pop(self._registry_key, None)

    def _get_or_open_batch(
        self,
        ctx: ToolContext,
        send_tool_response: Callable[[list[types.FunctionResponse]], Awaitable[Any]],
    ) -> _ToolResponseBatch:
        batch = self._open_batch
        if (
            batch is None
            or batch.sealed
            or batch.flush_task.done()
            or batch._send_tool_response is not send_tool_response
        ):
            batch = _ToolResponseBatch(
                batcher=self,
                ctx=ctx,
                send_tool_response=send_tool_response,
                window_s=self.window_s,
            )
            self._open_batch = batch
            self._batches.add(batch)
        return batch

    def schedule_calls(
        self,
        function_calls: list[Any],
        *,
        ctx: ToolContext,
        send_tool_response: Callable[[list[types.FunctionResponse]], Awaitable[Any]],
        active_tool_tasks: dict[str, asyncio.Task[Any]],
    ) -> list[asyncio.Task[Any]]:
        batch = self._get_or_open_batch(ctx, send_tool_response)
        scheduled: list[asyncio.Task[Any]] = []
        for fc in function_calls:
            raw_id = getattr(fc, "id", None)
            call_key = str(raw_id) if raw_id is not None else f"call-{id(fc)}"
            call_name = str(getattr(fc, "name", "unknown") or "unknown")
            exec_task = asyncio.create_task(
                execute_tool_call(ctx, fc),
                name=f"tool_exec:{call_name}:{call_key}",
            )
            batch.add(call_key, exec_task)

            async def _run_wrapped(
                _batch: _ToolResponseBatch = batch,
                _key: str = call_key,
                _exec: asyncio.Task[types.FunctionResponse] = exec_task,
            ) -> types.FunctionResponse:
                try:
                    fn_resp = await _exec
                except asyncio.CancelledError:
                    if not _exec.done():
                        _exec.cancel()
                        try:
                            await _exec
                        except asyncio.CancelledError:
                            pass
                    _batch.mark_cancelled(_key)
                    raise

                _batch.mark_response(_key, fn_resp)
                try:
                    await asyncio.shield(_batch.flush_task)
                except asyncio.CancelledError:
                    _batch.mark_cancelled(_key)
                    raise
                return fn_resp

            wrapper_task = asyncio.create_task(
                _run_wrapped(),
                name=f"tool:{call_name}:{call_key}",
            )
            active_tool_tasks[call_key] = wrapper_task

            def _cleanup(done_task: asyncio.Task[Any], cid: str = call_key) -> None:
                if active_tool_tasks.get(cid) is done_task:
                    active_tool_tasks.pop(cid, None)

            wrapper_task.add_done_callback(_cleanup)
            scheduled.append(wrapper_task)
        return scheduled

    async def cancel_all(self) -> None:
        self._open_batch = None
        batches = list(self._batches)
        flush_tasks: list[asyncio.Task[Any]] = []
        for b in batches:
            b.sealed = True
            for et in b.exec_tasks.values():
                if not et.done():
                    et.cancel()
            if not b.flush_task.done():
                b.flush_task.cancel()
            flush_tasks.append(b.flush_task)
            flush_tasks.extend(b.exec_tasks.values())
        if flush_tasks:
            await asyncio.gather(*flush_tasks, return_exceptions=True)
        self._batches.clear()
        self._cleanup_if_idle()


_IMPLICIT_BATCHERS: dict[int, ToolResponseBatcher] = {}


def process_live_tool_events(
    msg: Any,
    *,
    ctx: ToolContext,
    send_tool_response: Callable[[list[types.FunctionResponse]], Awaitable[Any]],
    active_tool_tasks: dict[str, asyncio.Task[Any]],
    batcher: ToolResponseBatcher | None = None,
) -> list[asyncio.Task[Any]]:
    """Immediately schedule incoming `tool_call`s (micro-batched) and cancel matching IDs.

    Does NOT wait for `turn_complete` and is completely unaffected by `server_content.interrupted`.
    """
    tc_cancel = getattr(msg, "tool_call_cancellation", None)
    cancel_ids = getattr(tc_cancel, "ids", None) if tc_cancel is not None else None
    if cancel_ids:
        for cid in cancel_ids:
            key = str(cid)
            existing = active_tool_tasks.get(key)
            if existing is not None and not existing.done():
                existing.cancel()

    tool_call = getattr(msg, "tool_call", None)
    function_calls = getattr(tool_call, "function_calls", None) if tool_call is not None else None
    if not function_calls:
        return []

    eff_batcher = batcher
    if eff_batcher is None:
        key = id(active_tool_tasks)
        eff_batcher = _IMPLICIT_BATCHERS.get(key)
        if eff_batcher is None:
            eff_batcher = ToolResponseBatcher(window_s=TOOL_MICRO_BATCH_WINDOW_S, _registry_key=key)
            _IMPLICIT_BATCHERS[key] = eff_batcher

    return eff_batcher.schedule_calls(
        list(function_calls),
        ctx=ctx,
        send_tool_response=send_tool_response,
        active_tool_tasks=active_tool_tasks,
    )


async def cancel_all_tool_tasks(
    active_tool_tasks: dict[str, asyncio.Task[Any]],
    *,
    batcher: ToolResponseBatcher | None = None,
) -> None:
    """Cancel and await all in-flight tool tasks and pending micro-batches cleanly."""
    tasks = list(active_tool_tasks.values())
    for task in tasks:
        if not task.done():
            task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    active_tool_tasks.clear()

    eff_batcher = batcher if batcher is not None else _IMPLICIT_BATCHERS.pop(id(active_tool_tasks), None)
    if eff_batcher is not None:
        await eff_batcher.cancel_all()
