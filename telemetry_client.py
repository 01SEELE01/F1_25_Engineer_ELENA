"""Ultra-lightweight async telemetry bridge for F1 25.

Primary source: Pits n' Giggles v4.4.2 built-in MCP HTTP server (http://localhost:4770).
Fallback source: Optional F1 25 UDP forwarding listener on 127.0.0.1:20778 (~2 Hz throttled).
"""

from __future__ import annotations

import asyncio
from collections import deque
from datetime import datetime
import json
import logging
import math
import os
from pathlib import Path
import re
import struct
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

_ERR_LOGGER = logging.getLogger("f125_race_engineer.errors")

from micro_sectors import (
    LOCKUP_SLIP_THRESHOLD,
    WHEEL_ORDER,
    WHEELSPIN_SLIP_THRESHOLD,
    MicroSectorTracker,
    format_delta_ms,
    format_lap_time_ms,
)
from race_models import PitWallModelEngine
from state import (
    AlertSnapshot,
    Damage,
    RaceState,
    SafetyCar,
    Session,
    merge_race_states,
)
from wheel_input import read_physical_wheel_axes

# ---------------------------------------------------------------------------
# Compact JSON utilities (keep Gemini Live tool outputs tiny & fast)
# ---------------------------------------------------------------------------

MAX_TOOL_OUTPUT_CHARS = 2400
PRE_TELEMETRY_HONESTY_NOTE = (
    "Live telemetry not connected yet; trust the driver's stated car category (F1/F2) "
    "and do not contradict them."
)


def _shrink_value(val: Any, depth: int = 0) -> Any:
    if isinstance(val, float):
        return round(val, 2)
    if isinstance(val, dict):
        if depth >= 4:
            return {k: v for k, v in list(val.items())[:8]}
        out: dict[str, Any] = {}
        for k, v in val.items():
            if v is None or v == "" or v == [] or v == {}:
                continue
            out[k] = _shrink_value(v, depth + 1)
        return out
    if isinstance(val, list):
        if len(val) > 12:
            val = val[:12]
        return [_shrink_value(item, depth + 1) for item in val]
    if isinstance(val, str) and len(val) > 220:
        return val[:217] + "..."
    return val


def compact_json(data: Any, max_chars: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    """Serialize data into compact JSON with rounded floats and bounded length."""
    if isinstance(data, str):
        text = data.strip()
        try:
            parsed = json.loads(text)
            text = json.dumps(_shrink_value(parsed), separators=(",", ":"), ensure_ascii=False)
        except Exception:
            pass
        return text[:max_chars]
    text = json.dumps(_shrink_value(data), separators=(",", ":"), ensure_ascii=False)
    return text[:max_chars]


# ---------------------------------------------------------------------------
# Normalized snapshot for proactive race alerts (re-exported from `state.py`)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Primary: Pits n' Giggles MCP HTTP Client
# ---------------------------------------------------------------------------


class PitsNGigglesMCPClient:
    """Minimal persistent async JSON-RPC client for Pits n' Giggles MCP HTTP server."""

    def __init__(self, base_url: str = "http://localhost:4770", timeout: float = 3.0):
        self._configured_url = base_url.rstrip("/")
        self.endpoint_url = self._configured_url
        self.timeout = timeout
        self._req_id = 0
        self._session_id: str | None = None
        self._client: httpx.AsyncClient | None = None
        self.available_tools: list[dict[str, Any]] = []
        self.connected: bool = False
        self._poll_tool_names: list[str] = []

    def _next_id(self) -> int:
        self._req_id += 1
        return self._req_id

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=self.timeout,
                limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
        self._client = None
        self.connected = False

    def _candidate_urls(self) -> list[str]:
        url = self._configured_url
        if url.endswith("/mcp"):
            return [url, url[:-4]]
        return [f"{url}/mcp", url]

    async def _rpc(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        is_notification: bool = False,
        url_override: str | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if not is_notification:
            payload["id"] = self._next_id()
        if params is not None:
            payload["params"] = params

        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        }
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id

        client = self._get_client()
        resp = await client.post(url_override or self.endpoint_url, json=payload, headers=headers)
        resp.raise_for_status()

        if "mcp-session-id" in resp.headers:
            self._session_id = resp.headers["mcp-session-id"]

        if is_notification or resp.status_code == 202 or not resp.text.strip():
            return {"result": {}}

        content_type = resp.headers.get("content-type", "")
        if "text/event-stream" in content_type:
            last_obj: dict[str, Any] = {"result": {}}
            for line in resp.text.splitlines():
                if line.startswith("data:"):
                    raw = line[5:].strip()
                    if not raw:
                        continue
                    try:
                        parsed = json.loads(raw)
                        if isinstance(parsed, dict):
                            last_obj = parsed
                            if "result" in parsed or "error" in parsed:
                                return parsed
                    except json.JSONDecodeError:
                        continue
            return last_obj

        return resp.json()

    async def initialize(self) -> list[dict[str, Any]]:
        """Auto-detect MCP endpoint path, initialize session, and discover telemetry tools."""
        last_exc: Exception | None = None
        init_params = {
            "protocolVersion": "2025-03-26",
            "capabilities": {},
            "clientInfo": {"name": "f125-race-engineer", "version": "0.3.0-beta"},
        }

        for candidate in self._candidate_urls():
            try:
                self._session_id = None
                await self._rpc("initialize", init_params, url_override=candidate)
                self.endpoint_url = candidate
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc

        if last_exc is not None:
            self.connected = False
            raise last_exc

        # Best-effort MCP initialized notification
        try:
            await self._rpc("notifications/initialized", {}, is_notification=True)
        except Exception:
            pass

        tools_resp = await self._rpc("tools/list", {})
        self.available_tools = tools_resp.get("result", {}).get("tools", []) or []
        self.connected = True
        self._select_poll_tools()
        return self.available_tools

    def _select_poll_tools(self) -> None:
        """Pick zero-required-arg read-only tools suitable for low-overhead alert polling."""
        no_req_tools: list[str] = []
        for tool in self.available_tools:
            name = tool.get("name", "")
            if not name:
                continue
            schema = tool.get("inputSchema") or {}
            required = schema.get("required") or []
            if not required:
                no_req_tools.append(name)

        # Prefer a single comprehensive live/overview/status tool if available
        overview_keywords = ("live", "race_state", "overview", "snapshot", "status", "telemetry", "summary")
        for kw in overview_keywords:
            for name in no_req_tools:
                if kw in name.lower():
                    self._poll_tool_names = [name]
                    return

        # Otherwise pick up to 3 focused read-only tools (session/weather, tyres/damage, fuel)
        selected: list[str] = []
        for group in (
            ("session", "weather", "flag"),
            ("damage", "tyre", "tire"),
            ("fuel", "car"),
        ):
            for name in no_req_tools:
                lname = name.lower()
                if any(k in lname for k in group) and name not in selected:
                    selected.append(name)
                    break
        self._poll_tool_names = selected[:3]

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        """Invoke a Pits n' Giggles MCP tool and return compact JSON text."""
        try:
            resp = await self._rpc(
                "tools/call",
                {"name": name, "arguments": arguments or {}},
            )
            if "error" in resp:
                return compact_json({"error": resp["error"]})
            result = resp.get("result", {})
            content = result.get("content", [])
            if isinstance(content, list) and content:
                parts = [c.get("text", "") for c in content if isinstance(c, dict) and c.get("text")]
                raw_text = "\n".join(parts)
                return compact_json(raw_text)
            return compact_json(result)
        except Exception as exc:
            return compact_json({"error": f"MCP tool '{name}' failed: {exc}"})

    async def poll_race_state(self) -> RaceState | None:
        """Poll discovered read-only MCP tools and return a typed `RaceState`."""
        if not self.connected or not self._poll_tool_names:
            return None

        merged: dict[str, Any] = {}
        for tool_name in self._poll_tool_names:
            raw = await self.call_tool(tool_name, {})
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict) and "error" not in parsed:
                    merged[tool_name] = parsed
            except Exception:
                continue

        if not merged:
            return None

        return parse_mcp_payload(merged)

    async def poll_alert_snapshot(self) -> AlertSnapshot | None:
        """Poll discovered read-only MCP tools and normalize key alert metrics."""
        rs = await self.poll_race_state()
        return rs.to_alert_snapshot() if rs is not None else None


def _iter_kv(obj: Any):
    """Yield (lowercase_key, value) pairs recursively from nested JSON dicts."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield str(k).lower(), v
            if isinstance(v, (dict, list)):
                yield from _iter_kv(v)
    elif isinstance(obj, list):
        for item in obj[:12]:
            if isinstance(item, (dict, list)):
                yield from _iter_kv(item)


def _to_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if isinstance(val, str):
        cleaned = val.strip().replace("%", "").replace("+", "")
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def _resolve_track_value(val: Any) -> str:
    if isinstance(val, int) and not isinstance(val, bool):
        return _TRACK_ID_MAP.get(val, "")
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in ("unknown", "none", "n/a", "-1"):
            return ""
        if s.isdigit():
            return _TRACK_ID_MAP.get(int(s), "")
        return s.replace("_", " ")
    if isinstance(val, dict):
        for k in ("name", "track_name", "circuit", "id", "track_id"):
            if k in val:
                resolved = _resolve_track_value(val[k])
                if resolved:
                    return resolved
    return ""


def _resolve_session_type_value(val: Any) -> str:
    """Resolve int or string F1 25 session type (including ID 18 -> 'Time Trial')."""
    if isinstance(val, int) and not isinstance(val, bool):
        return _SESSION_MAP.get(val, str(val))
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return ""
        if s.isdigit():
            return _SESSION_MAP.get(int(s), s)
        norm = s.replace("_", " ").replace("-", " ").strip()
        low = norm.lower()
        if low in ("time trial", "timetrial", "tt"):
            return "Time Trial"
        return norm
    return ""


_EXACT_PAUSED_KEYS = frozenset({"game_paused", "paused", "is_paused"})
_EXACT_TRACK_KEYS = frozenset({"track", "track_name", "circuit", "circuit_name", "track_id"})
_EXACT_SESSION_KEYS = frozenset({"session_type", "sessiontype", "session_name"})
_EXACT_FORMULA_KEYS = frozenset({"formula", "car_formula", "formula_name"})
_EXACT_SC_KEYS = frozenset({"safety_car", "safety_car_status", "safetycar", "safetycar_status"})
_EXACT_RED_FLAG_KEYS = frozenset({"red_flag", "red_flag_active", "is_red_flag", "redflag"})
_EXACT_WEATHER_KEYS = frozenset({"weather", "current_weather", "track_weather"})
_EXACT_RAIN_PCT_KEYS = frozenset({"incoming_rain_pct", "rain_pct", "rain_percent", "rain_chance", "rain_probability"})
_EXACT_RAIN_MIN_KEYS = frozenset({"incoming_rain_min", "rain_eta_min"})
_EXACT_WING_FL_KEYS = frozenset({"front_left_wing_damage", "fl_wing_damage", "frontleftwingdamage", "fl_wing_pct"})
_EXACT_WING_FR_KEYS = frozenset({"front_right_wing_damage", "fr_wing_damage", "frontrightwingdamage", "fr_wing_pct"})
_EXACT_FLOOR_KEYS = frozenset({"floor_damage", "floordamage", "floor_pct"})
_EXACT_TYRE_WEAR_KEYS = frozenset({"tyre_wear", "tyres_wear", "tire_wear", "wear_pct"})
_EXACT_FUEL_MARGIN_KEYS = frozenset(
    {"fuel_remaining_laps", "fuel_margin", "fuel_margin_laps", "fuel_delta", "fuel_surplus_laps", "margin_laps"}
)
_EXACT_BRAKE_KEYS = frozenset({"brake", "brake_input", "brake_pct"})
_EXACT_STEER_KEYS = frozenset({"steer", "steering", "steer_input"})
_EXACT_SPEED_KEYS = frozenset({"speed", "speed_kph", "speed_kmph"})


def _is_ignored_count_or_history_key(norm_key: str) -> bool:
    """Explicitly reject count/history fields so `num_red_flag_periods` never triggers flags."""
    return (
        norm_key.startswith("num_")
        or norm_key.endswith("_periods")
        or norm_key.endswith("_count")
        or norm_key.endswith("_history")
    )


def _parse_bool_flag(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, str):
        s = val.strip().upper()
        if s in ("TRUE", "ACTIVE", "RED"):
            return True
        if s in ("FALSE", "NONE", "INACTIVE", "0"):
            return False
    return None


def parse_mcp_payload(data: dict[str, Any]) -> RaceState:
    """Parse an MCP or normalized snapshot dict into a typed `RaceState` using exact keys only.

    - Never uses substring matching (count/history keys like `num_safety_car_periods`
      and `num_red_flag_periods` are ignored).
    - Recognizes both Pits n' Giggles keys (`front_left_wing_damage`, `tyre_wear`) and
      normalized snapshot keys (`fl_wing_pct`, `wear_pct`).
    - Unreported fields remain `None` (distinct from explicit `0`).
    """
    paused: bool | None = None
    session_ended: bool | None = None
    track = ""
    session_name = ""
    formula = ""
    has_ers: bool | None = None
    speed_unit: str = "KPH"
    safety_car: SafetyCar | None = None
    red_flag: bool | None = None
    yellow_flag_sectors: tuple[int, ...] = ()
    blue_flag: bool = False
    weather: str | None = None
    incoming_rain_pct: int | None = None
    incoming_rain_min: int | None = None
    wing_fl: int | None = None
    wing_fr: int | None = None
    floor: int | None = None
    drs_fault: bool = False
    ers_fault: bool = False
    gearbox_pct: int | None = None
    engine_pct: int | None = None
    blisters_pct: dict[str, int] | None = None
    tyre_wear: dict[str, float] | None = None
    fuel_margin_laps: float | None = None
    brake: float | None = None
    steer: float | None = None
    speed_kph: float | None = None
    driver_status: int | None = None
    on_track: bool | None = None

    for raw_k, v in _iter_kv(data):
        nk = raw_k.strip().replace("-", "_")
        if not nk or _is_ignored_count_or_history_key(nk):
            continue

        if nk in _EXACT_PAUSED_KEYS and isinstance(v, bool):
            paused = v
        elif nk == "session_ended" and isinstance(v, bool):
            session_ended = v
        elif nk in _EXACT_TRACK_KEYS:
            if not track:
                resolved = _resolve_track_value(v)
                if resolved:
                    track = resolved
        elif nk in _EXACT_SESSION_KEYS:
            resolved_sess = _resolve_session_type_value(v)
            if resolved_sess:
                session_name = resolved_sess
        elif nk in _EXACT_FORMULA_KEYS and isinstance(v, str) and v.strip():
            formula = v.strip()
        elif nk == "has_ers" and isinstance(v, bool):
            has_ers = v
        elif nk == "speed_unit" and isinstance(v, str) and v.strip().upper() in ("MPH", "KPH"):
            speed_unit = v.strip().upper()
        elif nk == "yellow_flag_sectors" and isinstance(v, (list, tuple)):
            sectors_parsed = tuple(
                sorted({int(x) for x in v if isinstance(x, int) and not isinstance(x, bool) and x in (1, 2, 3)})
            )
            if sectors_parsed:
                yellow_flag_sectors = sectors_parsed
        elif nk == "blue_flag":
            parsed_bf = _parse_bool_flag(v)
            if parsed_bf is not None:
                blue_flag = blue_flag or parsed_bf
        elif nk in _EXACT_SPEED_KEYS:
            num = _to_float(v)
            if num is not None and (speed_kph is None or num > speed_kph):
                speed_kph = num
                if num >= 10.0:
                    on_track = True
        elif nk == "driver_status":
            if isinstance(v, int) and not isinstance(v, bool):
                driver_status = v
                if v in (1, 2, 3, 4):
                    on_track = True
            elif isinstance(v, str):
                low_ds = v.strip().lower()
                if any(tok in low_ds for tok in ("flying", "out lap", "on track", "in lap")):
                    on_track = True
        elif nk in _EXACT_SC_KEYS:
            parsed_sc = SafetyCar.from_value(v)
            if parsed_sc is not None:
                safety_car = parsed_sc
        elif nk in _EXACT_RED_FLAG_KEYS:
            parsed_rf = _parse_bool_flag(v)
            if parsed_rf is not None:
                red_flag = parsed_rf if red_flag is None else (red_flag or parsed_rf)
        elif nk in _EXACT_WEATHER_KEYS:
            if isinstance(v, str) and v.strip():
                weather = v.strip()
            elif isinstance(v, dict) and isinstance(v.get("current"), str) and v["current"].strip():
                weather = v["current"].strip()
        elif nk in _EXACT_RAIN_PCT_KEYS:
            num = _to_float(v)
            if num is not None and (incoming_rain_pct is None or int(num) > incoming_rain_pct):
                incoming_rain_pct = int(num)
        elif nk in _EXACT_RAIN_MIN_KEYS:
            num = _to_float(v)
            if num is not None:
                incoming_rain_min = int(num)
        elif nk in _EXACT_WING_FL_KEYS:
            num = _to_float(v)
            if num is not None:
                wing_fl = int(num)
        elif nk in _EXACT_WING_FR_KEYS:
            num = _to_float(v)
            if num is not None:
                wing_fr = int(num)
        elif nk in _EXACT_FLOOR_KEYS:
            num = _to_float(v)
            if num is not None:
                floor = int(num)
        elif nk == "drs_fault":
            parsed_df = _parse_bool_flag(v)
            if parsed_df is not None:
                drs_fault = drs_fault or parsed_df
        elif nk == "ers_fault":
            parsed_ef = _parse_bool_flag(v)
            if parsed_ef is not None:
                ers_fault = ers_fault or parsed_ef
        elif nk in ("gearbox_pct", "gearbox_damage"):
            num = _to_float(v)
            if num is not None:
                gearbox_pct = int(num)
        elif nk in ("engine_pct", "engine_damage"):
            num = _to_float(v)
            if num is not None:
                engine_pct = int(num)
        elif nk in ("blisters_pct", "tyre_blisters"):
            if isinstance(v, dict):
                parsed_blisters: dict[str, int] = {}
                for corner_key, b_val in v.items():
                    num = _to_float(b_val)
                    if num is not None:
                        parsed_blisters[str(corner_key).upper()] = int(num)
                if parsed_blisters:
                    blisters_pct = parsed_blisters
        elif nk in _EXACT_TYRE_WEAR_KEYS:
            if isinstance(v, dict):
                parsed_wear: dict[str, float] = {}
                for corner_key, wear_val in v.items():
                    num = _to_float(wear_val)
                    if num is not None:
                        parsed_wear[str(corner_key).upper()] = num
                if parsed_wear:
                    tyre_wear = parsed_wear
            elif isinstance(v, list) and len(v) == 4:
                parsed_wear = {}
                for corner, wear_val in zip(("RL", "RR", "FL", "FR"), v):
                    num = _to_float(wear_val)
                    if num is not None:
                        parsed_wear[corner] = num
                if parsed_wear:
                    tyre_wear = parsed_wear
        elif nk in _EXACT_FUEL_MARGIN_KEYS:
            num = _to_float(v)
            if num is not None:
                fuel_margin_laps = num
        elif nk in _EXACT_BRAKE_KEYS:
            num = _to_float(v)
            if num is not None:
                brake = num / 100.0 if num > 1.5 else num
        elif nk in _EXACT_STEER_KEYS:
            num = _to_float(v)
            if num is not None:
                steer = num / 100.0 if abs(num) > 1.5 else num

    return RaceState(
        session=Session.from_name(session_name),
        session_name=session_name,
        formula=formula or "Unknown",
        has_ers=has_ers,
        track=track,
        speed_unit=speed_unit,
        session_ended=session_ended,
        active=True,
        paused=paused,
        safety_car=safety_car,
        red_flag=red_flag,
        yellow_flag_sectors=yellow_flag_sectors,
        blue_flag=blue_flag,
        weather=weather,
        incoming_rain_pct=incoming_rain_pct,
        incoming_rain_min=incoming_rain_min,
        damage=Damage(
            wing_fl=wing_fl,
            wing_fr=wing_fr,
            floor=floor,
            drs_fault=drs_fault,
            ers_fault=ers_fault,
            gearbox_pct=gearbox_pct,
            engine_pct=engine_pct,
            blisters_pct=blisters_pct,
        ),
        tyre_wear=tyre_wear,
        blisters_pct=blisters_pct,
        fuel_margin_laps=fuel_margin_laps,
        brake=brake,
        steer=steer,
        on_track=on_track,
        driver_status=driver_status,
        speed_kph=speed_kph,
        timestamp=time.monotonic(),
    )


state_from_dict = parse_mcp_payload


def _extract_snapshot_from_dict(data: dict[str, Any]) -> AlertSnapshot:
    """Backward-compatible wrapper projecting exact `parse_mcp_payload` to `AlertSnapshot`."""
    return parse_mcp_payload(data).to_alert_snapshot()


# ---------------------------------------------------------------------------
# Fallback: Ultra-lightweight F1 25 UDP Telemetry Listener (127.0.0.1:20778)
# ---------------------------------------------------------------------------

_HEADER_STRUCT = struct.Struct("<HBBBBBQfIIBB")  # 29 bytes
_SESSION_PREFIX = struct.Struct("<BbbBHBbBHHBBBBBB")  # 19 bytes (offset 29..48)
_MARSHAL_ZONE_STRUCT = struct.Struct("<fb")  # 5 bytes (zoneStart float, zoneFlag int8)
_WEATHER_SAMPLE = struct.Struct("<BBBbbbbB")  # 8 bytes
_PENA_STRUCT = struct.Struct("<BBBBBBB")  # 7 bytes (offset 33..40)
_FTLP_STRUCT = struct.Struct("<Bf")  # 5 bytes (offset 33..38)
_SGSV_STRUCT = struct.Struct("<Bf")  # 5 bytes (offset 33..38, F1 25 stopTime)
_LAP_PREFIX = struct.Struct("<IIHBHBHBHBfffBBBBBBBBBBBBBB")  # 46 bytes
_PARTICIPANT_PREFIX = struct.Struct("<BBBBBBB32s")  # 39 bytes
_SETUP_STRUCT_50 = struct.Struct("<BBBBffffBBBBBBBBBffffBf")  # 50 bytes (F1 24/25 w/ engineBraking)
_SETUP_STRUCT_49 = struct.Struct("<BBBBffffBBBBBBBBffffBf")  # 49 bytes (legacy fallback)
_TELEMETRY_PREFIX = struct.Struct("<HfffBbHBBH4H4B4BH4f")  # 56 bytes
_STATUS_STRUCT = struct.Struct("<BBBBBfffHHBBHBBBbfffBfffB")  # 55 bytes
_DAMAGE_PREFIX = struct.Struct("<4f4B4B4B10B")  # 38 bytes, 26 fields (F1 25 stride=46: includes tyreBlisters[4])
_DAMAGE_PREFIX_LEGACY = struct.Struct("<4f4B4B10B")  # 34 bytes, 22 fields (F1 24 stride=42 fallback)
# F1 25 Packet 13 (Motion Ex, 273 bytes, player-only):
# Header (29) + suspPos[4](16) + suspVel[4](16) + suspAcc[4](16) + wheelSpeed[4](16) = offset 93 -> wheelSlipRatio[4]
_MOTION_EX_SLIP_OFFSET = 93
_MOTION_EX_SLIP_STRUCT = struct.Struct("<4f")  # (RL, RR, FL, FR)
_MOTION_EX_MIN_LEN = 109
_MOTION_EX_F125_LEN = 273

_WEATHER_MAP = {
    0: "Clear",
    1: "Light Cloud",
    2: "Overcast",
    3: "Light Rain",
    4: "Heavy Rain",
    5: "Storm",
}
_FORMULA_MAP = {
    0: "F1 Modern",
    1: "F1 Classic",
    2: "F2",
    3: "F1 Generic",
    4: "Beta",
    6: "Esports",
    8: "F1 World",
    9: "F1 Elimination",
    13: "F1 26",
}
_SC_MAP = {0: "NONE", 1: "FULL_SC", 2: "VSC", 3: "FORMATION"}
_SESSION_MAP = {
    0: "Unknown",
    1: "P1",
    2: "P2",
    3: "P3",
    4: "Short P",
    5: "Q1",
    6: "Q2",
    7: "Q3",
    8: "Short Q",
    9: "OSQ",
    10: "Sprint Shootout 1",
    11: "Sprint Shootout 2",
    12: "Sprint Shootout 3",
    13: "Short Sprint Shootout",
    14: "One-Shot Sprint Shootout",
    15: "Race",
    16: "Race 2",
    17: "Race 3",
    18: "Time Trial",
}
_ACTUAL_TYRE_MAP = {
    16: "C5",
    17: "C4",
    18: "C3",
    19: "C2",
    20: "C1",
    21: "C0",
    22: "C6",
    7: "Inter",
    8: "Wet",
    11: "F2 SuperSoft",
    12: "F2 Soft",
    13: "F2 Medium",
    14: "F2 Hard",
    15: "F2 Wet",
}
_VISUAL_TYRE_MAP = {
    16: "Soft",
    17: "Medium",
    18: "Hard",
    7: "Inter",
    8: "Wet",
    19: "SuperSoft",
    20: "Soft",
    21: "Medium",
    22: "Hard",
    15: "Wet",
}
_ERS_MODE_MAP = {0: "None", 1: "Medium", 2: "Hotlap", 3: "Overtake"}
_DRSD_REASON_MAP = {
    0: "Wet track",
    1: "Safety Car",
    2: "Red Flag",
    3: "Minimum lap not reached",
}
_PENALTY_TYPE_MAP = {
    0: "Drive through",
    1: "Stop Go",
    2: "Grid penalty",
    3: "Penalty reminder",
    4: "Time penalty",
    5: "Warning",
    6: "Disqualified",
    7: "Removed from formation lap",
    8: "Parked too long timer",
    9: "Tyre regulations",
    10: "This lap invalidated",
    11: "This and next lap invalidated",
    12: "This lap invalidated without reason",
    13: "This and next lap invalidated without reason",
    14: "This and previous lap invalidated",
    15: "This and previous lap invalidated without reason",
    16: "Retired",
    17: "Black flag timer",
}
_INFRINGEMENT_TYPE_MAP = {
    0: "Blocking by slow driving",
    1: "Blocking by wrong way driving",
    2: "Reversing off the start line",
    3: "Big collision",
    4: "Small collision",
    5: "Collision failed to hand back position",
    6: "Collision failed to hand back multiple positions",
    7: "Corner cutting gained time",
    8: "Corner cutting overtake",
    9: "Corner cutting multiple overtakes",
    10: "Crossed pit exit lane",
    11: "Ignoring blue flags",
    12: "Ignoring yellow flags",
    13: "Ignoring drive through",
    14: "Too many drive throughs",
    15: "Drive through reminder",
    16: "Stop go reminder",
    17: "Parked too long",
    18: "Ignoring tyre regulations",
    19: "Too many penalties",
    20: "Multiple warnings",
    21: "Approaching disqualification",
    22: "Tyre regulations select single",
    23: "Tyre regulations select multiple",
    24: "Lap invalidated corner cutting",
    25: "Lap invalidated running wide",
    26: "Corner cutting ran wide gained time minor",
    27: "Corner cutting ran wide gained time significant",
    28: "Corner cutting ran wide gained time extreme",
    29: "Lap invalidated wall riding",
    30: "Lap invalidated flashback used",
    31: "Lap invalidated reset to track",
    32: "Blocking the pitlane",
    33: "Jump start",
    34: "Safety car to car collision",
    35: "Safety car illegal overtake",
    36: "Safety car exceeding allowed pace",
    37: "Virtual safety car exceeding allowed pace",
    38: "Formation lap below allowed speed",
    39: "Formation lap parking",
    40: "Retired mechanical failure",
    41: "Retired terminally damaged",
    42: "Safety car falling too far back",
    43: "Black flag timer",
    44: "Unserved stop go penalty",
    45: "Unserved drive through penalty",
    46: "Engine component change",
    47: "Gearbox change",
    48: "Parc Ferme change",
    49: "League grid penalty",
    50: "Retry penalty",
    51: "Illegal time gain",
    52: "Mandatory pitstop",
    53: "Attribute assigned",
}
_TRACK_ID_MAP = {
    0: "Melbourne",
    1: "Paul Ricard",
    2: "Shanghai",
    3: "Sakhir",
    4: "Catalunya",
    5: "Monaco",
    6: "Montreal",
    7: "Silverstone",
    8: "Hockenheim",
    9: "Hungaroring",
    10: "Spa",
    11: "Monza",
    12: "Singapore",
    13: "Suzuka",
    14: "Abu Dhabi",
    15: "Texas",
    16: "Brazil",
    17: "Austria",
    18: "Sochi",
    19: "Mexico",
    20: "Baku",
    21: "Sakhir Short",
    22: "Silverstone Short",
    23: "Texas Short",
    24: "Suzuka Short",
    25: "Hanoi",
    26: "Zandvoort",
    27: "Imola",
    28: "Portimao",
    29: "Jeddah",
    30: "Miami",
    31: "Las Vegas",
    32: "Losail",
    39: "Silverstone Reverse",
    40: "Austria Reverse",
    41: "Zandvoort Reverse",
    42: "Madrid",
}


def _infer_array_stride(
    payload_len: int,
    header_len: int,
    trailer_len: int,
    min_stride: int,
    expected_stride: int | tuple[int, ...] | None = None,
) -> tuple[int, int]:
    """Infer (num_cars, stride) supporting both 22-car and 24-car F1 25/26 packets.

    Prefers an exact stride match across (22, 24) before falling back to any divisor
    >= min_stride so 24-slot car-status packets (24 * 55 = 1320 B) are never
    misclassified as 22 slots of stride 60.
    """
    body = payload_len - header_len - trailer_len
    if body <= 0:
        return (0, 0)

    if expected_stride is None:
        exact_strides: tuple[int, ...] = (min_stride,)
    elif isinstance(expected_stride, int):
        exact_strides = (expected_stride,)
    else:
        exact_strides = tuple(expected_stride)

    for target_stride in exact_strides:
        for num_cars in (22, 24):
            if body == num_cars * target_stride:
                return (num_cars, target_stride)

    for num_cars in (22, 24):
        if body % num_cars == 0:
            stride = body // num_cars
            if stride >= min_stride:
                return (num_cars, stride)
    return (0, 0)


class _F125UDPProtocol(asyncio.DatagramProtocol):
    def __init__(self, listener: F125UDPListener):
        self._listener = listener

    def datagram_received(self, data: bytes, addr: tuple[str, int]) -> None:
        try:
            self._listener._handle_packet(data)
        except Exception as exc:
            self._listener._log_parse_error("UDP datagram_received error", exc)


def is_time_trial_session(session_type: str) -> bool:
    """True when the active F1 25 session is Time Trial (ID 18)."""
    low = (session_type or "").strip().lower().replace("_", " ").replace("-", " ")
    return low in ("time trial", "timetrial", "tt", "18") or "time trial" in low


def is_parc_ferme_session(session_type: str) -> bool:
    """True during Qualifying / Sprint Shootout / Race (in-car adjustments only)."""
    low = (session_type or "").strip().lower()
    if not low or low == "unknown" or is_time_trial_session(low):
        return False
    if any(tok in low for tok in ("practice", "short p")) or low in ("p1", "p2", "p3"):
        return False
    return any(tok in low for tok in ("quali", "q1", "q2", "q3", "short q", "osq", "shootout", "race", "sprint"))


def is_practice_or_quali_session(session_type: str) -> bool:
    """True for Practice, Qualifying, Sprint Shootout, or Time Trial (use best-lap deltas, not track gaps)."""
    low = (session_type or "").strip().lower()
    if not low or low == "unknown":
        return False
    return "race" not in low


class F125UDPListener:
    """Smart per-packet throttled F1 25 UDP receiver (20 Hz Lap/Telemetry, 2 Hz others, 0 Hz Event).

    Feeds 20-zone MicroSectorTracker, tracks all 22/24 cars for real Practice/Quali best-lap deltas,
    and works standalone on port 20777 or forwarded port 20778.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 20778, throttle_sec: float = 0.5):
        self.host = host
        self.port = port
        self.throttle_sec = throttle_sec
        self._high_rate_throttle_sec = 0.05  # ~20 Hz for Packet 2 (Lap) & Packet 6 (Telemetry)
        self._transport: asyncio.DatagramTransport | None = None
        self._last_pkt_ts: dict[int, float] = {}
        self.last_rx_time: float = 0.0
        self._rx_window_start: float = 0.0
        self._rx_window_count: int = 0
        self.rx_hz: float = 0.0
        self._session_uid: int = 0
        self._player_idx: int = 0
        self.state: dict[str, Any] = {
            "session": {},
            "lap": {},
            "tyres": {},
            "fuel": {},
            "ers": {},
            "damage": {},
            "weather": {},
            "setup": {},
            "events": {},
        }
        # All 22/24 cars tracked by index (Participants + LapData + CarStatus)
        self._cars: dict[int, dict[str, Any]] = {}
        # 20-Zone Micro-Sector & Corner Engine
        self.micro_sectors = MicroSectorTracker()
        self._completed_laps: deque[dict[str, Any]] = deque(maxlen=6)
        self._race_events: deque[dict[str, Any]] = deque(maxlen=32)
        self._rival_penalties: deque[dict[str, Any]] = deque(maxlen=16)
        self._retirements: deque[dict[str, Any]] = deque(maxlen=16)
        self._penalties_served: deque[dict[str, Any]] = deque(maxlen=16)

        # Player lap tracking state for clean lap-completion detection
        self._player_lap_distance: float = -1.0
        self._player_lap_num: int = 0
        self._player_prev_s1_ms: int = 0
        self._player_prev_s2_ms: int = 0
        self._player_prev_invalid: bool = False
        self._player_pit_this_lap: bool = False
        self._player_was_out_lap: bool = False
        self._player_flashback_this_lap: bool = False
        self._player_driver_status: int = 0
        self._player_pit_status: int = 0

        # Live Packet 6 + Packet 13 (Motion Ex) state for 20 Hz per-wheel slip attribution
        self._latest_speed_kph: float = 0.0
        self._latest_throttle: float = 0.0
        self._latest_brake: float = 0.0
        self._latest_steer: float = 0.0
        self._latest_wheel_slip: tuple[float, float, float, float] | None = None
        self._latest_wheel_slip_ts: float = 0.0
        self._latest_wheel_slip_zone: int = -1
        self._slip_events_ring: deque[dict[str, Any]] = deque(maxlen=40)

        # Tiny read-only ring buffer (~30s at 2 Hz) for live controls calibration diagnostics
        self._controls_ring: deque[dict[str, float]] = deque(maxlen=60)
        self._last_controls_ring_ts: float = 0.0
        self._red_flag_active: bool = False
        self._yellow_flag_sectors: tuple[int, ...] = ()
        self._marshal_blue_flag: bool = False
        self._status_blue_flag: bool = False
        self._paused: bool = False
        self._session_ended: bool = False
        self._race_event_seq: int = 0
        self._last_lifecycle_event: str | None = None
        self._last_err_log_ts: float = 0.0

    def _log_parse_error(self, context: str, exc: BaseException) -> None:
        """Rate-limited traceback logging to engineer_errors.log (never prints bare errors to stdout)."""
        now = time.monotonic()
        if (now - self._last_err_log_ts) >= 5.0:
            self._last_err_log_ts = now
            _ERR_LOGGER.error("%s: %s", context, exc, exc_info=True)

    async def start(self) -> None:
        if self._transport is not None:
            return
        loop = asyncio.get_running_loop()
        self._transport, _ = await loop.create_datagram_endpoint(
            lambda: _F125UDPProtocol(self),
            local_addr=(self.host, self.port),
        )

    def stop(self) -> None:
        if self._transport is not None:
            self._transport.close()
            self._transport = None

    @property
    def is_receiving(self) -> bool:
        return self.last_rx_time > 0 and (time.monotonic() - self.last_rx_time) < 10.0

    def _handle_packet(self, data: bytes) -> None:
        if len(data) < _HEADER_STRUCT.size:
            return
        (
            packet_format,
            _game_year,
            _major,
            _minor,
            _pkt_ver,
            packet_id,
            _session_uid,
            _session_time,
            _frame_id,
            _overall_frame_id,
            player_idx,
            _secondary_idx,
        ) = _HEADER_STRUCT.unpack_from(data, 0)

        now = time.monotonic()
        self.last_rx_time = now
        self._player_idx = player_idx

        # Lightweight ~1s rolling packet rate counter (~0.001 ms)
        if self._rx_window_start <= 0.0:
            self._rx_window_start = now
        self._rx_window_count += 1
        win_dt = now - self._rx_window_start
        if win_dt >= 1.0:
            self.rx_hz = self._rx_window_count / win_dt
            self._rx_window_count = 0
            self._rx_window_start = now

        # Reset per-session car standings cleanly when F1 25 starts a new session UID
        if _session_uid and self._session_uid and _session_uid != self._session_uid:
            self._cars.clear()
            self._player_lap_num = 0
            self._player_lap_distance = -1.0
            self._player_pit_this_lap = False
            self._player_was_out_lap = False
            self._player_flashback_this_lap = False
            self._session_ended = False
            self._latest_wheel_slip = None
            self._slip_events_ring.clear()
            self._completed_laps.clear()
            self._race_events.clear()
            self._rival_penalties.clear()
            self._retirements.clear()
            self._penalties_served.clear()
            self.state["events"] = {}
            self._yellow_flag_sectors = ()
            self._marshal_blue_flag = False
            self._status_blue_flag = False
            self.micro_sectors.configure_session(
                self.micro_sectors.track,
                self.micro_sectors.track_length_m,
                self.micro_sectors.session_type,
                session_uid=_session_uid,
            )
        if _session_uid:
            self._session_uid = _session_uid

        # Smart per-packet throttling: Event immediate, Lap/Telemetry/MotionEx ~20 Hz, others ~2 Hz
        if packet_id != 3:
            min_interval = self._high_rate_throttle_sec if packet_id in (2, 6, 13) else self.throttle_sec
            last = self._last_pkt_ts.get(packet_id, 0.0)
            if (now - last) < min_interval:
                return
            self._last_pkt_ts[packet_id] = now

        try:
            if packet_id == 1:
                self._parse_session(data, packet_format)
            elif packet_id == 2:
                self._parse_lap(data, player_idx)
            elif packet_id == 3:
                self._parse_event(data)
            elif packet_id == 4:
                self._parse_participants(data)
            elif packet_id == 5:
                self._parse_setup(data, player_idx)
            elif packet_id == 6:
                self._parse_telemetry(data, player_idx, now)
            elif packet_id == 7:
                self._parse_status(data, player_idx)
            elif packet_id == 10:
                self._parse_damage(data, player_idx)
            elif packet_id == 13:
                self._parse_motion_ex(data, now)
        except struct.error:
            return
        except Exception as exc:
            self._log_parse_error(f"UDP packet {packet_id} parse error", exc)
            return

    def _parse_session(self, data: bytes, packet_format: int) -> None:
        if len(data) < 156:
            return
        (
            weather_id,
            track_temp,
            air_temp,
            total_laps,
            track_len,
            session_type,
            track_id,
            _formula,
            time_left,
            _duration,
            pit_limit,
            game_paused,
            _spectating,
            _spectated_idx,
            _sli,
            _num_zones,
        ) = _SESSION_PREFIX.unpack_from(data, 29)

        self._paused = bool(game_paused)
        # MarshalZone[21] * 5 bytes = 105 bytes -> offset 153
        sc_status = data[153]
        num_samples = data[155]
        if sc_status == 0 and self._red_flag_active and not game_paused:
            self._red_flag_active = False

        forecast: list[dict[str, Any]] = []
        incoming_rain_pct = 0
        incoming_rain_min: int | None = None
        sample_offset = 156
        for i in range(min(num_samples, 12)):
            pos = sample_offset + i * _WEATHER_SAMPLE.size
            if pos + _WEATHER_SAMPLE.size > len(data):
                break
            s_type, t_offset, w_id, t_temp, _t_chg, a_temp, _a_chg, rain_pct = _WEATHER_SAMPLE.unpack_from(data, pos)
            if s_type == session_type or session_type == 0:
                forecast.append(
                    {
                        "in_min": t_offset,
                        "weather": _WEATHER_MAP.get(w_id, str(w_id)),
                        "rain_pct": rain_pct,
                        "track_c": t_temp,
                    }
                )
                if t_offset <= 15 and rain_pct > incoming_rain_pct:
                    incoming_rain_pct = rain_pct
                    incoming_rain_min = t_offset

        # Pit stop window & lead-player speed units (64 samples on F1 24/25 -> offset 156 + 512 = 668)
        pit_info: dict[str, Any] = {}
        samples_cap = 64 if packet_format >= 2024 else 56
        after_weather = 156 + samples_cap * 8
        pit_offset = after_weather + 14
        if len(data) >= pit_offset + 3:
            ideal_lap, latest_lap, rejoin_pos = struct.unpack_from("<BBB", data, pit_offset)
            if ideal_lap > 0 or latest_lap > 0:
                pit_info = {
                    "ideal_lap": ideal_lap,
                    "latest_lap": latest_lap,
                    "rejoin_pos": rejoin_pos,
                }

        # Lead player speed units: after_weather + 33 (offset 701 on F1 24/25, 637 on F1 23)
        # 0 = MPH, 1 = KPH; defaults to KPH if packet is shorter or value is unrecognized
        speed_unit = "KPH"
        speed_units_offset = after_weather + 33
        if len(data) > speed_units_offset:
            raw_speed_unit = data[speed_units_offset]
            if raw_speed_unit == 0:
                speed_unit = "MPH"
            elif raw_speed_unit == 1:
                speed_unit = "KPH"

        # Sector boundary fractions (prefer exact F1 24/25 sector start distances if valid)
        s2_frac = 0.33
        s3_frac = 0.67
        if packet_format >= 2024 and len(data) >= after_weather + 85 and track_len > 0:
            s2_dist, s3_dist = struct.unpack_from("<ff", data, after_weather + 77)
            if (
                math.isfinite(s2_dist)
                and math.isfinite(s3_dist)
                and 0.0 < s2_dist < s3_dist < float(track_len)
            ):
                s2_frac = s2_dist / float(track_len)
                s3_frac = s3_dist / float(track_len)

        # Parse MarshalZone[21] (offsets 48..153, 5 bytes each: <fb)
        num_zones = min(max(int(_num_zones), 0), 21)
        yellow_sectors_set: set[int] = set()
        marshal_blue = False
        for i in range(num_zones):
            z_pos = 48 + i * _MARSHAL_ZONE_STRUCT.size
            if z_pos + _MARSHAL_ZONE_STRUCT.size > len(data):
                break
            zone_start, zone_flag = _MARSHAL_ZONE_STRUCT.unpack_from(data, z_pos)
            if not math.isfinite(zone_start):
                continue
            if zone_flag == 3:
                if zone_start < s2_frac:
                    yellow_sectors_set.add(1)
                elif zone_start < s3_frac:
                    yellow_sectors_set.add(2)
                else:
                    yellow_sectors_set.add(3)
            elif zone_flag == 2:
                marshal_blue = True
        self._yellow_flag_sectors = tuple(sorted(yellow_sectors_set))
        self._marshal_blue_flag = marshal_blue
        blue_flag = bool(self._marshal_blue_flag or self._status_blue_flag)

        track_name = _TRACK_ID_MAP.get(track_id, "")
        sess_type_name = _SESSION_MAP.get(session_type, str(session_type))
        formula_id = int(_formula)
        formula_name = _FORMULA_MAP.get(formula_id, f"Unknown ({formula_id})")
        is_f2 = formula_id == 2
        self.micro_sectors.configure_session(
            track_name,
            float(track_len or 5000),
            sess_type_name,
            session_uid=self._session_uid,
        )

        self.state["session"] = {
            "type": sess_type_name,
            "formula": formula_name,
            "has_ers": not is_f2,
            "session_ended": self._session_ended,
            "total_laps": total_laps,
            "time_left_s": time_left,
            "track": track_name,
            "track_id": track_id,
            "track_len_m": track_len,
            "pit_limit_kph": pit_limit,
            "speed_unit": speed_unit,
            "safety_car": _SC_MAP.get(sc_status, "NONE"),
            "red_flag": self._red_flag_active,
            "yellow_flag_sectors": self._yellow_flag_sectors,
            "blue_flag": blue_flag,
            "paused": self._paused,
            **({"pit_window": pit_info} if pit_info else {}),
        }
        self.state["weather"] = {
            "current": _WEATHER_MAP.get(weather_id, str(weather_id)),
            "track_c": track_temp,
            "air_c": air_temp,
            "incoming_rain_pct": incoming_rain_pct,
            "incoming_rain_min": incoming_rain_min,
            "forecast": forecast[:5],
        }

    def _parse_event(self, data: bytes) -> None:
        if len(data) < 33:
            return
        code = data[29:33].decode("ascii", errors="ignore")
        now = time.monotonic()
        if code == "RDFL":
            self._red_flag_active = True
            self.state["session"]["red_flag"] = True
        elif code in ("SSTA", "LGOT"):
            self._session_ended = False
            self._race_event_seq += 1
            self._last_lifecycle_event = code
            self._red_flag_active = False
            self._player_flashback_this_lap = False
            self._race_events.clear()
            self._rival_penalties.clear()
            self._retirements.clear()
            self._penalties_served.clear()
            self.state["events"] = {}
            self._yellow_flag_sectors = ()
            self._marshal_blue_flag = False
            self._status_blue_flag = False
            self.state["session"]["red_flag"] = False
            self.state["session"]["yellow_flag_sectors"] = ()
            self.state["session"]["blue_flag"] = False
            self.state["session"]["session_ended"] = False
            self.state["session"]["last_lifecycle_event"] = code
        elif code in ("CHQF", "SEND"):
            self._session_ended = True
            self._race_event_seq += 1
            self._last_lifecycle_event = code
            self.state["session"]["session_ended"] = True
            self.state["session"]["last_lifecycle_event"] = code
            if code == "SEND":
                self._red_flag_active = False
                self._player_flashback_this_lap = False
                self.state["session"]["red_flag"] = False
        elif code == "FLBK":
            # Flashback rewind: taint active lap/zone so PB & corner deltas are never corrupted,
            # and clear stale SC/VSC/Red Flag (next 2 Hz Packet 1 Session re-asserts if still active)
            self._player_flashback_this_lap = True
            self.micro_sectors.mark_flashback()
            self.state["lap"]["flashback_used"] = True
            self.state["session"]["safety_car"] = "NONE"
            self._red_flag_active = False
            self._yellow_flag_sectors = ()
            self._marshal_blue_flag = False
            self._status_blue_flag = False
            self.state["session"]["red_flag"] = False
            self.state["session"]["yellow_flag_sectors"] = ()
            self.state["session"]["blue_flag"] = False
        elif code == "DRSE":
            rec = {"code": "DRSE", "ts": now}
            self.state.setdefault("events", {})["drs_enabled"] = True
            self._race_events.append(rec)
        elif code == "DRSD":
            if len(data) < 34:
                return
            reason_id = int(data[33])
            reason = _DRSD_REASON_MAP.get(reason_id, f"Unknown ({reason_id})")
            rec = {"code": "DRSD", "reason_id": reason_id, "reason": reason, "ts": now}
            self.state.setdefault("events", {})["drs_enabled"] = False
            self.state["events"]["drs_disabled_reason"] = reason
            self._race_events.append(rec)
        elif code == "PENA":
            if len(data) < 40:
                return
            (
                penalty_type,
                infringement_type,
                vehicle_idx,
                other_vehicle_idx,
                penalty_time,
                lap_num,
                places_gained,
            ) = _PENA_STRUCT.unpack_from(data, 33)
            v_idx = int(vehicle_idx)
            p_type = int(penalty_type)
            i_type = int(infringement_type)
            time_s = int(penalty_time) if int(penalty_time) < 255 else None
            is_player = v_idx == self._player_idx
            car = self._cars.get(v_idx, {})
            driver_name = str(car.get("name") or ("Player" if is_player else f"Car#{v_idx}"))
            rec = {
                "code": "PENA",
                "penalty_type": p_type,
                "penalty_label": _PENALTY_TYPE_MAP.get(p_type, f"Penalty ({p_type})"),
                "infringement_type": i_type,
                "infringement_label": _INFRINGEMENT_TYPE_MAP.get(i_type, f"Infringement ({i_type})"),
                "vehicle_idx": v_idx,
                "other_vehicle_idx": int(other_vehicle_idx),
                "time_s": time_s,
                "lap_num": int(lap_num),
                "places_gained": int(places_gained),
                "is_player": is_player,
                "driver": driver_name,
                "ts": now,
            }
            if is_player:
                self.state.setdefault("events", {})["last_player_penalty"] = rec
                self._race_events.append(rec)
            else:
                self._rival_penalties.append(rec)
                self.state.setdefault("events", {})["rival_penalties"] = list(self._rival_penalties)
                rival_car = self._cars.setdefault(v_idx, {})
                rival_car["last_penalty"] = rec
                if p_type == 4 and time_s:
                    rival_car["penalty_time_s"] = int(rival_car.get("penalty_time_s") or 0) + time_s
        elif code == "RTMT":
            if len(data) < 34:
                return
            v_idx = int(data[33])
            car = self._cars.setdefault(v_idx, {})
            car["retired"] = True
            driver_name = str(car.get("name") or f"Car#{v_idx}")
            player_pos = int(
                self.state.get("lap", {}).get("pos")
                or self._cars.get(self._player_idx, {}).get("pos")
                or 0
            )
            rival_pos = int(car.get("pos") or 0)
            ahead_of_player = (
                v_idx != self._player_idx
                and player_pos > 0
                and rival_pos > 0
                and rival_pos < player_pos
            )
            rec = {
                "code": "RTMT",
                "vehicle_idx": v_idx,
                "driver": driver_name,
                "rival_pos": rival_pos or None,
                "player_pos": player_pos or None,
                "ahead_of_player": ahead_of_player,
                "ts": now,
            }
            self._retirements.append(rec)
            self.state.setdefault("events", {})["retirements"] = list(self._retirements)
            self._race_events.append(rec)
        elif code == "TMPT":
            if len(data) < 34:
                return
            v_idx = int(data[33])
            if v_idx == self._player_idx:
                return
            player_team = self._cars.get(self._player_idx, {}).get("team_id")
            car = self._cars.get(v_idx, {})
            car_team = car.get("team_id")
            if player_team is not None and car_team is not None and car_team != player_team:
                return
            rec = {
                "code": "TMPT",
                "vehicle_idx": v_idx,
                "driver": str(car.get("name") or ""),
                "is_teammate": True,
                "ts": now,
            }
            self.state.setdefault("events", {})["teammate_pit"] = rec
            self._race_events.append(rec)
        elif code == "FTLP":
            if len(data) < 38:
                return
            v_idx_raw, lap_time = _FTLP_STRUCT.unpack_from(data, 33)
            if not (math.isfinite(lap_time) and lap_time > 0.0):
                return
            v_idx = int(v_idx_raw)
            is_player = v_idx == self._player_idx
            car = self._cars.get(v_idx, {})
            driver_name = str(car.get("name") or ("You" if is_player else f"Car#{v_idx}"))
            lap_time_ms = int(round(float(lap_time) * 1000.0))
            rec = {
                "code": "FTLP",
                "vehicle_idx": v_idx,
                "is_player": is_player,
                "driver": driver_name,
                "lap_time_s": round(float(lap_time), 3),
                "lap_time_str": format_lap_time_ms(lap_time_ms),
                "ts": now,
            }
            self.state.setdefault("events", {})["fastest_lap"] = rec
            self._race_events.append(rec)
        elif code == "DTSV":
            if len(data) < 34:
                return
            v_idx = int(data[33])
            is_player = v_idx == self._player_idx
            car = self._cars.get(v_idx, {})
            rec = {
                "code": "DTSV",
                "vehicle_idx": v_idx,
                "is_player": is_player,
                "driver": str(car.get("name") or ("Player" if is_player else f"Car#{v_idx}")),
                "ts": now,
            }
            self._penalties_served.append(rec)
            self.state.setdefault("events", {})["penalties_served"] = list(self._penalties_served)
            if is_player:
                self._race_events.append(rec)
        elif code == "SGSV":
            if len(data) < 34:
                return
            if len(data) >= 38:
                v_idx_raw, raw_stop = _SGSV_STRUCT.unpack_from(data, 33)
                v_idx = int(v_idx_raw)
                stop_time_s = round(float(raw_stop), 2) if (math.isfinite(raw_stop) and raw_stop > 0.0) else None
            else:
                v_idx = int(data[33])
                stop_time_s = None
            is_player = v_idx == self._player_idx
            car = self._cars.get(v_idx, {})
            rec = {
                "code": "SGSV",
                "vehicle_idx": v_idx,
                "is_player": is_player,
                "driver": str(car.get("name") or ("Player" if is_player else f"Car#{v_idx}")),
                "stop_time_s": stop_time_s,
                "ts": now,
            }
            self._penalties_served.append(rec)
            self.state.setdefault("events", {})["penalties_served"] = list(self._penalties_served)
            if is_player:
                self._race_events.append(rec)

    def pop_race_events(self) -> list[dict[str, Any]]:
        """Drain and return queued structured Packet 3 racecraft events in FIFO order."""
        if not self._race_events:
            return []
        events = list(self._race_events)
        self._race_events.clear()
        return events

    def _parse_motion_ex(self, data: bytes, now: float) -> None:
        """Parse F1 25 Packet 13 (Motion Ex, 273 bytes, player-only) at ~20 Hz for wheelSlipRatio[4]."""
        if len(data) < _MOTION_EX_MIN_LEN:
            return
        unpacked = _MOTION_EX_SLIP_STRUCT.unpack_from(data, _MOTION_EX_SLIP_OFFSET)
        if len(unpacked) != 4:
            return
        rl, rr, fl, fr = unpacked
        slip = (float(rl), float(rr), float(fl), float(fr))
        if not all(math.isfinite(x) for x in slip):
            return

        self._latest_wheel_slip = slip
        self._latest_wheel_slip_ts = now
        if self._player_lap_distance >= 0.0:
            frac = max(0.0, min(0.9999, self._player_lap_distance / max(self.micro_sectors.track_length_m, 500.0)))
            self._latest_wheel_slip_zone = min(19, int(frac * 20))
        self.state["tyres"]["wheel_slip_ratio"] = {
            "RL": round(slip[0], 3),
            "RR": round(slip[1], 3),
            "FL": round(slip[2], 3),
            "FR": round(slip[3], 3),
        }

        if not self._paused and self._player_lap_distance >= 0.0:
            self.micro_sectors.ingest_wheel_slip(
                timestamp=now,
                lap_distance_m=self._player_lap_distance,
                slip_ratios=slip,
                throttle=self._latest_throttle,
                brake=self._latest_brake,
                speed_kph=self._latest_speed_kph,
            )

        # Record discrete per-wheel slip events for controls health diagnostics
        if self._latest_brake >= 0.30 and self._latest_speed_kph >= 35.0:
            min_idx = min(range(4), key=lambda i: slip[i])
            if slip[min_idx] <= LOCKUP_SLIP_THRESHOLD:
                self._slip_events_ring.append(
                    {"kind": "lockup", "wheel": WHEEL_ORDER[min_idx], "slip": round(slip[min_idx], 2), "ts": now}
                )
        if self._latest_throttle >= 0.45 and self._latest_speed_kph >= 25.0:
            max_idx = max(range(4), key=lambda i: slip[i])
            if slip[max_idx] >= WHEELSPIN_SLIP_THRESHOLD:
                self._slip_events_ring.append(
                    {"kind": "wheelspin", "wheel": WHEEL_ORDER[max_idx], "slip": round(slip[max_idx], 2), "ts": now}
                )

    def _parse_participants(self, data: bytes) -> None:
        """Parse Packet 4 (Participants) for driver names and AI flags across all 22/24 cars."""
        if len(data) < 30 + _PARTICIPANT_PREFIX.size:
            return
        num_active = data[29]
        num_cars, stride = _infer_array_stride(
            len(data), 30, 0, _PARTICIPANT_PREFIX.size, expected_stride=(57, 56)
        )
        if not num_cars:
            return
        limit = min(num_cars, num_active if num_active > 0 else num_cars)
        for idx in range(limit):
            offset = 30 + idx * stride
            if offset + _PARTICIPANT_PREFIX.size > len(data):
                break
            ai_ctrl, _drv_id, _net_id, _team_id, _my_team, race_num, _nat, raw_name = _PARTICIPANT_PREFIX.unpack_from(
                data, offset
            )
            name = raw_name.split(b"\x00", 1)[0].decode("utf-8", errors="ignore").strip()
            car = self._cars.setdefault(idx, {})
            if name:
                car["name"] = name
            car["ai"] = bool(ai_ctrl)
            car["team_id"] = int(_team_id)
            car["race_num"] = race_num

    def _parse_lap(self, data: bytes, player_idx: int) -> None:
        num_cars, stride = _infer_array_stride(
            len(data), 29, 2, _LAP_PREFIX.size, expected_stride=(57, 53)
        )
        if not num_cars or player_idx >= num_cars:
            return

        # Track ALL 22/24 cars for accurate Practice/Quali best-lap deltas & Race gaps
        player_vals: tuple[Any, ...] | None = None
        for idx in range(num_cars):
            c_vals = _LAP_PREFIX.unpack_from(data, 29 + idx * stride)
            if idx == player_idx:
                player_vals = c_vals
            c_last_ms = int(c_vals[0])
            c_s1_ms = int(c_vals[3]) * 60_000 + int(c_vals[2])
            c_s2_ms = int(c_vals[5]) * 60_000 + int(c_vals[4])
            c_pos = int(c_vals[13])
            c_lap = int(c_vals[14])
            c_pit = int(c_vals[15])
            c_invalid = bool(c_vals[18])
            c_drv_status = int(c_vals[25])
            c_res_status = int(c_vals[26])

            car = self._cars.setdefault(idx, {})
            prev_lap = int(car.get("lap") or 0)
            prev_invalid = bool(car.get("prev_invalid", False))
            if c_last_ms > 20_000:
                prev_best = int(car.get("best_lap_ms") or 0)
                # Update car's session best valid lap
                if (c_lap > prev_lap and not prev_invalid) or prev_best == 0:
                    if prev_best == 0 or c_last_ms < prev_best:
                        car["best_lap_ms"] = c_last_ms
            car.update(
                {
                    "idx": idx,
                    "is_player": idx == player_idx,
                    "pos": c_pos,
                    "lap": c_lap,
                    "last_lap_ms": c_last_ms,
                    "s1_ms": c_s1_ms,
                    "s2_ms": c_s2_ms,
                    "gap_ahead_s": round(c_vals[7] * 60.0 + c_vals[6] / 1000.0, 2),
                    "gap_leader_s": round(c_vals[9] * 60.0 + c_vals[8] / 1000.0, 2),
                    "pit_status": c_pit,
                    "driver_status": c_drv_status,
                    "result_status": c_res_status,
                    "prev_invalid": c_invalid,
                }
            )

        if player_vals is None:
            return

        (
            last_lap_ms,
            curr_lap_ms,
            s1_ms_part,
            s1_min,
            s2_ms_part,
            s2_min,
            df_ms,
            df_min,
            dl_ms,
            dl_min,
            lap_dist,
            _tot_dist,
            sc_delta,
            pos,
            lap_num,
            pit_status,
            num_pits,
            sector,
            lap_invalid,
            penalties,
            warnings,
            _cc_warn,
            _dt_pens,
            _sg_pens,
            _grid_pos,
            driver_status,
            result_status,
        ) = player_vals

        s1_total_ms = int(s1_min) * 60_000 + int(s1_ms_part)
        s2_total_ms = int(s2_min) * 60_000 + int(s2_ms_part)

        # Detect player lap completion -> finalize 20-zone MicroSectorTracker diff
        if self._player_lap_num > 0 and lap_num > self._player_lap_num:
            completed_res = self.micro_sectors.complete_lap(
                completed_lap_num=self._player_lap_num,
                lap_time_ms=int(last_lap_ms),
                s1_ms=self._player_prev_s1_ms,
                s2_ms=self._player_prev_s2_ms,
                valid=not self._player_prev_invalid,
                was_pit_lap=self._player_pit_this_lap or self._player_was_out_lap,
                flashback_used=self._player_flashback_this_lap,
                compound=str(self.state.get("tyres", {}).get("compound") or ""),
                setup_snapshot=dict(self.state.get("setup") or {}),
            )
            if completed_res is not None:
                completed_res["pos"] = int(pos)
                completed_res["driver_status"] = int(driver_status)
                self._completed_laps.append(completed_res)
            self._player_pit_this_lap = False
            self._player_was_out_lap = False
            self._player_flashback_this_lap = False
            self._player_prev_s1_ms = 0
            self._player_prev_s2_ms = 0

        self._player_lap_num = int(lap_num)
        self._player_lap_distance = float(lap_dist)
        self._player_driver_status = int(driver_status)
        self._player_pit_status = int(pit_status)
        if s1_total_ms > 0:
            self._player_prev_s1_ms = s1_total_ms
        if s2_total_ms > 0:
            self._player_prev_s2_ms = s2_total_ms
        self._player_prev_invalid = bool(lap_invalid)
        if pit_status > 0 or driver_status in (0, 2):  # pitting / in garage / in-lap
            self._player_pit_this_lap = True
        if driver_status == 3:  # out-lap
            self._player_was_out_lap = True

        gap_ahead_s = round(df_min * 60.0 + df_ms / 1000.0, 2)
        gap_leader_s = round(dl_min * 60.0 + dl_ms / 1000.0, 2)

        # Find car immediately behind (position == pos + 1) to get gap behind
        gap_behind_s: float | None = None
        if pos > 0:
            for idx, car in self._cars.items():
                if idx != player_idx and car.get("pos") == pos + 1:
                    gap_behind_s = car.get("gap_ahead_s")
                    break

        self.state["lap"] = {
            "pos": pos,
            "lap": lap_num,
            "sector": sector + 1,
            "lap_distance_m": round(float(lap_dist), 1),
            "last_lap_s": round(last_lap_ms / 1000.0, 3) if last_lap_ms else 0.0,
            "current_lap_s": round(curr_lap_ms / 1000.0, 3) if curr_lap_ms else 0.0,
            "s1_s": round(s1_total_ms / 1000.0, 3) if s1_total_ms else None,
            "s2_s": round(s2_total_ms / 1000.0, 3) if s2_total_ms else None,
            "gap_ahead_s": gap_ahead_s,
            "gap_behind_s": gap_behind_s,
            "gap_leader_s": gap_leader_s,
            "pit_status": pit_status,
            "pit_stops": num_pits,
            "driver_status": driver_status,
            "result_status": result_status,
            "penalties_s": penalties,
            "warnings": warnings,
            "invalid": bool(lap_invalid),
            "sc_delta_s": round(sc_delta, 2) if sc_delta else 0.0,
        }

    def _parse_setup(self, data: bytes, player_idx: int) -> None:
        num_cars, stride = _infer_array_stride(
            len(data), 29, 4, _SETUP_STRUCT_49.size, expected_stride=(50, 49)
        )
        if not num_cars or player_idx >= num_cars:
            return
        offset = 29 + player_idx * stride
        if stride >= _SETUP_STRUCT_50.size:
            (
                f_wing,
                r_wing,
                on_diff,
                off_diff,
                f_camber,
                r_camber,
                f_toe,
                r_toe,
                f_susp,
                r_susp,
                f_arb,
                r_arb,
                f_height,
                r_height,
                brk_press,
                brk_bias,
                eng_brk,
                rl_psi,
                rr_psi,
                fl_psi,
                fr_psi,
                ballast,
                fuel_load,
            ) = _SETUP_STRUCT_50.unpack_from(data, offset)
        else:
            (
                f_wing,
                r_wing,
                on_diff,
                off_diff,
                f_camber,
                r_camber,
                f_toe,
                r_toe,
                f_susp,
                r_susp,
                f_arb,
                r_arb,
                f_height,
                r_height,
                brk_press,
                brk_bias,
                rl_psi,
                rr_psi,
                fl_psi,
                fr_psi,
                ballast,
                fuel_load,
            ) = _SETUP_STRUCT_49.unpack_from(data, offset)
            eng_brk = None

        next_fw_offset = 29 + num_cars * stride
        next_fw = (
            round(struct.unpack_from("<f", data, next_fw_offset)[0], 1)
            if len(data) >= next_fw_offset + 4
            else None
        )

        setup: dict[str, Any] = {
            "front_wing": f_wing,
            "rear_wing": r_wing,
            "on_throttle_diff_pct": on_diff,
            "off_throttle_diff_pct": off_diff,
            "front_camber": round(f_camber, 2),
            "rear_camber": round(r_camber, 2),
            "front_toe": round(f_toe, 2),
            "rear_toe": round(r_toe, 2),
            "front_suspension": f_susp,
            "rear_suspension": r_susp,
            "front_arb": f_arb,
            "rear_arb": r_arb,
            "front_ride_height": f_height,
            "rear_ride_height": r_height,
            "brake_pressure_pct": brk_press,
            "brake_bias_pct": brk_bias,
            "tyre_pressure_psi": {
                "FL": round(fl_psi, 2),
                "FR": round(fr_psi, 2),
                "RL": round(rl_psi, 2),
                "RR": round(rr_psi, 2),
            },
            "ballast": ballast,
            "fuel_load_kg": round(fuel_load, 2),
        }
        if eng_brk is not None:
            setup["engine_braking_pct"] = eng_brk
        if next_fw is not None and next_fw > 0:
            setup["next_pit_front_wing"] = next_fw
        self.state["setup"] = setup

    def _parse_telemetry(self, data: bytes, player_idx: int, now: float) -> None:
        num_cars, stride = _infer_array_stride(
            len(data), 29, 3, _TELEMETRY_PREFIX.size, expected_stride=60
        )
        if not num_cars or player_idx >= num_cars:
            return
        vals = _TELEMETRY_PREFIX.unpack_from(data, 29 + player_idx * stride)
        speed = vals[0]
        throttle = float(vals[1])
        steer = float(vals[2])
        brake = float(vals[3])
        gear = int(vals[5])
        drs = bool(vals[7])
        rev_pct = int(vals[8])
        brakes_c = tuple(int(x) for x in vals[10:14])
        surf_c = tuple(int(x) for x in vals[14:18])
        inner_c = tuple(int(x) for x in vals[18:22])

        self._latest_speed_kph = float(speed)
        self._latest_throttle = throttle
        self._latest_brake = brake
        self._latest_steer = steer

        cur_zone = (
            min(19, int(max(0.0, min(0.9999, self._player_lap_distance / max(self.micro_sectors.track_length_m, 500.0))) * 20))
            if self._player_lap_distance >= 0.0
            else -1
        )
        recent_slip = (
            self._latest_wheel_slip
            if (
                self._latest_wheel_slip is not None
                and (now - self._latest_wheel_slip_ts) <= 0.15
                and (self._latest_wheel_slip_zone == -1 or self._latest_wheel_slip_zone == cur_zone)
            )
            else None
        )

        # Feed 20-zone MicroSectorTracker at full ~20 Hz resolution
        if self._player_lap_distance >= 0.0 and not self._paused:
            self.micro_sectors.ingest_sample(
                timestamp=now,
                lap_num=self._player_lap_num,
                lap_distance_m=self._player_lap_distance,
                speed_kph=float(speed),
                throttle=throttle,
                brake=brake,
                gear=gear,
                surf_temps=surf_c,  # type: ignore[arg-type]
                brake_temps=brakes_c,  # type: ignore[arg-type]
                wheel_slip_ratios=recent_slip,
            )

        # Sample controls ring at ~2 Hz so 60 samples still cover ~30s of driving
        if (now - self._last_controls_ring_ts) >= 0.5:
            self._last_controls_ring_ts = now
            self._controls_ring.append(
                {
                    "speed": float(speed),
                    "throttle": throttle,
                    "brake": brake,
                    "steer": steer,
                    "gear": float(gear),
                    "rev_pct": float(rev_pct),
                    "front_surf_max": float(max(surf_c[2], surf_c[3])),
                    "rear_surf_max": float(max(surf_c[0], surf_c[1])),
                }
            )

        self.state["tyres"].update(
            {
                "surface_c": {"RL": surf_c[0], "RR": surf_c[1], "FL": surf_c[2], "FR": surf_c[3]},
                "inner_c": {"RL": inner_c[0], "RR": inner_c[1], "FL": inner_c[2], "FR": inner_c[3]},
                "brakes_c": {"RL": brakes_c[0], "RR": brakes_c[1], "FL": brakes_c[2], "FR": brakes_c[3]},
            }
        )
        self.state["lap"]["speed_kph"] = speed
        self.state["lap"]["drs_open"] = drs

    def get_controls_health(self) -> dict[str, Any]:
        """Read-only calibration & driving control health analysis from recent telemetry."""
        samples = list(self._controls_ring)
        if len(samples) < 5:
            return {
                "samples": len(samples),
                "status": "insufficient_samples",
                "note": "Need a few seconds of active driving telemetry to inspect throttle, brake, and steering.",
            }

        moving = [s for s in samples if s["speed"] >= 30.0] or samples
        max_throttle = max(s["throttle"] for s in moving) * 100.0
        high_thr_samples = [s for s in moving if s["throttle"] >= 0.80]
        # Phantom brake drag: brake > 1% while clearly accelerating (> 50% throttle, not trail-braking)
        accel_samples = [s for s in moving if s["throttle"] >= 0.50]
        drag_samples = [s for s in accel_samples if s["brake"] > 0.01]
        max_drag_pct = (max((s["brake"] for s in drag_samples), default=0.0)) * 100.0
        drag_ratio = (len(drag_samples) / len(accel_samples)) if accel_samples else 0.0

        # Steering clipping: hitting >= 98% full lock frequently at medium/high speed (> 80 km/h)
        fast_samples = [s for s in moving if s["speed"] >= 80.0]
        clip_samples = [s for s in fast_samples if abs(s["steer"]) >= 0.98]
        clip_ratio = (len(clip_samples) / len(fast_samples)) if fast_samples else 0.0

        # Lockup / wheelspin thermal indicators
        heavy_brake_hot_front = any(
            s["brake"] >= 0.80 and s["front_surf_max"] >= 112.0 for s in moving
        )
        low_gear_wheelspin_risk = any(
            s["throttle"] >= 0.90 and 1 <= s["gear"] <= 3 and s["rear_surf_max"] >= 112.0
            for s in moving
        )

        issues: list[str] = []
        fixes: list[str] = []

        if high_thr_samples and max_throttle < 99.0:
            issues.append(f"Throttle peaking at {max_throttle:.1f}% (<99%).")
            fixes.append("Increase F1 25 Throttle Saturation by +3 to +5 (or recalibrate pedal/trigger max travel).")
        if drag_samples and (max_drag_pct >= 1.5 or drag_ratio >= 0.15):
            issues.append(f"Phantom brake drag detected ({max_drag_pct:.1f}% brake while on throttle).")
            fixes.append("Raise F1 25 Brake Deadzone to 2-4 to eliminate resting brake drag.")
        if clip_ratio >= 0.20:
            issues.append(f"Steering clipping at full lock on {clip_ratio * 100:.0f}% of fast samples.")
            fixes.append("Reduce Steering Saturation or add Steering Linearity (10-20) for smoother mid-corner control.")
        if heavy_brake_hot_front:
            issues.append("Front tyre surface spike (>112C) under heavy braking (lockup risk).")
            fixes.append("Move brake bias rearward 1-2% or ease peak brake pressure/linearity.")
        if low_gear_wheelspin_risk:
            issues.append("Rear tyre surface spike (>112C) under full throttle in gears 1-3 (wheelspin risk).")
            fixes.append("Lower on-throttle differential 5% or add +5 to +10 Throttle Linearity.")

        # Exact Packet 13 (Motion Ex) per-wheel lockup & wheelspin summary
        lockup_by_wheel: dict[str, int] = {}
        wheelspin_by_wheel: dict[str, int] = {}
        for ev in self._slip_events_ring:
            whl = str(ev.get("wheel") or "")
            if not whl:
                continue
            if ev.get("kind") == "lockup":
                lockup_by_wheel[whl] = lockup_by_wheel.get(whl, 0) + 1
            elif ev.get("kind") == "wheelspin":
                wheelspin_by_wheel[whl] = wheelspin_by_wheel.get(whl, 0) + 1

        if lockup_by_wheel:
            top_lock = max(lockup_by_wheel, key=lambda k: lockup_by_wheel[k])
            issues.append(f"Motion Ex detected {top_lock} lockups ({lockup_by_wheel[top_lock]} events).")
            fixes.append("Shift brake bias 1-2% away from locking axle or lower peak brake pressure.")
        if wheelspin_by_wheel:
            top_spin = max(wheelspin_by_wheel, key=lambda k: wheelspin_by_wheel[k])
            issues.append(f"Motion Ex detected {top_spin} wheelspin ({wheelspin_by_wheel[top_spin]} events).")
            fixes.append("Drop on-throttle diff 5% or smooth initial throttle pickup in gears 1-3.")

        # Optional read-only comparison of physical joystick axes (winmm.dll) vs F1 25 UDP CarTelemetry
        phys_vs_udp: dict[str, Any] | None = None
        phys_axes = read_physical_wheel_axes()
        if phys_axes:
            axes_norm = phys_axes.get("axes_norm") or {}
            x_axis = float(axes_norm.get("x", 0.5))
            phys_steer_est = round((x_axis - 0.5) * 2.0, 3)
            udp_steer = round(self._latest_steer, 3)
            steer_delta = round(abs(phys_steer_est - udp_steer), 3)
            phys_vs_udp = {
                "device": phys_axes.get("device"),
                "axes_norm": axes_norm,
                "udp_live": {
                    "throttle": round(self._latest_throttle, 3),
                    "brake": round(self._latest_brake, 3),
                    "steer": udp_steer,
                },
                "steer_axis_delta": steer_delta,
            }
            if steer_delta >= 0.18 and self._latest_speed_kph >= 30.0:
                issues.append(
                    f"Physical wheel X-axis ({phys_steer_est:+.2f}) diverges from F1 25 UDP steer ({udp_steer:+.2f})."
                )
                fixes.append("Check F1 25 Steering Deadzone/Saturation and ensure wheel rotation matches 360 deg.")

        out: dict[str, Any] = {
            "samples": len(samples),
            "status": "issues_detected" if issues else "healthy",
            "max_throttle_pct": round(max_throttle, 1),
            "phantom_brake_drag_pct": round(max_drag_pct, 2),
            "steering_clip_pct": round(clip_ratio * 100.0, 1),
            "issues": issues,
            "recommended_calibration_fixes": fixes,
        }
        if lockup_by_wheel or wheelspin_by_wheel:
            out["motion_ex_slip"] = {
                "lockups": lockup_by_wheel,
                "wheelspin": wheelspin_by_wheel,
            }
        if phys_vs_udp is not None:
            out["physical_vs_udp"] = phys_vs_udp
        return out

    def _parse_status(self, data: bytes, player_idx: int) -> None:
        num_cars, stride = _infer_array_stride(
            len(data), 29, 0, _STATUS_STRUCT.size, expected_stride=_STATUS_STRUCT.size
        )
        if not num_cars or player_idx >= num_cars:
            return

        # Record tyre compound for all rivals (for Race rivals summary)
        for idx in range(num_cars):
            c_vals = _STATUS_STRUCT.unpack_from(data, 29 + idx * stride)
            car = self._cars.setdefault(idx, {})
            car["compound"] = _VISUAL_TYRE_MAP.get(c_vals[14], str(c_vals[14]))
            car["actual_compound"] = _ACTUAL_TYRE_MAP.get(c_vals[13], str(c_vals[13]))
            car["tyre_age"] = int(c_vals[15])

        vals = _STATUS_STRUCT.unpack_from(data, 29 + player_idx * stride)
        (
            _tc,
            _abs,
            fuel_mix,
            brake_bias,
            _pit_lim,
            fuel_kg,
            _fuel_cap,
            fuel_rem_laps,
            _max_rpm,
            _idle_rpm,
            _max_gears,
            drs_allowed,
            _drs_dist,
            _actual_comp,
            visual_comp,
            tyre_age,
            fia_flag,
            _ice_p,
            _mguk_p,
            ers_j,
            ers_mode,
            _ers_hk,
            _ers_hh,
            ers_dep,
            net_paused,
        ) = vals

        if net_paused:
            self._paused = True

        self._status_blue_flag = int(fia_flag) == 2
        self.state["session"]["blue_flag"] = bool(self._marshal_blue_flag or self._status_blue_flag)

        self.state["fuel"] = {
            "kg": round(fuel_kg, 2),
            "margin_laps": round(fuel_rem_laps, 2),
            "mix": fuel_mix,
        }
        self.state["tyres"].update(
            {
                "compound": _VISUAL_TYRE_MAP.get(visual_comp, str(visual_comp)),
                "actual_compound": _ACTUAL_TYRE_MAP.get(_actual_comp, str(_actual_comp)),
                "age_laps": tyre_age,
            }
        )
        self.state["ers"] = {
            "battery_pct": round(min(100.0, max(0.0, (ers_j / 4_000_000.0) * 100.0)), 1),
            "mode": _ERS_MODE_MAP.get(ers_mode, str(ers_mode)),
            "deployed_mj": round(ers_dep / 1_000_000.0, 2),
            "brake_bias_pct": brake_bias,
            "drs_allowed": bool(drs_allowed),
            "fia_flag": fia_flag,
        }

    def _parse_damage(self, data: bytes, player_idx: int) -> None:
        num_cars, stride = _infer_array_stride(
            len(data), 29, 0, _DAMAGE_PREFIX_LEGACY.size, expected_stride=(46, 42)
        )
        if not num_cars or player_idx >= num_cars:
            return
        offset = 29 + player_idx * stride
        blisters: tuple[int, int, int, int] | None = None
        if stride >= 46:
            # F1 25 CarDamageData (46 bytes/car, 22 cars = 1041 B total): includes tyreBlisters[4] before wing damage
            vals = _DAMAGE_PREFIX.unpack_from(data, offset)
            if len(vals) < 26:
                return
            wear_rl, wear_rr, wear_fl, wear_fr = vals[0:4]
            blisters = (int(vals[12]), int(vals[13]), int(vals[14]), int(vals[15]))
            fl_wing, fr_wing, rear_wing, floor, diffuser, sidepod = vals[16:22]
            drs_fault, ers_fault, gearbox_dmg, engine_dmg = vals[22:26]
        else:
            # Legacy F1 24 CarDamageData (42 bytes/car, no tyreBlisters[4])
            vals = _DAMAGE_PREFIX_LEGACY.unpack_from(data, offset)
            if len(vals) < 22:
                return
            wear_rl, wear_rr, wear_fl, wear_fr = vals[0:4]
            fl_wing, fr_wing, rear_wing, floor, diffuser, sidepod = vals[12:18]
            drs_fault, ers_fault, gearbox_dmg, engine_dmg = vals[18:22]

        if all(math.isfinite(w) for w in (wear_rl, wear_rr, wear_fl, wear_fr)):
            wear_dict = {
                "RL": round(float(wear_rl), 1),
                "RR": round(float(wear_rr), 1),
                "FL": round(float(wear_fl), 1),
                "FR": round(float(wear_fr), 1),
            }
            self.state["tyres"]["wear_pct"] = wear_dict
        if blisters is not None:
            self.state["tyres"]["blisters_pct"] = {
                "RL": blisters[0],
                "RR": blisters[1],
                "FL": blisters[2],
                "FR": blisters[3],
            }
        self.state["damage"] = {
            "fl_wing_pct": fl_wing,
            "fr_wing_pct": fr_wing,
            "rear_wing_pct": rear_wing,
            "floor_pct": floor,
            "diffuser_pct": diffuser,
            "sidepod_pct": sidepod,
            "drs_fault": bool(drs_fault),
            "ers_fault": bool(ers_fault),
            "gearbox_pct": gearbox_dmg,
            "engine_pct": engine_dmg,
        }

    def get_rivals_summary(self) -> dict[str, Any]:
        """Return session-appropriate rival standings:
        - Practice / Qualifying: real best-lap-time deltas vs player (NEVER raw track gaps).
        - Race: live on-track gaps ahead/behind + rival last lap & compound.
        """
        sess_type = str(self.state.get("session", {}).get("type") or "Unknown")
        track = str(self.state.get("session", {}).get("track") or "Unknown")

        if is_time_trial_session(sess_type):
            pb_ms = self.micro_sectors.session_pb_ms
            return {
                "track": track,
                "session_type": "Time Trial",
                "mode": "time_trial_solo",
                "player_best_lap": format_lap_time_ms(pb_ms) if pb_ms > 0 else None,
                "note": "Time Trial is solo hotlapping — no grid positions or P1 callouts.",
                "standings": [],
            }

        active_cars = [
            c for c in self._cars.values()
            if c.get("pos", 0) > 0 and c.get("result_status", 2) in (2, 3)
        ]
        if not active_cars:
            return {"track": track, "session_type": sess_type, "standings": []}

        player_car = next((c for c in active_cars if c.get("is_player")), None)

        if is_practice_or_quali_session(sess_type):
            timed = [c for c in active_cars if int(c.get("best_lap_ms") or 0) > 20_000]
            timed.sort(key=lambda c: int(c["best_lap_ms"]))
            player_best = int(player_car.get("best_lap_ms") or 0) if player_car else 0
            leader_best = int(timed[0]["best_lap_ms"]) if timed else 0

            standings: list[dict[str, Any]] = []
            for rank, c in enumerate(timed[:10], start=1):
                b_ms = int(c["best_lap_ms"])
                entry: dict[str, Any] = {
                    "pos": rank,
                    "driver": c.get("name") or ("Player" if c.get("is_player") else f"Car#{c.get('idx')}"),
                    "best_lap": format_lap_time_ms(b_ms),
                    "compound": c.get("compound"),
                }
                if c.get("is_player"):
                    entry["is_player"] = True
                if player_best > 0 and not c.get("is_player"):
                    entry["delta_vs_player"] = format_delta_ms(b_ms - player_best)
                if leader_best > 0 and rank > 1:
                    entry["delta_to_p1"] = format_delta_ms(b_ms - leader_best)
                standings.append({k: v for k, v in entry.items() if v is not None})

            return {
                "track": track,
                "session_type": sess_type,
                "mode": "best_lap_deltas",
                "player_best_lap": format_lap_time_ms(player_best) if player_best else None,
                "p1_best_lap": format_lap_time_ms(leader_best) if leader_best else None,
                "standings": standings,
            }

        # Race mode: live on-track position gaps ahead/behind + rival last lap & compound
        active_cars.sort(key=lambda c: int(c.get("pos", 99)))
        p_pos = int(player_car.get("pos", 0)) if player_car else 0
        focused = [
            c for c in active_cars
            if c.get("pos") == 1 or (p_pos > 0 and abs(int(c.get("pos", 99)) - p_pos) <= 2)
        ][:7]
        standings = []
        for c in focused:
            last_ms = int(c.get("last_lap_ms") or 0)
            entry = {
                "pos": c.get("pos"),
                "driver": c.get("name") or ("Player" if c.get("is_player") else f"Car#{c.get('idx')}"),
                "is_player": True if c.get("is_player") else None,
                "gap_ahead_s": c.get("gap_ahead_s"),
                "gap_leader_s": c.get("gap_leader_s"),
                "last_lap": format_lap_time_ms(last_ms) if last_ms > 20_000 else None,
                "compound": c.get("compound"),
                "tyre_age": c.get("tyre_age"),
            }
            standings.append({k: v for k, v in entry.items() if v is not None})
        return {
            "track": track,
            "session_type": sess_type,
            "mode": "race_gaps",
            "player_pos": p_pos or None,
            "gap_ahead_s": self.state.get("lap", {}).get("gap_ahead_s"),
            "gap_behind_s": self.state.get("lap", {}).get("gap_behind_s"),
            "standings": standings,
        }

    def get_compact_state(self) -> str:
        if not self.is_receiving:
            return compact_json({"status": "no_udp_telemetry_received", "listen": f"{self.host}:{self.port}"})
        return compact_json(self.state)

    def get_race_state(self) -> RaceState | None:
        """Build a typed `RaceState` from live UDP state (`None` means unreported)."""
        if not self.is_receiving:
            return None
        sess = self.state.get("session", {})
        weather = self.state.get("weather", {})
        damage = self.state.get("damage", {})
        tyres = self.state.get("tyres", {})
        fuel = self.state.get("fuel", {})

        latest_ctrl = self._controls_ring[-1] if self._controls_ring else {}
        surf_map = tyres.get("surface_c") or {}
        brk_map = tyres.get("brakes_c") or {}
        peak_tyre_c = max((int(v) for v in surf_map.values() if isinstance(v, (int, float))), default=0) if surf_map else None
        peak_brk_c = max((int(v) for v in brk_map.values() if isinstance(v, (int, float))), default=0) if brk_map else None
        on_track = (self._player_driver_status in (1, 2, 3, 4)) and (
            self._player_pit_status == 0 or self._latest_speed_kph >= 10.0
        )
        sess_name = str(sess.get("type", ""))
        sc_enum = SafetyCar.from_value(sess.get("safety_car", "NONE")) or SafetyCar.NONE
        wear_raw = tyres.get("wear_pct")
        blisters_raw = tyres.get("blisters_pct")
        blisters_clean = (
            {str(k): int(v) for k, v in blisters_raw.items() if isinstance(v, (int, float))}
            if isinstance(blisters_raw, dict) and blisters_raw
            else None
        )
        dmg_obj = Damage(
            wing_fl=int(damage["fl_wing_pct"]) if "fl_wing_pct" in damage and damage["fl_wing_pct"] is not None else None,
            wing_fr=int(damage["fr_wing_pct"]) if "fr_wing_pct" in damage and damage["fr_wing_pct"] is not None else None,
            floor=int(damage["floor_pct"]) if "floor_pct" in damage and damage["floor_pct"] is not None else None,
            drs_fault=bool(damage.get("drs_fault", False)),
            ers_fault=bool(damage.get("ers_fault", False)),
            gearbox_pct=int(damage["gearbox_pct"]) if "gearbox_pct" in damage and damage["gearbox_pct"] is not None else None,
            engine_pct=int(damage["engine_pct"]) if "engine_pct" in damage and damage["engine_pct"] is not None else None,
            blisters_pct=blisters_clean,
        )
        return RaceState(
            session=Session.from_name(sess_name),
            session_name=sess_name,
            formula=str(sess.get("formula") or "Unknown"),
            has_ers=sess.get("has_ers") if isinstance(sess.get("has_ers"), bool) else None,
            track=str(sess.get("track", "")),
            speed_unit=str(sess.get("speed_unit") or "KPH"),
            session_ended=bool(sess.get("session_ended", self._session_ended)),
            active=True,
            paused=self._paused,
            safety_car=sc_enum,
            red_flag=bool(sess.get("red_flag", False)),
            yellow_flag_sectors=tuple(sess.get("yellow_flag_sectors") or ()),
            blue_flag=bool(sess.get("blue_flag", False)),
            weather=str(weather["current"]) if "current" in weather and weather["current"] else None,
            incoming_rain_pct=(
                int(weather["incoming_rain_pct"])
                if "incoming_rain_pct" in weather and weather["incoming_rain_pct"] is not None
                else None
            ),
            incoming_rain_min=weather.get("incoming_rain_min"),
            damage=dmg_obj,
            tyre_wear=dict(wear_raw) if isinstance(wear_raw, dict) and wear_raw else None,
            blisters_pct=dict(blisters_clean) if blisters_clean is not None else None,
            fuel_margin_laps=fuel.get("margin_laps"),
            peak_tyre_temp_c=peak_tyre_c,
            peak_brake_temp_c=peak_brk_c,
            brake=float(latest_ctrl.get("brake", self._latest_brake)),
            steer=float(latest_ctrl.get("steer", self._latest_steer)),
            on_track=on_track,
            driver_status=self._player_driver_status,
            speed_kph=self._latest_speed_kph,
            timestamp=self.last_rx_time,
        )

    def get_alert_snapshot(self) -> AlertSnapshot | None:
        rs = self.get_race_state()
        return rs.to_alert_snapshot() if rs is not None else None


# ---------------------------------------------------------------------------
# Unified Telemetry Bridge (MCP primary + UDP fallback)
# ---------------------------------------------------------------------------


class TelemetryBridge:
    """Coordinates Pits n' Giggles MCP (primary) with optional UDP 20778 fallback
    and maintains an instant (<1 ms) background race snapshot cache."""

    def __init__(
        self,
        mcp_url: str = "http://localhost:4770",
        udp_enabled: bool = True,
        udp_host: str = "127.0.0.1",
        udp_port: int = 20778,
        cache_interval_sec: float = 1.75,
        pb_store: Any = None,
        udp_conflict_fallback_port: int = 20778,
    ):
        self.mcp = PitsNGigglesMCPClient(mcp_url)
        self.udp = F125UDPListener(udp_host, udp_port) if udp_enabled else None
        self._udp_host = udp_host
        self._udp_configured_port = udp_port
        self._udp_conflict_fallback_port = udp_conflict_fallback_port
        self.udp_error: str | None = None
        self.udp_auto_switched_note: str | None = None
        self.pb_store = pb_store
        self.current_track: str = ""
        self.current_session_type: str = ""
        self._loaded_pb_track: str = ""
        self._last_brake: float = 0.0
        self._last_steer: float = 0.0

        # Background snapshot, rivals & 2-tier deterministic pit-wall models cache (<1 ms reads)
        self.race_models = PitWallModelEngine()
        self._cache_interval_sec = cache_interval_sec
        self._cached_snapshot: dict[str, Any] = {}
        self._cached_snapshot_json: str = ""
        self._cached_models: dict[str, Any] = {}
        self._cached_models_json: str = ""
        self._cache_updated_at: float = 0.0
        self._cached_rivals_json: str = ""
        self._cached_rivals_at: float = 0.0
        self._player_index: int | None = None
        self._cache_task: asyncio.Task[Any] | None = None
        self._mcp_tool_names: set[str] = set()

    def is_telemetry_connected(self) -> bool:
        """True when MCP or UDP is actively delivering live F1 25 telemetry."""
        return bool(self.mcp.connected or (self.udp is not None and self.udp.is_receiving))

    def _current_formula(self) -> str:
        if self.udp is not None and self.udp.is_receiving:
            f = str(self.udp.state.get("session", {}).get("formula") or "").strip()
            if f:
                return f
        cached_f = str(self._cached_snapshot.get("formula") or "").strip()
        return cached_f or "Unknown"

    def telemetry_source_label(self) -> str:
        """Return honest live status pill label: 'MCP+UDP', 'UDP', 'MCP (No UDP)', or 'Waiting'."""
        mcp_live = self.mcp.connected
        udp_live = self.udp is not None and self.udp.is_receiving
        if mcp_live and udp_live:
            return "MCP+UDP"
        if udp_live:
            return "UDP"
        if mcp_live:
            return "MCP (No UDP)"
        return "Waiting"

    def telemetry_micro_sector_status(self) -> str:
        """Compact live micro-sector & UDP health line for the Pit-Wall status pill."""
        if self.udp is not None and self.udp.is_receiving:
            if self.udp.rx_hz >= 1.0:
                return f"Micro-Sectors: Ready ({self.udp.rx_hz:.0f} pkt/s)"
            return "Micro-Sectors: Ready"
        if self.udp_error:
            return "Micro-Sectors: Port Conflict"
        if self.udp is not None:
            return f"Micro-Sectors: Listening :{self.udp.port}"
        return "Micro-Sectors: Off"

    def is_cornering_or_braking(self) -> bool:
        """True when telemetry indicates heavy braking (>0.30) or cornering (|steer| > 0.35)."""
        if self.udp is not None and self.udp.is_receiving and self.udp._controls_ring:
            latest = self.udp._controls_ring[-1]
            self._last_brake = float(latest.get("brake", 0.0))
            self._last_steer = float(latest.get("steer", 0.0))
        return self._last_brake > 0.30 or abs(self._last_steer) > 0.35

    async def _bind_udp_with_fallback(self, *, mcp_ok: bool) -> None:
        """Bind UDP listener; auto-fallback from 20777 -> 20778 when Pits n' Giggles owns 20777."""
        if self.udp is None:
            return
        orig_host = self.udp.host
        orig_port = self.udp.port
        try:
            await self.udp.start()
            self.udp_error = None
            return
        except OSError as exc:
            # Auto-retry on fallback port (20778) when Pits n' Giggles MCP is active and owns 20777
            can_auto_switch = (
                mcp_ok
                and self._udp_conflict_fallback_port > 0
                and orig_port != self._udp_conflict_fallback_port
                and (orig_port == 20777 or self._udp_conflict_fallback_port != 20778)
            )
            if can_auto_switch:
                retry_udp = F125UDPListener(orig_host, self._udp_conflict_fallback_port)
                try:
                    await retry_udp.start()
                    self.udp = retry_udp
                    self.udp_error = None
                    self.udp_auto_switched_note = (
                        f"[Telemetry] Port {orig_port} is owned by Pits n' Giggles — auto-switched UDP listener "
                        f"to {retry_udp.host}:{retry_udp.port} (MCP+UDP active)."
                    )
                    print(self.udp_auto_switched_note)
                    return
                except OSError as retry_exc:
                    self.udp = None
                    self.udp_error = (
                        f"UDP bind failed on {orig_host}:{orig_port} ({exc}) and fallback "
                        f"{orig_host}:{self._udp_conflict_fallback_port} ({retry_exc}). "
                        "Close duplicate UDP listeners or verify Pits n' Giggles UDP forwarding."
                    )
                    print(f"[Telemetry][WARN] {self.udp_error}")
                    return

            self.udp = None
            self.udp_error = (
                f"UDP bind failed on {orig_host}:{orig_port} ({exc}). "
                "If Pits n' Giggles owns port 20777, switch Telemetry Mode to 'Pits n' Giggles 20778'."
            )
            print(f"[Telemetry][WARN] {self.udp_error}")

    async def start(self) -> tuple[bool, list[dict[str, Any]], str | None]:
        """Connect MCP first, start UDP listener (with 20777->20778 conflict fallback), and warm cache."""
        mcp_ok = False
        mcp_err: str | None = None
        tools: list[dict[str, Any]] = []

        try:
            tools = await self.mcp.initialize()
            self._mcp_tool_names = {str(t.get("name") or "") for t in tools}
            mcp_ok = True
        except Exception as exc:
            mcp_err = str(exc)

        await self._bind_udp_with_fallback(mcp_ok=mcp_ok)

        # Warm the cache immediately so the very first voice call hits RAM in <1 ms
        await self._refresh_player_snapshot()
        self._cache_task = asyncio.create_task(self._snapshot_cache_loop(), name="telemetry_cache")
        return mcp_ok, tools, mcp_err

    async def close(self) -> None:
        if self._cache_task is not None:
            self._cache_task.cancel()
            try:
                await self._cache_task
            except asyncio.CancelledError:
                pass
            self._cache_task = None
        await self.mcp.aclose()
        if self.udp is not None:
            self.udp.stop()

    async def _snapshot_cache_loop(self) -> None:
        """Low-overhead async background refresh (~1.75s) for sub-millisecond voice reads."""
        while True:
            await asyncio.sleep(self._cache_interval_sec)
            try:
                await self._refresh_player_snapshot()
            except asyncio.CancelledError:
                raise
            except Exception:
                pass

    async def _mcp_call_parsed(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float = 2.5,
    ) -> Any:
        if not self.mcp.connected or name not in self._mcp_tool_names:
            return None
        try:
            raw = await asyncio.wait_for(self.mcp.call_tool(name, arguments or {}), timeout=timeout)
        except (asyncio.TimeoutError, Exception):
            return None
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and "error" in parsed:
                return None
            return parsed
        except Exception:
            return raw if raw else None

    async def _refresh_player_snapshot(self) -> dict[str, Any]:
        """Concurrently refresh the unified compact player race snapshot from MCP + UDP."""
        mcp_data: dict[str, Any] = {}
        if self.mcp.connected:
            core_calls: list[tuple[str, dict[str, Any]]] = []
            for tname in (
                "get_session_info",
                "get_player_driver_info",
                "get_player_tyre_wear",
                "get_player_fuel_info",
            ):
                if tname in self._mcp_tool_names:
                    core_calls.append((tname, {}))
            if self._player_index is not None and "get_car_damage" in self._mcp_tool_names:
                core_calls.append(("get_car_damage", {"driver_index": self._player_index}))

            if core_calls:
                results = await asyncio.gather(
                    *(self._mcp_call_parsed(n, a) for n, a in core_calls),
                    return_exceptions=True,
                )
                for (n, _), res in zip(core_calls, results):
                    if res is not None and not isinstance(res, BaseException):
                        mcp_data[n] = res

            # Extract player index if discovered so damage/events calls work automatically
            p_info = mcp_data.get("get_player_driver_info")
            if isinstance(p_info, dict):
                for idx_key in ("index", "driver_index", "player_index", "car_index"):
                    val = p_info.get(idx_key)
                    if isinstance(val, int):
                        self._player_index = val
                        break

        udp_live = self.udp is not None and self.udp.is_receiving
        udp_state = self.udp.state if udp_live and self.udp is not None else {}

        # Merge into one clean, compact race snapshot dict
        snap_alert = _extract_snapshot_from_dict(mcp_data) if mcp_data else AlertSnapshot()
        udp_sess = udp_state.get("session") or {}
        udp_lap = udp_state.get("lap") or {}
        udp_tyres = udp_state.get("tyres") or {}
        udp_fuel = udp_state.get("fuel") or {}
        udp_ers = udp_state.get("ers") or {}
        udp_dmg = udp_state.get("damage") or {}
        udp_weather = udp_state.get("weather") or {}

        track = snap_alert.track or str(udp_sess.get("track") or "") or self.current_track
        session_type = snap_alert.session_type or str(udp_sess.get("type") or "") or self.current_session_type
        if track:
            self.current_track = track
            self._sync_track_pb(track)
        if session_type:
            self.current_session_type = session_type

        source_parts: list[str] = []
        if mcp_data:
            source_parts.append("MCP")
        if udp_live:
            source_parts.append("UDP")

        last_lap_summary = self.udp.micro_sectors.compact_last_lap_summary() if self.udp is not None else None
        is_tt = is_time_trial_session(session_type)
        is_pq = is_practice_or_quali_session(session_type)
        is_race = bool(session_type) and (not is_pq) and (not is_tt)
        raw_total_laps = int(udp_sess.get("total_laps") or 0)
        raw_curr_lap = int(udp_lap.get("lap") or 0)
        snap_total_laps = raw_total_laps if (is_race and raw_total_laps > 0) else None
        snap_laps_remaining = (
            max(0, raw_total_laps - raw_curr_lap) if (snap_total_laps is not None and raw_curr_lap > 0) else snap_total_laps
        )

        # Evaluate 2-tier composable deterministic pit-wall models (10 models, <0.05% CPU)
        udp_uid = self.udp._session_uid if self.udp is not None else 0
        rivals_list = (
            (self.udp.get_rivals_summary().get("standings") or [])
            if (udp_live and self.udp is not None and is_race and self.udp._cars)
            else []
        )
        eff_tyres = udp_tyres or (mcp_data.get("get_player_tyre_wear") if isinstance(mcp_data.get("get_player_tyre_wear"), dict) else {})
        eff_fuel = udp_fuel or (mcp_data.get("get_player_fuel_info") if isinstance(mcp_data.get("get_player_fuel_info"), dict) else {})
        eff_damage = udp_dmg or (mcp_data.get("get_car_damage") if isinstance(mcp_data.get("get_car_damage"), dict) else {})
        eff_weather = udp_weather or ({"current": snap_alert.weather} if snap_alert.weather else {})
        telemetry_connected = bool(source_parts)
        raw_formula = str(udp_sess.get("formula") or "").strip()
        mcp_rs = parse_mcp_payload(mcp_data) if mcp_data else None
        if not raw_formula and mcp_rs is not None and mcp_rs.formula.lower() != "unknown":
            raw_formula = mcp_rs.formula
        sess_formula = raw_formula or "Unknown"
        if isinstance(udp_sess.get("has_ers"), bool):
            sess_has_ers: bool | None = udp_sess["has_ers"]
        elif mcp_rs is not None and isinstance(mcp_rs.has_ers, bool):
            sess_has_ers = mcp_rs.has_ers
        else:
            sess_has_ers = None
        model_eval = self.race_models.evaluate(
            track=track,
            session_type="Time Trial" if is_tt else session_type,
            session_uid=udp_uid,
            formula=sess_formula,
            has_ers=sess_has_ers,
            lap=raw_curr_lap,
            total_laps=snap_total_laps,
            laps_remaining=snap_laps_remaining,
            position=None if is_tt else udp_lap.get("pos"),
            safety_car=str(udp_sess.get("safety_car") or snap_alert.safety_car or "NONE"),
            pit_window=udp_sess.get("pit_window") if isinstance(udp_sess.get("pit_window"), dict) else None,
            tyres=eff_tyres,
            fuel=eff_fuel,
            ers=udp_ers,
            damage=eff_damage,
            weather=eff_weather,
            gap_ahead_s=None if (is_pq or is_tt) else udp_lap.get("gap_ahead_s"),
            gap_behind_s=None if (is_pq or is_tt) else udp_lap.get("gap_behind_s"),
            rivals_standings=rivals_list,
            last_lap_analysis=(self.udp.micro_sectors.last_lap_analysis if self.udp is not None else {}),
            current_lap_last_zone=(self.udp.micro_sectors.get_current_lap_last_zone() if self.udp is not None else None),
        )
        models_payload: dict[str, Any] = {
            "scope": "models",
            "telemetry_connected": telemetry_connected,
            **model_eval,
        }
        if not telemetry_connected:
            models_payload["formula"] = "Unknown"
            models_payload["has_ers"] = None
            models_payload["note"] = PRE_TELEMETRY_HONESTY_NOTE
        self._cached_models = model_eval
        self._cached_models_json = compact_json(models_payload, max_chars=4000)

        snapshot: dict[str, Any] = {
            "source": "+".join(source_parts) if source_parts else "waiting",
            "telemetry_connected": telemetry_connected,
            "track": track or "Unknown",
            "session_type": "Time Trial" if is_tt else (session_type or "Unknown"),
            "formula": sess_formula,
            "has_ers": sess_has_ers,
            "session_ended": bool(udp_sess.get("session_ended", False)),
            "lap": udp_lap.get("lap"),
            "total_laps": snap_total_laps,
            "laps_remaining": snap_laps_remaining,
            # Suppress P1 / grid position in solo Time Trial
            "position": None if is_tt else udp_lap.get("pos"),
            # Never expose raw on-track time gaps in Practice/Qualifying/Time Trial
            "gap_ahead": None if (is_pq or is_tt) else udp_lap.get("gap_ahead_s"),
            "gap_behind": None if (is_pq or is_tt) else udp_lap.get("gap_behind_s"),
            "tyres": udp_tyres or mcp_data.get("get_player_tyre_wear"),
            "fuel": udp_fuel or mcp_data.get("get_player_fuel_info"),
            "ers_pct": udp_ers.get("battery_pct") if sess_has_ers is not False else None,
            "damage": udp_dmg or mcp_data.get("get_car_damage"),
            "weather": udp_weather or ({"current": snap_alert.weather} if snap_alert.weather else None),
            "safety_car": udp_sess.get("safety_car") or snap_alert.safety_car,
            "red_flag": bool(udp_sess.get("red_flag") or snap_alert.red_flag),
            "yellow_flag_sectors": list(udp_sess.get("yellow_flag_sectors") or ()),
            "blue_flag": bool(udp_sess.get("blue_flag") or snap_alert.blue_flag),
            "speed_unit": str(udp_sess.get("speed_unit") or "KPH"),
            "pit_rejoin": udp_sess.get("pit_window"),
            "last_lap_summary": last_lap_summary,
            "pit_wall_brief": model_eval.get("brief"),
        }
        if not telemetry_connected:
            snapshot["note"] = PRE_TELEMETRY_HONESTY_NOTE
        if is_tt:
            snapshot["time_trial"] = True

        # Fill missing rich fields from MCP responses without bloating tokens
        if mcp_data.get("get_session_info"):
            snapshot["mcp_session"] = mcp_data["get_session_info"]
        if mcp_data.get("get_player_driver_info"):
            snapshot["mcp_player"] = mcp_data["get_player_driver_info"]
        if mcp_data.get("get_player_tyre_wear") and udp_tyres:
            snapshot["mcp_tyres"] = mcp_data["get_player_tyre_wear"]
        if mcp_data.get("get_player_fuel_info") and udp_fuel:
            snapshot["mcp_fuel"] = mcp_data["get_player_fuel_info"]

        self._cached_snapshot = snapshot
        self._cached_snapshot_json = compact_json(snapshot, max_chars=2400)
        self._cache_updated_at = time.monotonic()

        # Keep rivals cached in background too so voice calls never stall 6-10s
        await self._refresh_rivals_cache()
        return snapshot

    async def _refresh_rivals_cache(self) -> None:
        """Refresh compact rivals cache in background (UDP primary, short-timeout MCP fallback)."""
        if self.udp is not None and self.udp.is_receiving and (self.udp._cars or is_time_trial_session(self.get_current_session_type())):
            rivals_udp = self.udp.get_rivals_summary()
            if rivals_udp.get("standings") or rivals_udp.get("mode") == "time_trial_solo":
                self._cached_rivals_json = compact_json({"scope": "rivals", **rivals_udp}, max_chars=2400)
                self._cached_rivals_at = time.monotonic()
                return

        if not self.mcp.connected:
            return

        # Avoid hammering MCP if cache is still fresh
        if self._cached_rivals_json and (time.monotonic() - self._cached_rivals_at) < 3.5:
            return

        out: dict[str, Any] = {
            "scope": "rivals",
            "track": self.get_current_track() or "Unknown",
            "session_type": self.get_current_session_type() or "Unknown",
        }
        tasks: list[tuple[str, Any]] = []
        if "get_race_table" in self._mcp_tool_names:
            tasks.append(("race_table", self._mcp_call_parsed("get_race_table", timeout=2.5)))
        elif "get_drivers_list" in self._mcp_tool_names:
            tasks.append(("drivers", self._mcp_call_parsed("get_drivers_list", timeout=2.5)))
        if tasks:
            res_list = await asyncio.gather(*(coro for _, coro in tasks), return_exceptions=True)
            for (k, _), val in zip(tasks, res_list):
                if val is not None and not isinstance(val, BaseException):
                    out[k] = val
        if is_practice_or_quali_session(out["session_type"]):
            out["gap_rule"] = "Practice/Quali: compare best_lap times ONLY; ignore raw track-time gaps."
        self._cached_rivals_json = compact_json(out, max_chars=2400)
        self._cached_rivals_at = time.monotonic()

    def _sync_track_pb(self, track: str) -> None:
        if not track or track == self._loaded_pb_track:
            return
        self._loaded_pb_track = track
        if self.pb_store is not None and self.udp is not None:
            pb_rec = self.pb_store.get_track_pb(track)
            self.udp.micro_sectors.load_alltime_pb(pb_rec)

    def get_live_race_models(self) -> dict[str, Any]:
        """Instant (<0.1 ms, zero network I/O) deterministic PitWallModelEngine snapshot from live UDP state."""
        if self.udp is not None and self.udp.is_receiving:
            udp_state = self.udp.state
            udp_sess = udp_state.get("session") or {}
            udp_lap = udp_state.get("lap") or {}
            track = str(udp_sess.get("track") or "") or self.current_track
            session_type = str(udp_sess.get("type") or "") or self.current_session_type
            is_tt = is_time_trial_session(session_type)
            is_pq = is_practice_or_quali_session(session_type)
            is_race = bool(session_type) and (not is_pq) and (not is_tt)
            raw_total_laps = int(udp_sess.get("total_laps") or 0)
            raw_curr_lap = int(udp_lap.get("lap") or 0)
            snap_total_laps = raw_total_laps if (is_race and raw_total_laps > 0) else None
            snap_laps_remaining = (
                max(0, raw_total_laps - raw_curr_lap)
                if (snap_total_laps is not None and raw_curr_lap > 0)
                else snap_total_laps
            )
            rivals_list = (
                (self.udp.get_rivals_summary().get("standings") or [])
                if (is_race and self.udp._cars)
                else []
            )
            model_eval = self.race_models.evaluate(
                track=track,
                session_type="Time Trial" if is_tt else session_type,
                session_uid=self.udp._session_uid,
                formula=str(udp_sess.get("formula") or "Unknown"),
                has_ers=udp_sess.get("has_ers") if isinstance(udp_sess.get("has_ers"), bool) else None,
                lap=raw_curr_lap,
                total_laps=snap_total_laps,
                laps_remaining=snap_laps_remaining,
                position=None if is_tt else udp_lap.get("pos"),
                safety_car=str(udp_sess.get("safety_car") or "NONE"),
                pit_window=udp_sess.get("pit_window") if isinstance(udp_sess.get("pit_window"), dict) else None,
                tyres=udp_state.get("tyres") or {},
                fuel=udp_state.get("fuel") or {},
                ers=udp_state.get("ers") or {},
                damage=udp_state.get("damage") or {},
                weather=udp_state.get("weather") or {},
                gap_ahead_s=None if (is_pq or is_tt) else udp_lap.get("gap_ahead_s"),
                gap_behind_s=None if (is_pq or is_tt) else udp_lap.get("gap_behind_s"),
                rivals_standings=rivals_list,
                last_lap_analysis=self.udp.micro_sectors.last_lap_analysis,
                current_lap_last_zone=self.udp.micro_sectors.get_current_lap_last_zone(),
            )
            self._cached_models = model_eval
            self._cached_models_json = compact_json({"scope": "models", **model_eval}, max_chars=4000)
            return model_eval
        return self._cached_models or {}

    def pop_race_events(self) -> list[dict[str, Any]]:
        """Drain queued structured Packet 3 racecraft events from the UDP listener."""
        if self.udp is None:
            return []
        return self.udp.pop_race_events()

    def pop_completed_lap(self) -> dict[str, Any] | None:
        """Pop the latest completed valid timed lap event, persisting any new all-time PB."""
        if self.udp is None or not self.udp._completed_laps:
            return None
        ev = self.udp._completed_laps.popleft()
        analysis = ev.get("analysis") or {}
        track = str(analysis.get("track") or self.get_current_track())
        if track:
            self._sync_track_pb(track)

        # Persist all-time track PB atomically if faster
        if self.pb_store is not None and analysis.get("is_new_alltime_pb") and track and track != "Unknown":
            self.pb_store.update_if_faster(
                track=track,
                best_lap_ms=int(analysis.get("lap_time_ms") or 0),
                best_lap_str=str(analysis.get("lap_time_str") or ""),
                s1_ms=int(analysis.get("s1_ms") or 0),
                s2_ms=int(analysis.get("s2_ms") or 0),
                s3_ms=int(analysis.get("s3_ms") or 0),
                compound=str(analysis.get("compound") or ""),
                setup_snapshot=ev.get("setup_snapshot") or {},
                zones=ev.get("pb_zones_compact") or [],
            )

        rivals = self.udp.get_rivals_summary()
        ev["rivals"] = rivals
        ev["gap_behind_s"] = self.udp.state.get("lap", {}).get("gap_behind_s")
        ev["total_laps"] = int(self.udp.state.get("session", {}).get("total_laps") or 0)
        return ev

    async def get_race_snapshot(self, scope: str = "player") -> str:
        """Unified ultra-fast telemetry tool (`player` <1 ms cached, `rivals`, `events`, `lap_analysis`, or `models`)."""
        norm = (scope or "player").strip().lower()

        if norm in ("models", "strategy"):
            age = time.monotonic() - self._cache_updated_at
            if self._cached_models_json and age <= 4.0:
                return self._cached_models_json
            await self._refresh_player_snapshot()
            return self._cached_models_json or compact_json(
                {"scope": "models", **self.race_models.evaluate()}, max_chars=4000
            )

        if norm == "lap_analysis":
            track = self.get_current_track() or "Unknown"
            self._sync_track_pb(track)
            out: dict[str, Any] = {
                "scope": "lap_analysis",
                "track": track,
                "session_type": self.get_current_session_type() or "Unknown",
            }
            if self.udp is not None:
                out.update(self.udp.micro_sectors.get_lap_analysis())
            if self.pb_store is not None and track != "Unknown":
                out["alltime_pb"] = self.pb_store.get_compact_pb(track)
            return compact_json(out, max_chars=2400)

        if norm == "rivals":
            # 1. Instant primary: high-res UDP all-car tracker (<1 ms, real Practice/Quali best-lap deltas)
            if self.udp is not None and self.udp.is_receiving and (self.udp._cars or is_time_trial_session(self.get_current_session_type())):
                rivals_udp = self.udp.get_rivals_summary()
                if rivals_udp.get("standings") or rivals_udp.get("mode") == "time_trial_solo":
                    return compact_json({"scope": "rivals", **rivals_udp}, max_chars=2400)

            # 2. Fast background cache hit (<1 ms)
            if self._cached_rivals_json and (time.monotonic() - self._cached_rivals_at) <= 6.0:
                return self._cached_rivals_json

            # 3. Short-timeout (2.5s max) MCP fallback so voice turns never stall 6-10s
            out = {
                "scope": "rivals",
                "track": self.get_current_track() or "Unknown",
                "session_type": self.get_current_session_type() or "Unknown",
            }
            if self.mcp.connected:
                tasks: list[tuple[str, Any]] = []
                if "get_race_table" in self._mcp_tool_names:
                    tasks.append(("race_table", self._mcp_call_parsed("get_race_table", timeout=2.5)))
                if self._player_index is not None and "get_driver_lap_times" in self._mcp_tool_names:
                    tasks.append(
                        (
                            "player_laps",
                            self._mcp_call_parsed(
                                "get_driver_lap_times",
                                {"driver_index": self._player_index},
                                timeout=2.5,
                            ),
                        )
                    )
                if not tasks and "get_drivers_list" in self._mcp_tool_names:
                    tasks.append(("drivers", self._mcp_call_parsed("get_drivers_list", timeout=2.5)))
                if tasks:
                    try:
                        res_list = await asyncio.wait_for(
                            asyncio.gather(*(coro for _, coro in tasks), return_exceptions=True),
                            timeout=2.6,
                        )
                        for (k, _), val in zip(tasks, res_list):
                            if val is not None and not isinstance(val, BaseException):
                                out[k] = val
                    except asyncio.TimeoutError:
                        out["status"] = "rivals_timeout_2.5s"
                if is_practice_or_quali_session(out["session_type"]):
                    out["gap_rule"] = "Practice/Quali: compare best_lap times ONLY; ignore raw track-time gaps."
            encoded = compact_json(out, max_chars=2400)
            self._cached_rivals_json = encoded
            self._cached_rivals_at = time.monotonic()
            return encoded

        if norm == "events":
            out = {"scope": "events", "track": self.get_current_track() or "Unknown"}
            if self.mcp.connected and "get_session_events_for_driver" in self._mcp_tool_names:
                idx = self._player_index if self._player_index is not None else 0
                ev = await self._mcp_call_parsed(
                    "get_session_events_for_driver",
                    {"driver_index": idx},
                    timeout=2.5,
                )
                if ev is not None:
                    out["events"] = ev
            if self.udp is not None and self.udp.is_receiving:
                out["flags_and_penalties"] = {
                    "safety_car": self.udp.state.get("session", {}).get("safety_car"),
                    "red_flag": self.udp.state.get("session", {}).get("red_flag"),
                    "yellow_flag_sectors": self.udp.state.get("session", {}).get("yellow_flag_sectors"),
                    "blue_flag": self.udp.state.get("session", {}).get("blue_flag"),
                    "penalties_s": self.udp.state.get("lap", {}).get("penalties_s"),
                    "warnings": self.udp.state.get("lap", {}).get("warnings"),
                }
                if self.udp.state.get("events"):
                    out["udp_events"] = self.udp.state["events"]
            return compact_json(out, max_chars=2200)

        # Default scope="player": instant <1 ms in-memory cache hit!
        age = time.monotonic() - self._cache_updated_at
        if self._cached_snapshot_json and age <= 4.0:
            return self._cached_snapshot_json
        await self._refresh_player_snapshot()
        return self._cached_snapshot_json or compact_json({"source": "waiting", "status": "no_telemetry_yet"})

    def tool_definitions(self) -> list[dict[str, Any]]:
        """Return raw tool schemas to expose to Gemini Live."""
        tools = list(self.mcp.available_tools)
        if not self.mcp.connected and self.udp is not None:
            tools.append(
                {
                    "name": "get_live_race_state",
                    "description": (
                        "Read live F1 25 telemetry snapshot from UDP fallback: position, lap, "
                        "gaps ahead/behind, tyre compound/age/wear/temps, fuel margin, ERS, "
                        "weather forecast, safety car, pit window, and wing/floor damage."
                    ),
                    "inputSchema": {"type": "object", "properties": {}},
                }
            )
        return tools

    def get_current_track(self) -> str:
        """Return the most recently detected circuit name from MCP or UDP telemetry."""
        if self.udp is not None and self.udp.is_receiving:
            udp_track = str(self.udp.state.get("session", {}).get("track") or "")
            if udp_track:
                self.current_track = udp_track
        return self.current_track

    def get_current_session_type(self) -> str:
        if self.udp is not None and self.udp.is_receiving:
            udp_type = str(self.udp.state.get("session", {}).get("type") or "")
            if udp_type:
                self.current_session_type = udp_type
        return self.current_session_type

    def _update_track_from_text(self, text: str) -> None:
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                snap = _extract_snapshot_from_dict(parsed)
                if snap.track:
                    self.current_track = snap.track
                if snap.session_type:
                    self.current_session_type = snap.session_type
        except Exception:
            pass

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        if name == "get_live_race_state" and self.udp is not None:
            result = self.udp.get_compact_state()
            self.get_current_track()
            return result
        if self.mcp.connected:
            result = await self.mcp.call_tool(name, arguments)
            self._update_track_from_text(result)
            return result
        if self.udp is not None:
            result = self.udp.get_compact_state()
            self.get_current_track()
            return result
        return compact_json({"error": "No telemetry source connected (MCP offline and UDP disabled)."})

    async def _call_matching_mcp_tool(self, keywords: tuple[str, ...]) -> dict[str, Any] | None:
        """Best-effort call to a zero-required-arg MCP tool matching any keyword."""
        if not self.mcp.connected:
            return None
        for tool in self.mcp.available_tools:
            name = str(tool.get("name") or "")
            if not name:
                continue
            schema = tool.get("inputSchema") or {}
            if schema.get("required"):
                continue
            lname = name.lower()
            if any(kw in lname for kw in keywords):
                raw = await self.mcp.call_tool(name, {})
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict) and "error" not in parsed:
                        return {"mcp_tool": name, "data": parsed}
                except Exception:
                    return {"mcp_tool": name, "data": raw}
        return None

    def get_standalone_session_summary(self) -> dict[str, Any] | None:
        """Return compact standalone UDP session stats for End Session persistence."""
        if self.udp is not None:
            ms_sum = self.udp.micro_sectors.get_session_summary()
            if ms_sum and (ms_sum.get("lap_count", 0) > 0 or ms_sum.get("track") not in ("", "Unknown")):
                return ms_sum
        if self.current_track:
            return {
                "track": self.current_track,
                "session_type": self.current_session_type or "Session",
                "lap_count": 0,
                "best_lap_ms": 0,
                "best_lap_str": "",
                "top_corner_hotspot": "",
            }
        return None

    async def inspect_controls_health(self) -> str:
        """Read-only telemetry check for throttle/brake/steering calibration & traction issues."""
        report: dict[str, Any] = {"read_only": True}
        if self.udp is not None and self.udp.is_receiving:
            report["udp_controls"] = self.udp.get_controls_health()
        else:
            phys = read_physical_wheel_axes()
            if phys:
                report["physical_joystick"] = phys
        mcp_res = await self._call_matching_mcp_tool(("input", "control", "telemetry", "pedal", "car_telemetry"))
        if mcp_res:
            report["mcp_telemetry"] = mcp_res
        if "udp_controls" not in report and "mcp_telemetry" not in report:
            report["status"] = "no_live_controls_telemetry"
            report["hint"] = (
                "No live pedal/steering samples yet. Ensure F1 25 is on track with Pits n' Giggles MCP "
                "or UDP forwarding on 127.0.0.1:20778."
            )
        return compact_json(report)

    async def inspect_current_setup(self) -> str:
        """Read live CarSetupData from Pits n' Giggles MCP or UDP fallback."""
        mcp_res = await self._call_matching_mcp_tool(("setup", "car_setup"))
        if mcp_res:
            return compact_json(
                {
                    "source": "pits_n_giggles_mcp",
                    "track": self.get_current_track() or "Unknown",
                    **mcp_res,
                }
            )
        if self.udp is not None and self.udp.state.get("setup"):
            return compact_json(
                {
                    "source": "udp_car_setup",
                    "track": self.get_current_track() or "Unknown",
                    "setup": self.udp.state["setup"],
                }
            )
        connected = self.is_telemetry_connected()
        payload: dict[str, Any] = {
            "status": "setup_unavailable",
            "telemetry_connected": connected,
            "track": self.get_current_track() or "Unknown",
            "formula": self._current_formula(),
            "hint": (
                "No CarSetupData received yet. In Pits n' Giggles check Privacy -> process_car_setup=true "
                "and ensure F1 25 is in a session."
            ),
        }
        if not connected:
            payload["note"] = PRE_TELEMETRY_HONESTY_NOTE
        return compact_json(payload)

    async def save_recommended_setup(
        self,
        track: str,
        adjustments: str,
        setups_dir: Path,
    ) -> str:
        """Write a clean Before -> After garage setup sheet to `setups/<track>_recommended.txt`."""
        resolved_track = (track or "").strip() or self.get_current_track() or "General"
        safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", resolved_track).strip("_").lower() or "general"
        current_setup_raw = await self.inspect_current_setup()

        setups_dir.mkdir(parents=True, exist_ok=True)
        out_path = setups_dir / f"{safe_slug}_recommended.txt"

        try:
            current_obj = json.loads(current_setup_raw)
        except Exception:
            current_obj = {"raw": current_setup_raw}

        content = (
            f"============================================================\n"
            f"F1 25 RECOMMENDED GARAGE SETUP SHEET — {resolved_track}\n"
            f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"============================================================\n\n"
            f"[BEFORE — CURRENT TELEMETRY SETUP]\n"
            f"{json.dumps(current_obj, indent=2, ensure_ascii=False)}\n\n"
            f"[AFTER — RECOMMENDED ADJUSTMENTS]\n"
            f"{adjustments.strip()}\n"
        )

        fd, tmp_name = tempfile.mkstemp(prefix=".setup_", suffix=".tmp", dir=str(setups_dir))
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(content)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, out_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

        return compact_json(
            {
                "saved": True,
                "track": resolved_track,
                "file": f"setups/{out_path.name}",
            }
        )

    async def poll_race_state(self) -> RaceState | None:
        """Fetch the cheapest available typed `RaceState` (UDP primary, cache/MCP fallback)."""
        rs: RaceState | None = None
        if self.udp is not None and self.udp.is_receiving:
            rs = self.udp.get_race_state()
            if (
                rs is not None
                and self._cached_snapshot
                and self._cached_snapshot.get("source") != "waiting"
                and (time.monotonic() - self._cache_updated_at) <= 4.0
            ):
                rs = merge_race_states(rs, parse_mcp_payload(self._cached_snapshot))
        elif self._cached_snapshot and (time.monotonic() - self._cache_updated_at) <= 4.0:
            if self._cached_snapshot.get("source") != "waiting":
                rs = parse_mcp_payload(self._cached_snapshot)
        elif self.mcp.connected:
            rs = await self.mcp.poll_race_state()

        if rs is not None:
            if rs.track:
                self.current_track = rs.track
                self._sync_track_pb(rs.track)
            if rs.session_name:
                self.current_session_type = rs.session_name
            if rs.brake is not None:
                self._last_brake = rs.brake
            if rs.steer is not None:
                self._last_steer = rs.steer
        return rs

    async def poll_alert_snapshot(self) -> AlertSnapshot | None:
        """Fetch the cheapest available snapshot for proactive alerts (UDP or fresh cache preferred)."""
        rs = await self.poll_race_state()
        return rs.to_alert_snapshot() if rs is not None else None


# ---------------------------------------------------------------------------
# Fast Synthetic Practice Rival Delta Self-Test (used by `--test`)
# ---------------------------------------------------------------------------


def self_test_practice_rival_deltas() -> tuple[bool, str]:
    """Verify Practice rival standings output real best-lap deltas, NEVER raw 62s track gaps."""
    udp = F125UDPListener()
    udp.state["session"] = {"type": "P3", "track": "Melbourne", "track_len_m": 5278}
    # Simulate 3 cars where Verstappen is 62.0s away on track, yet only +3.410s slower on best lap
    udp._cars = {
        0: {
            "idx": 0,
            "name": "Driver",
            "is_player": True,
            "pos": 1,
            "best_lap_ms": 82_410,
            "gap_ahead_s": 0.0,
            "gap_leader_s": 0.0,
            "result_status": 2,
            "compound": "Soft",
        },
        1: {
            "idx": 1,
            "name": "VERSTAPPEN",
            "is_player": False,
            "pos": 2,
            "best_lap_ms": 85_820,
            "gap_ahead_s": 62.0,
            "gap_leader_s": 62.0,
            "result_status": 2,
            "compound": "Soft",
        },
        2: {
            "idx": 2,
            "name": "HAMILTON",
            "is_player": False,
            "pos": 3,
            "best_lap_ms": 86_105,
            "gap_ahead_s": 4.2,
            "gap_leader_s": 66.2,
            "result_status": 2,
            "compound": "Medium",
        },
    }
    summary = udp.get_rivals_summary()
    if summary.get("mode") != "best_lap_deltas":
        return False, f"Expected best_lap_deltas mode, got {summary}"
    standings = summary.get("standings") or []
    if len(standings) < 3:
        return False, f"Expected 3 cars in standings, got {standings}"
    ver = standings[1]
    ham = standings[2]
    if ver.get("delta_vs_player") != "+3.410s" or ham.get("delta_vs_player") != "+3.695s":
        return False, f"Wrong best-lap deltas: {standings}"
    if "62" in json.dumps(summary):
        return False, f"Raw 62s track gap leaked into Practice standings: {summary}"
    return True, (
        f"Practice deltas OK -> P1 {standings[0]['driver']} {standings[0]['best_lap']}, "
        f"P2 {ver['driver']} {ver['best_lap']} ({ver['delta_vs_player']}), "
        f"P3 {ham['driver']} {ham['best_lap']} ({ham['delta_vs_player']})"
    )
