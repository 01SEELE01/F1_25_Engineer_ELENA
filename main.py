"""F1 25 Two-Engineer Pit-Wall (Elena) + Factory (Marco) AI Race Engineer.

100% cloud-offloaded speech recognition, reasoning, and voice synthesis via
Google Gemini API (v1beta) so F1 25 maintains full FPS (<2% CPU, <100 MB RAM, 0% GPU).
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from datetime import datetime
import json
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

from google import genai
from google.genai import types
import numpy as np

from alerts import ProactiveAlertMonitor
from audio_engine import (
    CHUNK_SAMPLES,
    PLAY_SLICE_BYTES,
    PLAYBACK_GAIN_DEFAULT,
    RX_START_BEEP,
    TX_OFF_BEEP,
    TX_ON_BEEP,
    AudioEngine,
    RadioAudioFX,
    capture_primary_screen_jpeg,
    check_virtual_mic_warning,
    clamp_playback_gain,
    resolve_rx_start_beep,
)
from config import APP_VERSION_LABEL, PLACEHOLDER_KEYS, AppConfig, get_app_dir, load_config, needs_first_run_setup
from factory_engineer import (
    BackupManager,
    FactoryTicketQueue,
    log_runtime_error,
    run_factory_workflow,
    setup_error_logger,
)
from llm_helpers import (
    consult_strategy_helper,
    evolve_persona_after_session,
    load_persona_instruction,
    run_post_session_learning,
)
from memory_store import (
    DriverMemoryStore,
    TrackPBStore,
    canonicalize_track,
    list_recent_png_sessions,
)
from micro_sectors import format_delta_ms
from preflight import run_self_test, run_udp_self_test
from telemetry_client import (
    TelemetryBridge,
    compact_json,
    is_parc_ferme_session,
    is_practice_or_quali_session,
    is_time_trial_session,
)
from track_knowledge import get_track_briefing
from wheel_input import PTTBinding, UnifiedPTTListener

PROJECT_DIR = get_app_dir()
PROACTIVE_STRATEGY_COOLDOWN_SEC = 90.0


# ---------------------------------------------------------------------------
# Gemini Live Tool Declarations, System Instruction & Config Builders
# ---------------------------------------------------------------------------


def build_gemini_tools(
    include_strategy_tool: bool,
    driver_name: str = "Driver",
) -> list[types.Tool]:
    """Build the lean 8-9 toolset (unified fast-path telemetry + non-blocking strategy desk)."""
    builtin_specs: list[dict[str, Any]] = [
        {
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
        {
            "name": "inspect_controls_health",
            "description": (
                "Read-only telemetry check of recent throttle, brake, and steering inputs to catch "
                "calibration issues (throttle <99% max, phantom brake drag >1-2%, steering clipping, "
                "lockup/wheelspin patterns) and recommend exact F1 25 Calibration/Deadzone fixes."
            ),
        },
        {
            "name": "inspect_current_setup",
            "description": (
                f"Read {driver_name}'s live F1 25 CarSetupData (wings, on/off diff, camber, toe, suspension, "
                "ARB, ride height, brake pressure/bias, engine braking, tyre pressures) to call "
                "exact click-by-click MFD or garage setup adjustments."
            ),
        },
        {
            "name": "save_recommended_setup",
            "description": (
                "Save a before -> after garage setup sheet to setups/<track>_recommended.txt "
                f"with concrete click-by-click adjustments for {driver_name} to apply in the garage."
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
        {
            "name": "inspect_game_screen",
            "description": (
                f"Capture ONE single compressed screenshot of {driver_name}'s primary display (F1 25 menu, "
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
        {
            "name": "save_driver_note",
            "description": (
                f"Save a concise persistent note about {driver_name}'s car setup, recurring driving error, "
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
        {
            "name": "get_driver_memory",
            "description": (
                f"Retrieve {driver_name}'s saved preferences, track setup/error/strategy notes, all-time track PB & setup, "
                "and optionally compact summaries of recent saved Pits n' Giggles sessions for that circuit."
            ),
            "parameters_json_schema": {
                "type": "object",
                "properties": {
                    "track": {"type": "string", "description": "Optional circuit name; defaults to active track."},
                    "include_past_sessions": {
                        "type": "boolean",
                        "description": f"Set true when {driver_name} asks about previous sessions, past PBs, or prior setups.",
                    },
                },
            },
        },
        {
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
    ]

    if include_strategy_tool:
        builtin_specs.append(
            {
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
            }
        )

    return [types.Tool(function_declarations=[types.FunctionDeclaration(**spec) for spec in builtin_specs])]


def build_system_instruction(
    memory: DriverMemoryStore | None,
    persona_path: Path,
    engineer_name: str = "Elena",
    factory_name: str = "Marco",
    driver_name: str = "Driver",
) -> str:
    base = load_persona_instruction(persona_path, engineer_name, factory_name, driver_name=driver_name)
    if memory is None:
        return base
    startup_mem = memory.format_startup_context()
    return f"{base}\n{startup_mem}\n" if startup_mem else base


def make_live_config(
    gemini_tools: list[types.Tool],
    system_instruction: str,
    resume_handle: str | None = None,
    enable_fast_vad: bool = True,
) -> types.LiveConnectConfig:
    """Build LiveConnectConfig for gemini-4-live (never passes proactive_audio=False)."""
    kwargs: dict[str, Any] = {
        "response_modalities": ["AUDIO"],
        "thinking_config": types.ThinkingConfig(thinking_level="MINIMAL"),
        "system_instruction": system_instruction,
        "tools": gemini_tools or None,
        "session_resumption": types.SessionResumptionConfig(handle=resume_handle),
        "context_window_compression": types.ContextWindowCompressionConfig(
            sliding_window=types.SlidingWindow()
        ),
        "input_audio_transcription": types.AudioTranscriptionConfig(),
        "output_audio_transcription": types.AudioTranscriptionConfig(),
    }
    if enable_fast_vad:
        kwargs["realtime_input_config"] = types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(
                end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_HIGH,
                silence_duration_ms=350,
            )
        )
    return types.LiveConnectConfig(**kwargs)


def get_enriched_driver_memory(
    memory: DriverMemoryStore,
    pb_store: TrackPBStore,
    png_data_dir: Path,
    track: str,
    include_past_sessions: bool = False,
) -> dict[str, Any]:
    """Combine driver_memory.json + track_pbs.json + optional recent Pits n' Giggles sessions."""
    payload = memory.get_memory(track)
    canon_track = canonicalize_track(track)
    if canon_track:
        pb = pb_store.get_compact_pb(canon_track)
        if pb:
            payload["alltime_track_pb"] = pb
    if include_past_sessions:
        payload["past_sessions"] = list_recent_png_sessions(png_data_dir, track=canon_track, limit=5)
    return payload


# ---------------------------------------------------------------------------
# Queue Helpers & Thread-Safe UI Controller Bridge
# ---------------------------------------------------------------------------


def _is_practice_or_tt_session(session_type: str) -> bool:
    """True ONLY for Practice (P1/P2/P3/Short P) or Time Trial — never Race, Sprint, or Qualifying."""
    low = (session_type or "").strip().lower()
    if not low or low == "unknown":
        return False
    if is_time_trial_session(low):
        return True
    return low in ("p1", "p2", "p3", "short p") or "practice" in low


def _format_race_gap(gap_s: float) -> str:
    """Format closing race gaps unambiguously so voice TTS never misreads 0.1s as 'one second'."""
    tenths = int(round(gap_s * 10.0))
    if tenths <= 0:
        return f"{gap_s:.2f}s (under 1 tenth — right on your gearbox)"
    if tenths < 10:
        unit = "tenth" if tenths == 1 else "tenths"
        proximity = " — right on your gearbox" if tenths <= 3 else ""
        return f"{tenths / 10.0:.1f}s ({tenths} {unit}{proximity})"
    return f"{gap_s:.1f}s"


def _put_drop_oldest(q: asyncio.Queue[Any], item: Any) -> None:
    if q.full():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            pass
    q.put_nowait(item)


def _drain_queue(q: asyncio.Queue[Any]) -> None:
    while not q.empty():
        try:
            q.get_nowait()
        except asyncio.QueueEmpty:
            break


class EngineerController:
    """Thread-safe state & command bridge connecting PitWallControlPanel (Tk) to Elena (asyncio)."""

    def __init__(
        self,
        *,
        driver_name: str = "Driver",
        engineer_name: str,
        factory_name: str,
        udp_port: int = 20777,
        mic_mode: str,
        ptt_binding: PTTBinding,
        in_dev: int | None,
        out_dev: int | None,
        playback_gain: float = PLAYBACK_GAIN_DEFAULT,
        factory_queue: FactoryTicketQueue,
    ):
        self.driver_name = driver_name
        self.engineer_name = engineer_name
        self.factory_name = factory_name
        self.udp_port = udp_port
        self.mic_mode = mic_mode
        self.ptt_binding = ptt_binding
        self.in_dev = in_dev
        self.out_dev = out_dev
        self.playback_gain = clamp_playback_gain(playback_gain)
        self.factory_queue = factory_queue

        self._lock = threading.Lock()
        self.running = True
        self.ending_session = False
        self.session_saved = False
        self.muted = False
        self.mic_level = 0.0
        self.output_level = 0.0
        self._last_output_ts = 0.0
        self.last_corner_delta = ""
        self.telemetry_status = "Waiting"
        self.telemetry_detail = "Micro-Sectors: Waiting"
        self.radio_status = "Connecting"
        self.readiness_status = "Pre-Flight..."
        self.current_track = ""
        self.pending_tickets = len(factory_queue.pending_tickets())
        self.mic_warning_text = ""

        self._logs: deque[tuple[int, str]] = deque(maxlen=250)
        self._log_seq = 0
        self._session_log_file: Any = None
        self._session_log_path: Path | None = None

        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event: asyncio.Event | None = None
        self._action_queue: asyncio.Queue[tuple[str, Any]] | None = None
        self._audio_engine: AudioEngine | None = None
        self._ptt_listener: UnifiedPTTListener | None = None
        self._on_mode_change_cb: Any = None

    def attach_runtime(
        self,
        loop: asyncio.AbstractEventLoop,
        stop_event: asyncio.Event,
        action_queue: asyncio.Queue[tuple[str, Any]],
        audio_engine: AudioEngine,
        ptt_listener: UnifiedPTTListener,
        on_mode_change_cb: Any,
    ) -> None:
        with self._lock:
            self._loop = loop
            self._stop_event = stop_event
            self._action_queue = action_queue
            self._audio_engine = audio_engine
            self._ptt_listener = ptt_listener
            self._on_mode_change_cb = on_mode_change_cb

    def open_session_log(self, logs_dir: Path) -> Path:
        """Open a line-buffered UTF-8 session transcript file in logs/."""
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / f"session_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.log"
        fh = log_path.open("a", encoding="utf-8", buffering=1, newline="\n")
        with self._lock:
            if self._session_log_file is not None:
                try:
                    self._session_log_file.close()
                except Exception:
                    pass
            self._session_log_file = fh
            self._session_log_path = log_path
        return log_path

    def close_session_log(self) -> None:
        with self._lock:
            fh = self._session_log_file
            self._session_log_file = None
        if fh is not None:
            try:
                fh.flush()
                fh.close()
            except Exception:
                pass

    def log(self, message: str) -> None:
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {message}"
        if sys.stdout is not None:
            try:
                print(line, flush=True)
            except Exception:
                pass
        with self._lock:
            self._log_seq += 1
            self._logs.append((self._log_seq, line))
            if self._session_log_file is not None:
                try:
                    self._session_log_file.write(line + "\n")
                except Exception:
                    pass

    def pop_logs_since(self, last_seq: int) -> tuple[int, list[str]]:
        with self._lock:
            return self._log_seq, [msg for seq, msg in self._logs if seq > last_seq]

    def update_status(
        self,
        *,
        telemetry: str | None = None,
        telemetry_detail: str | None = None,
        radio: str | None = None,
        readiness: str | None = None,
        track: str | None = None,
        pending_tickets: int | None = None,
        mic_warning: str | None = None,
    ) -> None:
        with self._lock:
            if telemetry is not None:
                self.telemetry_status = telemetry
            if telemetry_detail is not None:
                self.telemetry_detail = telemetry_detail
            if radio is not None:
                self.radio_status = radio
            if readiness is not None:
                self.readiness_status = readiness
            if track is not None:
                self.current_track = track
            if pending_tickets is not None:
                self.pending_tickets = pending_tickets
            if mic_warning is not None:
                self.mic_warning_text = mic_warning

    def update_mic_level(self, rms_norm: float) -> None:
        boosted = min(1.0, rms_norm * 4.2)
        with self._lock:
            self.mic_level = max(boosted, self.mic_level * 0.72)

    def update_output_level(self, level: float) -> None:
        clamped = max(0.0, min(1.0, float(level)))
        now = time.monotonic()
        with self._lock:
            if clamped <= 0.0:
                self.output_level = 0.0
            else:
                self.output_level = max(clamped, self.output_level * 0.65)
                self._last_output_ts = now

    def set_playback_gain(self, gain: float) -> float:
        clamped = clamp_playback_gain(gain)
        with self._lock:
            self.playback_gain = clamped
            engine = self._audio_engine
        if engine is not None:
            engine.set_playback_gain(clamped)
        return clamped

    def update_last_corner_delta(self, text: str) -> None:
        with self._lock:
            self.last_corner_delta = text.strip()[:64]

    def get_ui_snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            # Smoothly decay voice output meter to 0 when Elena is silent
            if (now - self._last_output_ts) > 0.18:
                self.output_level *= 0.55
                if self.output_level < 0.02:
                    self.output_level = 0.0
            return {
                "telemetry": self.telemetry_status,
                "telemetry_detail": self.telemetry_detail,
                "radio": "Muted" if self.muted else self.radio_status,
                "readiness": self.readiness_status,
                "track": self.current_track,
                "pending_tickets": self.pending_tickets,
                "mic_level": self.mic_level,
                "output_level": self.output_level,
                "playback_gain": self.playback_gain,
                "last_corner_delta": self.last_corner_delta,
                "mic_warning": self.mic_warning_text,
                "ending_session": self.ending_session,
                "session_saved": self.session_saved,
            }

    def evaluate_mic_health(self) -> bool:
        """Check whether active mic is virtual while a physical mic exists; updates status & logs."""
        is_warn, active_name, phys_name = check_virtual_mic_warning(self.in_dev)
        if is_warn and phys_name:
            warn_msg = f"Virtual mic '{active_name}' active — switch to '{phys_name}' for accurate voice recognition."
            self.update_status(mic_warning=warn_msg)
            self.log(f"[Audio][WARN] {warn_msg}")
            return False
        self.update_status(mic_warning="")
        return True

    def toggle_mute(self) -> bool:
        with self._lock:
            self.muted = not self.muted
            muted = self.muted
        self.log(f"[Radio] Mic {'MUTED' if muted else 'UNMUTED'}.")
        return muted

    def set_mic_mode(self, mode: str) -> None:
        norm = "vad" if mode == "vad" else "ptt"
        with self._lock:
            self.mic_mode = norm
            cb = self._on_mode_change_cb
            loop = self._loop
        if cb is not None and loop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(cb, norm)
        self.log(f"[Radio] Mic mode switched to {'Open Mic (VAD)' if norm == 'vad' else 'Push-to-Talk (PTT)'}.")

    def hot_swap_audio(self, in_dev: int | None, out_dev: int | None) -> None:
        with self._lock:
            self.in_dev = in_dev
            self.out_dev = out_dev
            engine = self._audio_engine
        if engine is not None:
            ok, msg = engine.hot_swap(in_dev, out_dev)
            self.log(f"[Audio] {msg}" if ok else f"[Audio] WARNING: {msg}")
            mic_ok = self.evaluate_mic_health()
            if not ok or not mic_ok:
                self.update_status(readiness="Check Mic")
            elif self.radio_status in ("Online", "TX", "Speaking"):
                self.update_status(readiness="Ready to Race")

    def get_ptt_label(self) -> str:
        with self._lock:
            return self._ptt_listener.binding.label() if self._ptt_listener is not None else self.ptt_binding.label()

    def capture_ptt_bind(self, timeout_sec: float = 10.0) -> PTTBinding | None:
        with self._lock:
            listener = self._ptt_listener
        if listener is None:
            return None
        self.log("[Radio] Listening for Wheel button or Keyboard key to bind PTT...")
        captured = listener.capture_next_bind(timeout_sec=timeout_sec)
        if captured is not None:
            listener.update_binding(captured)
            with self._lock:
                self.ptt_binding = captured
            self.log(f"[Radio] PTT bound to {captured.label()} (saved to .env).")
        else:
            self.log("[Radio] PTT bind timed out — previous binding kept.")
        return captured

    def _enqueue_action(self, action: str, payload: Any = None) -> None:
        with self._lock:
            loop = self._loop
            q = self._action_queue
        if loop is not None and q is not None and not loop.is_closed():
            loop.call_soon_threadsafe(_put_drop_oldest, q, (action, payload))

    def trigger_wheel_setup_check(self) -> None:
        self.log(f"[UI] Requesting guided wheel & setup check from {self.engineer_name}...")
        self._enqueue_action("wheel_setup_check")

    def trigger_screen_look(self) -> None:
        self.log(f"[UI] Capturing primary display for {self.engineer_name}...")
        self._enqueue_action("screen_look", "F1 25 screen")

    def trigger_radio_test(self) -> None:
        self.log(f"[UI] Sending live radio test to {self.engineer_name}...")
        self._enqueue_action("radio_test")

    def trigger_preflight_test(self) -> None:
        self.log(f"[Pre-Flight] Running live readiness & tool check with {self.engineer_name}...")
        self.update_status(readiness="Pre-Flight...")
        self._enqueue_action("preflight_test")

    def trigger_run_factory(self) -> None:
        self.log(f"[UI] Triggering {self.factory_name} factory patch workflow...")
        self._enqueue_action("run_factory")

    def request_end_session(self) -> None:
        """Gracefully disconnect live radio and keep the UI open to display post-session wrap-up."""
        with self._lock:
            self.ending_session = True
            self.readiness_status = "Ending Session..."
            self.radio_status = "Offline"
            loop = self._loop
            stop_ev = self._stop_event
        self.log(f"[End Session] Disconnecting {self.engineer_name} radio and running post-session wrap-up...")
        if loop is not None and stop_ev is not None and not loop.is_closed():
            loop.call_soon_threadsafe(stop_ev.set)

    def mark_session_saved(self) -> None:
        with self._lock:
            self.ending_session = False
            self.session_saved = True
            self.running = False
            self.readiness_status = "Session Saved"
            self.radio_status = "Offline"

    def request_shutdown(self) -> None:
        with self._lock:
            self.running = False
            loop = self._loop
            stop_ev = self._stop_event
        if loop is not None and stop_ev is not None and not loop.is_closed():
            loop.call_soon_threadsafe(stop_ev.set)


# ---------------------------------------------------------------------------
# Main Real-Time Voice Race Engineer Loop (Elena)
# ---------------------------------------------------------------------------


async def run_engineer(
    *,
    cfg: AppConfig,
    controller: EngineerController,
    memory: DriverMemoryStore,
    pb_store: TrackPBStore,
    factory_queue: FactoryTicketQueue,
    backups: BackupManager,
    err_logger: Any,
) -> None:
    engineer_name = cfg.engineer_name
    factory_name = cfg.factory_engineer_name
    driver_name = cfg.driver_name

    try:
        log_path = controller.open_session_log(cfg.logs_dir)
        controller.log(f"[Log] Saving session transcript to logs/{log_path.name}")
    except Exception as log_exc:
        log_runtime_error(err_logger, "Could not open session log file", log_exc)

    if cfg.synced_env_keys:
        controller.log(f"[Config] Synced missing .env defaults: {', '.join(cfg.synced_env_keys)}")

    bridge = TelemetryBridge(
        mcp_url=cfg.mcp_url,
        udp_enabled=cfg.udp_enabled,
        udp_host=cfg.udp_host,
        udp_port=cfg.udp_port,
        pb_store=pb_store,
    )
    mcp_ok, mcp_tools, mcp_err = await bridge.start()
    if mcp_ok:
        controller.log(f"[Telemetry] Connected to Pits n' Giggles MCP ({bridge.mcp.endpoint_url}) -> {len(mcp_tools)} tools.")
    else:
        controller.log(f"[Telemetry] Pits n' Giggles MCP offline ({mcp_err}).")
    if bridge.udp_auto_switched_note:
        controller.log(bridge.udp_auto_switched_note)
    elif bridge.udp is not None:
        controller.log(f"[Telemetry] UDP listener bound on {bridge.udp.host}:{bridge.udp.port} (20 Hz lap/telemetry).")
    elif bridge.udp_error:
        controller.log(f"[Telemetry][WARN] {bridge.udp_error}")
    elif not mcp_ok:
        controller.log("[Telemetry] Running voice-only until restarted with Pits n' Giggles or UDP.")

    controller.update_status(
        telemetry=bridge.telemetry_source_label(),
        telemetry_detail=bridge.telemetry_micro_sector_status(),
        pending_tickets=len(factory_queue.pending_tickets()),
    )

    gemini_tools = build_gemini_tools(cfg.enable_strategy_helper, driver_name=driver_name)
    startup_instruction = build_system_instruction(
        memory,
        cfg.persona_path,
        engineer_name=engineer_name,
        factory_name=factory_name,
        driver_name=driver_name,
    )
    controller.log(
        f"[Pit-Wall] {APP_VERSION_LABEL} | {engineer_name} ready | Driver: {driver_name} | "
        f"Factory: {factory_name} | Volume: {int(round(controller.playback_gain * 100))}% | Memory: {memory.path.name}"
    )

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()
    action_queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue(maxsize=16)
    mic_queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=50)
    out_queue: asyncio.Queue[tuple[bytes, bool]] = asyncio.Queue(maxsize=160)
    barge_in_event = asyncio.Event()
    radio_fx = RadioAudioFX(enabled=cfg.radio_fx_enabled)
    rx_start_beep_pcm, rx_beep_source = resolve_rx_start_beep(cfg.project_dir)
    controller.log(f"[Radio] Incoming cue ready: {rx_beep_source}.")

    # Half-duplex speaker echo gate state (Open Mic VAD) + instant 0 ms PTT override
    echo_gate_tail_sec = max(0, cfg.echo_gate_tail_ms) / 1000.0
    in_rx_turn = False
    playing_audio = False
    last_playback_end_mono = 0.0
    echo_gate_was_closed = False
    ptt_active = controller.mic_mode != "ptt"
    ptt_override_active = False

    def _is_echo_gated() -> bool:
        if controller.mic_mode != "vad" or not cfg.open_mic_echo_gate or ptt_override_active:
            return False
        if in_rx_turn or playing_audio or not out_queue.empty():
            return True
        return (time.monotonic() - last_playback_end_mono) < echo_gate_tail_sec

    def _enqueue_mic_frame(pcm: bytes, drain_first: bool) -> None:
        if drain_first:
            _drain_queue(mic_queue)
        _put_drop_oldest(mic_queue, pcm)

    def _on_ptt_press() -> None:
        nonlocal ptt_active, ptt_override_active, last_playback_end_mono, playing_audio
        ptt_override_active = True
        ptt_active = True
        last_playback_end_mono = 0.0
        playing_audio = False

        def _start_tx() -> None:
            barge_in_event.set()
            _drain_queue(out_queue)
            _drain_queue(mic_queue)
            if cfg.radio_beep:
                _put_drop_oldest(out_queue, (TX_ON_BEEP, False))

        loop.call_soon_threadsafe(_start_tx)
        controller.update_status(radio="TX")
        controller.log(
            "[RADIO] PTT OVERRIDE ON (echo gate bypassed)" if controller.mic_mode == "vad" else "[RADIO] TX ON (talking...)"
        )

    def _on_ptt_release() -> None:
        nonlocal ptt_active, ptt_override_active
        ptt_override_active = False
        if controller.mic_mode == "ptt":
            ptt_active = False
            if cfg.radio_beep:
                loop.call_soon_threadsafe(_put_drop_oldest, out_queue, (TX_OFF_BEEP, False))
            loop.call_soon_threadsafe(_put_drop_oldest, mic_queue, None)
            controller.log("[RADIO] TX OFF")
        controller.update_status(radio="Online")

    ptt_listener = UnifiedPTTListener(controller.ptt_binding, _on_ptt_press, _on_ptt_release)
    ptt_listener.set_enabled(True)
    ptt_listener.start()

    def _on_mode_changed(new_mode: str) -> None:
        nonlocal ptt_active, ptt_override_active
        ptt_override_active = False
        ptt_active = new_mode != "ptt"
        controller.update_status(radio="Online")

    last_mic_err_ts = 0.0

    def mic_callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
        nonlocal echo_gate_was_closed, last_mic_err_ts
        try:
            rms = float(np.sqrt(np.mean(indata.astype(np.float32) ** 2))) / 32768.0
            controller.update_mic_level(rms)
            if controller.muted or not ptt_active:
                return
            if _is_echo_gated():
                echo_gate_was_closed = True
                return
            drain_first = echo_gate_was_closed
            if drain_first:
                echo_gate_was_closed = False
            if not loop.is_closed():
                loop.call_soon_threadsafe(_enqueue_mic_frame, indata.tobytes(), drain_first)
        except Exception as mic_exc:
            now_m = time.monotonic()
            if (now_m - last_mic_err_ts) >= 5.0:
                last_mic_err_ts = now_m
                log_runtime_error(err_logger, "Mic audio callback error", mic_exc)

    audio_engine = AudioEngine(
        controller.in_dev,
        controller.out_dev,
        mic_callback,
        playback_gain=controller.playback_gain,
        output_level_cb=controller.update_output_level,
    )
    audio_engine.start()
    controller.attach_runtime(loop, stop_event, action_queue, audio_engine, ptt_listener, _on_mode_changed)

    if controller.mic_mode == "ptt":
        controller.log(f"[Radio] Push-to-Talk active -> hold {ptt_listener.binding.label()} to talk.")
    else:
        gate_info = (
            f"echo gate ON ({cfg.echo_gate_tail_ms} ms tail, PTT override active)"
            if cfg.open_mic_echo_gate
            else "echo gate OFF"
        )
        controller.log(f"[Radio] Open Mic (VAD) active -> {gate_info}.")

    client = genai.Client(api_key=cfg.api_key, http_options={"api_version": "v1beta"})
    alert_monitor = ProactiveAlertMonitor(cooldown_sec=cfg.alert_cooldown_sec)
    backoff_sec = 2.0
    guided_check_offered = False
    startup_preflight_done = False
    resume_handle: str | None = None
    enable_fast_vad = True
    silence_keepalive = bytes(CHUNK_SAMPLES * 2)
    mic_physical_ok = controller.evaluate_mic_health()

    try:
        while not stop_event.is_set():
            connected_at = time.monotonic()
            used_resume_handle = resume_handle
            controller.update_status(
                radio="Connecting",
                readiness="Reconnecting" if startup_preflight_done else "Pre-Flight...",
            )
            live_config = make_live_config(
                gemini_tools,
                startup_instruction,
                resume_handle=resume_handle,
                enable_fast_vad=enable_fast_vad,
            )
            try:
                async with client.aio.live.connect(model=cfg.live_model, config=live_config) as session:
                    _drain_queue(mic_queue)
                    radio_fx.reset()
                    ws_send_lock = asyncio.Lock()
                    session_alive = True
                    last_ws_tx = time.monotonic()
                    in_rx_turn = False
                    playing_audio = False
                    bg_tasks: set[asyncio.Task[Any]] = set()

                    controller.update_status(radio="Online")
                    resumed_tag = " (resumed)" if used_resume_handle else ""
                    controller.log(f"[{engineer_name}] Online ({cfg.live_model}){resumed_tag}. Pit-wall radio open.")

                    if cfg.auto_preflight_on_start and not startup_preflight_done:
                        startup_preflight_done = True
                        mic_physical_ok = controller.evaluate_mic_health()
                        n_tools = sum(len(t.function_declarations or []) for t in gemini_tools)
                        telem_lbl = bridge.telemetry_source_label()
                        controller.update_status(readiness="Ready to Race" if mic_physical_ok else "Check Mic")
                        controller.log(
                            f"[Pre-Flight] {'READY TO RACE' if mic_physical_ok else 'CHECK MIC'} — "
                            f"{engineer_name} online, {n_tools} tools armed, telemetry={telem_lbl}."
                        )
                    else:
                        controller.update_status(readiness="Ready to Race" if mic_physical_ok else "Check Mic")

                    async def safe_send_realtime(**kwargs: Any) -> bool:
                        nonlocal last_ws_tx
                        async with ws_send_lock:
                            if not session_alive or stop_event.is_set():
                                return False
                            await session.send_realtime_input(**kwargs)
                            last_ws_tx = time.monotonic()
                            return True

                    async def safe_send_client_content(*, turns: Any, turn_complete: bool) -> bool:
                        nonlocal last_ws_tx
                        async with ws_send_lock:
                            if not session_alive or stop_event.is_set():
                                return False
                            await session.send_client_content(turns=turns, turn_complete=turn_complete)
                            last_ws_tx = time.monotonic()
                            return True

                    async def safe_send_tool_response(function_responses: list[types.FunctionResponse]) -> bool:
                        nonlocal last_ws_tx
                        async with ws_send_lock:
                            if not session_alive or stop_event.is_set():
                                return False
                            await session.send_tool_response(function_responses=function_responses)
                            last_ws_tx = time.monotonic()
                            return True

                    async def _send_single_screen_frame(focus: str) -> dict[str, Any]:
                        jpeg_bytes, info = await asyncio.to_thread(capture_primary_screen_jpeg)
                        if not jpeg_bytes:
                            return {"captured": False, "error": info}
                        try:
                            await safe_send_realtime(video=types.Blob(data=jpeg_bytes, mime_type="image/jpeg"))
                        except TypeError:
                            await safe_send_realtime(media=types.Blob(data=jpeg_bytes, mime_type="image/jpeg"))
                        await asyncio.sleep(0.25)
                        controller.log(f"[Vision] Sent single frame ({info}) for '{focus}'.")
                        return {
                            "captured": True,
                            "frame_info": info,
                            "focus": focus,
                            "instruction": "Read the visible F1 25 settings/sliders and advise concisely.",
                        }

                    async def send_audio() -> None:
                        while session_alive and not stop_event.is_set():
                            try:
                                item = await asyncio.wait_for(mic_queue.get(), timeout=25.0)
                            except asyncio.TimeoutError:
                                if (time.monotonic() - last_ws_tx) >= 24.0 and not in_rx_turn:
                                    await safe_send_realtime(
                                        audio=types.Blob(data=silence_keepalive, mime_type="audio/pcm;rate=16000")
                                    )
                                continue
                            if item is None:
                                await safe_send_realtime(audio_stream_end=True)
                            elif not _is_echo_gated():
                                await safe_send_realtime(audio=types.Blob(data=item, mime_type="audio/pcm;rate=16000"))

                    async def play_audio() -> None:
                        nonlocal playing_audio, last_playback_end_mono
                        while session_alive and not stop_event.is_set():
                            audio_bytes, apply_fx = await out_queue.get()
                            barge_in_event.clear()
                            processed = radio_fx.process(audio_bytes) if apply_fx else audio_bytes
                            playing_audio = True
                            try:
                                for offset in range(0, len(processed), PLAY_SLICE_BYTES):
                                    if barge_in_event.is_set() or stop_event.is_set():
                                        radio_fx.reset()
                                        controller.update_output_level(0.0)
                                        break
                                    chunk = processed[offset : offset + PLAY_SLICE_BYTES]
                                    await asyncio.to_thread(
                                        audio_engine.write_output,
                                        chunk,
                                        apply_gain=apply_fx,
                                        track_level=apply_fx,
                                    )
                                    last_playback_end_mono = time.monotonic()
                            finally:
                                playing_audio = False
                                if out_queue.empty():
                                    controller.update_output_level(0.0)

                    async def _wait_for_straight(max_hold_sec: float = 4.0) -> None:
                        deadline = time.monotonic() + max_hold_sec
                        while time.monotonic() < deadline and session_alive and not stop_event.is_set():
                            if not bridge.is_cornering_or_braking():
                                return
                            await asyncio.sleep(0.25)

                    async def action_handler() -> None:
                        while session_alive and not stop_event.is_set():
                            action, payload = await action_queue.get()
                            if action == "wheel_setup_check":
                                cue = (
                                    f"[GUIDED CHECK] {driver_name} triggered the pre-session 15-second Wheel & Setup Check. "
                                    "Call inspect_controls_health and inspect_current_setup, ask them to press full throttle, "
                                    "full brake, and lock-to-lock steering if samples are sparse, and report findings concisely."
                                )
                                await safe_send_client_content(
                                    turns=types.Content(role="user", parts=[types.Part(text=cue)]), turn_complete=True
                                )
                            elif action == "screen_look":
                                focus = str(payload or "F1 25 menu")
                                res = await _send_single_screen_frame(focus)
                                if res.get("captured"):
                                    cue = (
                                        f"[SCREEN LOOK] I just sent you a single screenshot of my F1 25 display ({focus}). "
                                        "Read the visible Wheel Calibration, Force Feedback, or Setup sliders and give concise advice."
                                    )
                                    await safe_send_client_content(
                                        turns=types.Content(role="user", parts=[types.Part(text=cue)]), turn_complete=True
                                    )
                                else:
                                    controller.log(f"[Vision] {res.get('error')}")
                            elif action == "radio_test":
                                await safe_send_client_content(
                                    turns=types.Content(
                                        role="user", parts=[types.Part(text=f"Radio check {engineer_name}, loud and clear?")]
                                    ),
                                    turn_complete=True,
                                )
                            elif action == "preflight_test":
                                mic_ok = controller.evaluate_mic_health()
                                cue = (
                                    "[PRE-FLIGHT TEST] Call get_driver_memory right now to verify live tool execution, "
                                    "then confirm in one short English radio sentence that pit-wall radio and telemetry tools are ready."
                                )
                                if await safe_send_client_content(
                                    turns=types.Content(role="user", parts=[types.Part(text=cue)]), turn_complete=True
                                ):
                                    controller.update_status(readiness="Ready to Race" if mic_ok else "Check Mic")
                            elif action == "run_factory":
                                if getattr(sys, "frozen", False):
                                    controller.log(
                                        f"[{factory_name}] Source-code patching is disabled in the compiled .exe build."
                                    )
                                elif factory_queue.pending_tickets():
                                    await run_factory_workflow(
                                        api_key=cfg.api_key,
                                        model=cfg.strategy_model,
                                        project_dir=cfg.project_dir,
                                        queue=factory_queue,
                                        backups=backups,
                                        agy_cmd=cfg.agy_cmd,
                                        factory_name=factory_name,
                                        engineer_name=engineer_name,
                                        launch_cmd=True,
                                    )
                                    controller.update_status(pending_tickets=len(factory_queue.pending_tickets()))
                                else:
                                    controller.log(f"[{factory_name}] No pending tickets to patch.")

                    async def _run_strategy_desk_job(question: str, focus: str) -> None:
                        try:
                            snap_json = await bridge.get_race_snapshot("player")
                            models_json = await bridge.get_race_snapshot("models")
                            setup_json = await bridge.inspect_current_setup()
                            active_track = canonicalize_track(bridge.get_current_track())
                            active_sess = bridge.get_current_session_type()
                            parc_ferme = is_parc_ferme_session(active_sess)
                            track_mem = await asyncio.to_thread(memory.get_memory, active_track)
                            track_brief = get_track_briefing(active_track)
                            models_obj = json.loads(models_json) if models_json.startswith("{") else {}
                            ctx_payload = compact_json(
                                {
                                    "focus": focus or "general",
                                    "session_type": active_sess,
                                    "parc_ferme": parc_ferme,
                                    "pit_wall_brief": models_obj.get("brief"),
                                    "track_briefing": track_brief,
                                    "race_snapshot": json.loads(snap_json) if snap_json.startswith("{") else snap_json,
                                    "current_setup": json.loads(setup_json) if setup_json.startswith("{") else setup_json,
                                    "driver_memory": track_mem,
                                },
                                max_chars=2400,
                            )
                            controller.log(f"[Strategy Desk] Crunching '{question[:70]}'...")
                            answer = await consult_strategy_helper(
                                api_key=cfg.api_key,
                                model=cfg.strategy_model,
                                question=f"[{focus}] {question}" if focus else question,
                                telemetry_context=ctx_payload,
                                pit_wall_models=models_json,
                                parc_ferme=parc_ferme,
                            )
                            if not answer or '"error":' in answer:
                                answer = (
                                    "Strategy desk link is momentarily congested — hold current plan, "
                                    "manage tyre temps, and ask again next lap if needed."
                                )
                            wait_deadline = time.monotonic() + 12.0
                            while session_alive and not stop_event.is_set() and time.monotonic() < wait_deadline:
                                if not in_rx_turn and not (controller.mic_mode == "ptt" and ptt_active):
                                    break
                                await asyncio.sleep(0.2)
                            if not session_alive or stop_event.is_set():
                                return
                            await _wait_for_straight(4.0)
                            if not session_alive or stop_event.is_set():
                                return
                            pf_hint = " (Parc Fermé: in-car BB/diff/ERS tweaks only.)" if parc_ferme else ""
                            report = (
                                f"[STRATEGY DESK REPORT] {answer.strip()}{pf_hint} — "
                                f"Relay this to {driver_name} in 1-2 punchy radio sentences."
                            )
                            controller.log(f"[Strategy Desk] Delivering report -> {answer.strip()[:120]}")
                            await safe_send_client_content(
                                turns=types.Content(role="user", parts=[types.Part(text=report)]),
                                turn_complete=True,
                            )
                        except asyncio.CancelledError:
                            return
                        except Exception as desk_exc:
                            log_runtime_error(err_logger, "Strategy desk background job failed", desk_exc)

                    async def _run_proactive_strategy_job(
                        trigger_reason: str,
                        active_track: str,
                        active_sess: str,
                        lap_analysis: dict[str, Any] | None = None,
                    ) -> None:
                        try:
                            parc_ferme = is_parc_ferme_session(active_sess)
                            setup_json = await bridge.inspect_current_setup()
                            snap_json = await bridge.get_race_snapshot("player")
                            models_json = await bridge.get_race_snapshot("models")
                            models_obj = json.loads(models_json) if models_json.startswith("{") else {}
                            briefing = get_track_briefing(active_track)
                            slip_flags = list((lap_analysis or {}).get("slip_events") or [])
                            ctx_payload = compact_json(
                                {
                                    "trigger": trigger_reason,
                                    "track": active_track,
                                    "session_type": active_sess,
                                    "parc_ferme": parc_ferme,
                                    "pit_wall_brief": models_obj.get("brief"),
                                    "track_briefing": briefing,
                                    "live_setup": json.loads(setup_json) if setup_json.startswith("{") else setup_json,
                                    "lap_diff": lap_analysis or {},
                                    "slip_flags": slip_flags,
                                    "snapshot": json.loads(snap_json) if snap_json.startswith("{") else snap_json,
                                },
                                max_chars=2400,
                            )
                            q = (
                                f"Proactive pit-wall diagnostic triggered by: {trigger_reason}. "
                                "Give ONE crisp 1-line engineering recommendation (exact BB/diff/ERS or setup/driving fix)."
                            )
                            controller.log(f"[Strategy Desk][Auto] Triggered ({trigger_reason})...")
                            rec = await consult_strategy_helper(
                                api_key=cfg.api_key,
                                model=cfg.strategy_model,
                                question=q,
                                telemetry_context=ctx_payload,
                                pit_wall_models=models_json,
                                parc_ferme=parc_ferme,
                                one_line=True,
                            )
                            if not rec or '"error":' in rec:
                                return
                            wait_deadline = time.monotonic() + 12.0
                            while session_alive and not stop_event.is_set() and time.monotonic() < wait_deadline:
                                if not in_rx_turn and not (controller.mic_mode == "ptt" and ptt_active):
                                    break
                                await asyncio.sleep(0.2)
                            if not session_alive or stop_event.is_set():
                                return
                            await _wait_for_straight(4.0)
                            if not session_alive or stop_event.is_set():
                                return
                            pf_note = " (Parc Fermé active: in-car BB/diff/ERS only.)" if parc_ferme else ""
                            cue = (
                                f"[STRATEGY DESK] {rec.strip()}{pf_note} "
                                f"Deliver this as a crisp 1-sentence pit-wall engineering callout to {driver_name}."
                            )
                            controller.log(f"[Strategy Desk][Auto] -> {rec.strip()[:120]}")
                            await safe_send_client_content(
                                turns=types.Content(role="user", parts=[types.Part(text=cue)]),
                                turn_complete=True,
                            )
                        except asyncio.CancelledError:
                            return
                        except Exception as desk_exc:
                            log_runtime_error(err_logger, "Proactive strategy desk job failed", desk_exc)

                    async def _execute_live_tool(fc: Any) -> types.FunctionResponse:
                        fc_args = dict(fc.args or {})
                        controller.log(f"[Tool] -> {fc.name}({fc_args or ''})")
                        try:
                            if fc.name == "get_race_snapshot":
                                result_text = await bridge.get_race_snapshot(str(fc_args.get("scope") or "player"))
                            elif fc.name == "save_driver_note":
                                track_arg = str(fc_args.get("track") or "").strip() or bridge.get_current_track()
                                res = await asyncio.to_thread(
                                    memory.save_note, str(fc_args.get("category", "")), str(fc_args.get("note", "")), track_arg
                                )
                                result_text = compact_json(res)
                            elif fc.name == "get_driver_memory":
                                track_arg = str(fc_args.get("track") or "").strip() or bridge.get_current_track()
                                inc_past = bool(fc_args.get("include_past_sessions", False))
                                res = await asyncio.to_thread(
                                    get_enriched_driver_memory, memory, pb_store, cfg.png_data_dir, track_arg, inc_past
                                )
                                result_text = compact_json(res)
                            elif fc.name == "send_to_factory":
                                res = await asyncio.to_thread(
                                    factory_queue.enqueue,
                                    str(fc_args.get("kind", "feature")),
                                    str(fc_args.get("summary", "")),
                                    str(fc_args.get("details", "")),
                                    str(fc_args.get("priority", "normal")),
                                    bridge.get_current_track(),
                                    engineer_name,
                                )
                                controller.update_status(pending_tickets=len(factory_queue.pending_tickets()))
                                controller.log(
                                    f"[Factory] Ticket queued for {factory_name}: {res.get('ticket_id')} — {res.get('summary')}"
                                )
                                result_text = compact_json(res)
                            elif fc.name == "inspect_controls_health":
                                result_text = await bridge.inspect_controls_health()
                            elif fc.name == "inspect_current_setup":
                                result_text = await bridge.inspect_current_setup()
                            elif fc.name == "save_recommended_setup":
                                track_arg = str(fc_args.get("track") or "").strip() or bridge.get_current_track()
                                adj_text = str(fc_args.get("adjustments") or "").strip()
                                result_text = await bridge.save_recommended_setup(track_arg, adj_text, cfg.setups_dir)
                                if adj_text:
                                    await asyncio.to_thread(
                                        memory.save_note, "setup", f"Recommended setup: {adj_text[:150]}", track_arg
                                    )
                            elif fc.name == "inspect_game_screen":
                                result_text = compact_json(
                                    await _send_single_screen_frame(str(fc_args.get("focus") or "F1 25 menu"))
                                )
                            elif fc.name == "ask_strategy_desk":
                                job = asyncio.create_task(
                                    _run_strategy_desk_job(
                                        str(fc_args.get("question") or "").strip(),
                                        str(fc_args.get("focus") or "").strip(),
                                    ),
                                    name="strategy_desk_job",
                                )
                                bg_tasks.add(job)
                                job.add_done_callback(bg_tasks.discard)
                                result_text = compact_json(
                                    {
                                        "status": "dispatched",
                                        "desk": "Strategy Desk",
                                        "instruction": (
                                            f"Tell {driver_name} in 1 short sentence you're checking with the strategy desk "
                                            "and keep talking normally; the answer will come through in a few seconds."
                                        ),
                                    }
                                )
                            else:
                                result_text = await bridge.call_tool(fc.name, fc_args)
                        except Exception as tool_exc:
                            log_runtime_error(err_logger, f"Tool '{fc.name}' failed (args={fc_args})", tool_exc)
                            result_text = compact_json({"error": f"Tool '{fc.name}' failed: {tool_exc}"})

                        return types.FunctionResponse(id=fc.id, name=fc.name, response={"result": result_text})

                    async def receive_loop() -> None:
                        nonlocal resume_handle, in_rx_turn
                        user_transcript_buf: list[str] = []
                        model_transcript_buf: list[str] = []
                        while session_alive and not stop_event.is_set():
                            got_any_msg = False
                            pending_tool_calls: list[Any] = []
                            async for msg in session.receive():
                                got_any_msg = True
                                if stop_event.is_set():
                                    break
                                upd = getattr(msg, "session_resumption_update", None)
                                if upd and getattr(upd, "resumable", False) and getattr(upd, "new_handle", None):
                                    resume_handle = upd.new_handle
                                if getattr(msg, "go_away", None):
                                    controller.log(f"[{engineer_name}] Server rotating session cleanly; resumption handle saved.")

                                sc = msg.server_content
                                in_tr = getattr(sc, "input_transcription", None) if sc else None
                                if in_tr and getattr(in_tr, "text", None):
                                    user_transcript_buf.append(in_tr.text)
                                out_tr = getattr(sc, "output_transcription", None) if sc else None
                                if out_tr and getattr(out_tr, "text", None):
                                    model_transcript_buf.append(out_tr.text)

                                if sc and getattr(sc, "interrupted", False):
                                    barge_in_event.set()
                                    _drain_queue(out_queue)
                                    radio_fx.reset()
                                    in_rx_turn = False
                                    pending_tool_calls.clear()
                                    if model_transcript_buf:
                                        controller.log(f"[{engineer_name}] {''.join(model_transcript_buf).strip()}")
                                        model_transcript_buf.clear()
                                    controller.update_status(
                                        radio="TX" if (controller.mic_mode == "ptt" and ptt_active) else "Online"
                                    )

                                if msg.tool_call and msg.tool_call.function_calls:
                                    if user_transcript_buf:
                                        controller.log(f"[You] {''.join(user_transcript_buf).strip()}")
                                        user_transcript_buf.clear()
                                    pending_tool_calls.extend(msg.tool_call.function_calls)

                                if sc and sc.model_turn and sc.model_turn.parts:
                                    if user_transcript_buf:
                                        controller.log(f"[You] {''.join(user_transcript_buf).strip()}")
                                        user_transcript_buf.clear()
                                    for part in sc.model_turn.parts:
                                        if part.inline_data and part.inline_data.data:
                                            if not in_rx_turn:
                                                in_rx_turn = True
                                                controller.update_status(radio="Speaking")
                                                if cfg.radio_beep:
                                                    await out_queue.put((rx_start_beep_pcm, False))
                                            await out_queue.put((part.inline_data.data, True))

                                if sc and sc.turn_complete:
                                    in_rx_turn = False
                                    radio_fx.reset()
                                    if user_transcript_buf:
                                        controller.log(f"[You] {''.join(user_transcript_buf).strip()}")
                                        user_transcript_buf.clear()
                                    if model_transcript_buf:
                                        controller.log(f"[{engineer_name}] {''.join(model_transcript_buf).strip()}")
                                        model_transcript_buf.clear()
                                    controller.update_status(
                                        radio="TX" if (controller.mic_mode == "ptt" and ptt_active) else "Online"
                                    )

                            if not got_any_msg:
                                break

                            if pending_tool_calls and not stop_event.is_set():
                                unique_fcs: dict[tuple[str, str], Any] = {}
                                fc_sigs: list[tuple[Any, tuple[str, str]]] = []
                                for fc in pending_tool_calls:
                                    sig = (fc.name, compact_json(dict(fc.args or {})))
                                    fc_sigs.append((fc, sig))
                                    if sig not in unique_fcs:
                                        unique_fcs[sig] = fc

                                async def _run_unique_live(sig_key: tuple[str, str], fc_obj: Any) -> tuple[tuple[str, str], dict[str, Any]]:
                                    resp_obj = await _execute_live_tool(fc_obj)
                                    return sig_key, resp_obj.response

                                resp_by_sig = dict(
                                    await asyncio.gather(*(_run_unique_live(k, fc_obj) for k, fc_obj in unique_fcs.items()))
                                )
                                responses = [
                                    types.FunctionResponse(id=fc.id, name=fc.name, response=resp_by_sig[sig])
                                    for fc, sig in fc_sigs
                                ]
                                await safe_send_tool_response(responses)

                    async def alert_watcher() -> None:
                        nonlocal guided_check_offered
                        last_injected_track = ""
                        injected_briefing_tracks: set[str] = set()
                        prev_top_loss_zone = ""
                        prev_od_action = ""
                        last_live_overtake_cue_ts = 0.0
                        last_auto_strategy_ts = 0.0
                        sustained_hot_brake_ticks = 0
                        first_tick = True

                        def _maybe_trigger_proactive_strategy(
                            reason: str,
                            track_name: str,
                            sess_name: str,
                            lap_analysis: dict[str, Any] | None = None,
                        ) -> None:
                            nonlocal last_auto_strategy_ts
                            if not cfg.enable_strategy_helper:
                                return
                            now_ts = time.monotonic()
                            if (now_ts - last_auto_strategy_ts) < PROACTIVE_STRATEGY_COOLDOWN_SEC:
                                return
                            last_auto_strategy_ts = now_ts
                            job = asyncio.create_task(
                                _run_proactive_strategy_job(reason, track_name, sess_name, lap_analysis),
                                name="proactive_strategy_desk",
                            )
                            bg_tasks.add(job)
                            job.add_done_callback(bg_tasks.discard)

                        while session_alive and not stop_event.is_set():
                            await asyncio.sleep(1.5 if first_tick else cfg.alert_interval_sec)
                            first_tick = False
                            if not session_alive or stop_event.is_set():
                                break

                            snap = await bridge.poll_alert_snapshot()
                            detected_track = canonicalize_track(
                                (snap.track if snap is not None else "") or bridge.get_current_track()
                            )
                            controller.update_status(
                                telemetry=bridge.telemetry_source_label(),
                                telemetry_detail=bridge.telemetry_micro_sector_status(),
                                track=detected_track,
                                pending_tickets=len(factory_queue.pending_tickets()),
                            )
                            if controller.mic_mode == "ptt" and ptt_active:
                                continue

                            if detected_track and detected_track != last_injected_track:
                                last_injected_track = detected_track
                                prev_top_loss_zone = ""
                                prev_od_action = ""
                                ctx_parts: list[str] = []
                                if detected_track not in injected_briefing_tracks:
                                    briefing = get_track_briefing(detected_track)
                                    if briefing:
                                        injected_briefing_tracks.add(detected_track)
                                        ctx_parts.append(briefing)
                                        controller.log(f"[Track KB] Loaded engineering briefing for {detected_track}.")
                                track_ctx = memory.format_track_context(detected_track)
                                if track_ctx:
                                    ctx_parts.append(track_ctx)
                                    controller.log(f"[Memory] Loaded saved track notes for {detected_track}.")
                                if ctx_parts:
                                    await safe_send_client_content(
                                        turns=[types.Content(role="user", parts=[types.Part(text="\n\n".join(ctx_parts))])],
                                        turn_complete=False,
                                    )

                            if snap is None:
                                continue

                            live_sess_t = snap.session_type or bridge.get_current_session_type()
                            is_tt_live = is_time_trial_session(live_sess_t)
                            is_race_live = (
                                bool(live_sess_t)
                                and (not is_practice_or_quali_session(live_sess_t))
                                and (not is_tt_live)
                            )

                            # Only offer Pre-Session Wheel/Pedal Check in Practice or Time Trial (never Race/Sprint/Quali)
                            if (
                                cfg.auto_wheel_check_on_start
                                and not guided_check_offered
                                and snap.active
                                and not snap.paused
                                and snap.on_track
                                and _is_practice_or_tt_session(live_sess_t)
                            ):
                                guided_check_offered = True
                                await _wait_for_straight(4.0)
                                track_str = detected_track or "the circuit"
                                controller.log(
                                    f"[Pre-Session] Car on track at {track_str} ({live_sess_t}) — offering wheel & setup check."
                                )
                                greet = (
                                    f"[PRE-SESSION] {driver_name} just rolled out at {track_str}. "
                                    "Do a brief casual radio check—no 'Welcome to' tour-guide opener—and ask if they "
                                    "want a quick 15-second pedal/wheel check down the straight."
                                )
                                await safe_send_client_content(
                                    turns=types.Content(role="user", parts=[types.Part(text=greet)]), turn_complete=True
                                )

                            # Severe live tyre or brake overheating -> proactive Strategy Desk trigger
                            # Disabled in Time Trial (no tyre/brake wear; carbon brakes normally hit 960-975C)
                            if snap.on_track and not snap.paused and not is_tt_live:
                                if snap.peak_brake_temp_c >= 1020:
                                    sustained_hot_brake_ticks += 1
                                else:
                                    sustained_hot_brake_ticks = 0

                                if snap.peak_tyre_temp_c >= 112:
                                    _maybe_trigger_proactive_strategy(
                                        f"severe tyre overheating ({snap.peak_tyre_temp_c}C)",
                                        detected_track,
                                        live_sess_t,
                                    )
                                elif sustained_hot_brake_ticks >= 2:
                                    _maybe_trigger_proactive_strategy(
                                        f"sustained severe brake overheating ({snap.peak_brake_temp_c}C)",
                                        detected_track,
                                        live_sess_t,
                                    )
                            else:
                                sustained_hot_brake_ticks = 0

                            urgent_cues, normal_cues = alert_monitor.evaluate_categorized(snap)
                            if urgent_cues:
                                combined = " ".join(urgent_cues)
                                controller.log(f"[URGENT] {combined}")
                                await safe_send_client_content(
                                    turns=types.Content(role="user", parts=[types.Part(text=combined)]), turn_complete=True
                                )
                            if normal_cues:
                                if bridge.is_cornering_or_braking():
                                    controller.log("[Alert] Holding non-urgent callout until straight...")
                                    await _wait_for_straight(4.0)
                                combined = " ".join(normal_cues)
                                controller.log(f"[Alert] {combined}")
                                await safe_send_client_content(
                                    turns=types.Content(role="user", parts=[types.Part(text=combined)]), turn_complete=True
                                )

                            # Live mid-lap Race battle cue (60s cooldown, straight-only, Race-only) when entering overtake/DRS window
                            if is_race_live and snap.active and not snap.paused and snap.on_track:
                                live_models_now = (bridge.get_live_race_models().get("models") or {})
                                live_od = live_models_now.get("overtake_defense") or {}
                                cur_od_action = str(live_od.get("action") or "")
                                now_od_ts = time.monotonic()
                                if (
                                    prev_od_action == "clear_air"
                                    and cur_od_action == "overtake"
                                    and (now_od_ts - last_live_overtake_cue_ts) >= 60.0
                                    and not in_rx_turn
                                    and not (controller.mic_mode == "ptt" and ptt_active)
                                    and live_od.get("verdict")
                                ):
                                    last_live_overtake_cue_ts = now_od_ts
                                    await _wait_for_straight(4.0)
                                    if session_alive and not stop_event.is_set() and not in_rx_turn:
                                        battle_cue = (
                                            f"[RACE BATTLE] {live_od['verdict']}. "
                                            "Deliver 1 crisp, urgent pit-wall radio sentence."
                                        )
                                        controller.log(f"[Battle] {battle_cue[:140]}")
                                        await safe_send_client_content(
                                            turns=types.Content(role="user", parts=[types.Part(text=battle_cue)]),
                                            turn_complete=True,
                                        )
                                if cur_od_action:
                                    prev_od_action = cur_od_action
                            else:
                                prev_od_action = ""

                            lap_ev = bridge.pop_completed_lap()
                            if lap_ev is not None:
                                a = lap_ev.get("analysis") or {}
                                sess_t = str(a.get("session_type") or bridge.get_current_session_type() or "")
                                sess_low = sess_t.lower()
                                delta_pb_ms = int(a.get("delta_to_session_pb_ms") or 0)
                                losses = a.get("biggest_losses") or []
                                top_loss = losses[0] if losses else None
                                slip_events = a.get("slip_events") or []
                                rivals = lap_ev.get("rivals") or {}
                                gap_behind = lap_ev.get("gap_behind_s")
                                pos = lap_ev.get("pos")

                                # Update floating HUD 1-line last corner delta
                                if top_loss and int(top_loss.get("loss_ms") or 0) > 0:
                                    z_short = str(top_loss["zone"]).split(" (M")[0]
                                    loss_s = int(top_loss["loss_ms"]) / 1000.0
                                    issue_s = f" ({top_loss['issue']})" if top_loss.get("issue") else ""
                                    controller.update_last_corner_delta(f"{z_short} +{loss_s:.2f}s{issue_s}")
                                elif a.get("is_new_session_pb"):
                                    controller.update_last_corner_delta(f"PB {a.get('lap_time_str', '')}")
                                else:
                                    controller.update_last_corner_delta(
                                        f"L{a.get('lap_num', '')} {format_delta_ms(delta_pb_ms)}"
                                    )

                                # Proactive Strategy Desk triggers on completed valid lap
                                cur_top_zone = str(top_loss.get("zone") or "") if top_loss else ""
                                top_loss_ms = int(top_loss.get("loss_ms") or 0) if top_loss else 0
                                peak_tyre = int(a.get("peak_tyre_temp_c") or 0)
                                peak_brake = int(a.get("peak_brake_temp_c") or 0)
                                if top_loss_ms > 1500:
                                    _maybe_trigger_proactive_strategy(
                                        f"major corner loss at {cur_top_zone} (+{top_loss_ms / 1000.0:.2f}s, {top_loss.get('issue', '')})",
                                        detected_track or str(a.get("track") or ""),
                                        sess_t,
                                        a,
                                    )
                                elif cur_top_zone and cur_top_zone == prev_top_loss_zone and top_loss_ms >= 80:
                                    _maybe_trigger_proactive_strategy(
                                        f"recurring #1 hotspot 2 laps running at {cur_top_zone} ({top_loss.get('issue', '')})",
                                        detected_track or str(a.get("track") or ""),
                                        sess_t,
                                        a,
                                    )
                                elif (not is_time_trial_session(sess_t)) and (peak_tyre >= 112 or peak_brake >= 1020):
                                    _maybe_trigger_proactive_strategy(
                                        f"thermal overheat on lap {a.get('lap_num')} (tyre {peak_tyre}C, brake {peak_brake}C)",
                                        detected_track or str(a.get("track") or ""),
                                        sess_t,
                                        a,
                                    )
                                prev_top_loss_zone = cur_top_zone

                                if cfg.auto_lap_callouts:
                                    slip_part = (
                                        f" Wheel slip: {'; '.join(slip_events[:2])}."
                                        if slip_events
                                        else ""
                                    )
                                    lap_cue = ""
                                    if is_time_trial_session(sess_t):
                                        pb_note = (
                                            "NEW ALL-TIME PB! "
                                            if a.get("is_new_alltime_pb")
                                            else ("NEW SESSION PB. " if a.get("is_new_session_pb") else "")
                                        )
                                        loss_part = (
                                            f" Biggest loss: {top_loss['zone']} (+{top_loss['loss_ms']}ms, apex {top_loss.get('apex_kph')} vs PB {top_loss.get('pb_apex_kph')} km/h, {top_loss['issue']})."
                                            if top_loss and top_loss.get("loss_ms", 0) > 0
                                            else (f" Hotspot: {top_loss['zone']} ({top_loss['issue']})." if top_loss else "")
                                        )
                                        lap_cue = (
                                            f"[LAP COMPLETE - TIME TRIAL] {pb_note}Lap {a.get('lap_num')}: {a.get('lap_time_str')} "
                                            f"(delta PB {format_delta_ms(delta_pb_ms)}; solo Time Trial — never mention P1 or position).{loss_part}{slip_part} "
                                            "Deliver 1 natural pit-wall sentence — vary your phrasing."
                                        )
                                    elif "quali" in sess_low or "shootout" in sess_low or "osq" in sess_low:
                                        if lap_ev.get("driver_status") != 1:
                                            p1_str = rivals.get("p1_best_lap") or "n/a"
                                            loss_part = (
                                                f" Biggest loss: {top_loss['zone']} (+{top_loss['loss_ms']}ms, {top_loss['issue']})."
                                                if top_loss and top_loss.get("loss_ms", 0) > 0
                                                else ""
                                            )
                                            lap_cue = (
                                                f"[LAP COMPLETE - QUALIFYING] Lap {a.get('lap_num')}: {a.get('lap_time_str')} "
                                                f"(P{pos or '?'}, P1={p1_str}, delta PB {format_delta_ms(delta_pb_ms)}).{loss_part}{slip_part} "
                                                "Give a razor-sharp 1-sentence quali readout (Parc Fermé: in-car tweaks only)."
                                            )
                                    elif is_practice_or_quali_session(sess_t):
                                        p1_str = rivals.get("p1_best_lap") or "n/a"
                                        pb_note = (
                                            "NEW ALL-TIME PB! "
                                            if a.get("is_new_alltime_pb")
                                            else ("NEW SESSION PB. " if a.get("is_new_session_pb") else "")
                                        )
                                        loss_part = (
                                            f" Biggest loss: {top_loss['zone']} (+{top_loss['loss_ms']}ms, apex {top_loss.get('apex_kph')} vs PB {top_loss.get('pb_apex_kph')} km/h, {top_loss['issue']})."
                                            if top_loss and top_loss.get("loss_ms", 0) > 0
                                            else (f" Hotspot: {top_loss['zone']} ({top_loss['issue']})." if top_loss else "")
                                        )
                                        lap_cue = (
                                            f"[LAP COMPLETE - PRACTICE] {pb_note}Lap {a.get('lap_num')}: {a.get('lap_time_str')} "
                                            f"(delta PB {format_delta_ms(delta_pb_ms)}, P1={p1_str}).{loss_part}{slip_part} "
                                            "Deliver 1 natural blunt pit-wall sentence — vary phrasing."
                                        )
                                    else:
                                        closing_threat = isinstance(gap_behind, (int, float)) and 0.0 < gap_behind <= 1.5
                                        pace_drop = delta_pb_ms >= 500 and top_loss is not None
                                        live_models = (bridge.get_live_race_models().get("models") or {})
                                        od_model = live_models.get("overtake_defense") or {}
                                        pit_model = live_models.get("pit_strategy") or {}
                                        od_action = str(od_model.get("action") or "")
                                        pit_action = str(pit_model.get("action") or "")
                                        overtake_hunting = od_action == "overtake"
                                        pit_trigger = pit_action in (
                                            "box_now",
                                            "vsc_box",
                                            "box_repair",
                                            "box_weather",
                                            "box_sc_vsc",
                                            "box_wear",
                                            "undercut",
                                            "overcut",
                                        )
                                        if closing_threat or pace_drop or overtake_hunting or pit_trigger:
                                            lap_num = int(a.get("lap_num") or 0)
                                            total_laps = int(lap_ev.get("total_laps") or 0)
                                            laps_rem = max(0, total_laps - lap_num) if total_laps > 0 else None
                                            lap_label = (
                                                f"Lap {lap_num}/{total_laps} ({laps_rem} left)"
                                                if total_laps > 0 and laps_rem is not None
                                                else f"Lap {lap_num}"
                                            )
                                            final_laps_note = (
                                                " (final laps — do NOT call Box unless puncture/severe wing damage)"
                                                if laps_rem is not None and laps_rem <= 2
                                                else ""
                                            )
                                            bits: list[str] = []
                                            if pace_drop and top_loss:
                                                bits.append(
                                                    f"pace dropped {format_delta_ms(delta_pb_ms)} ({top_loss['zone']}: {top_loss['issue']})"
                                                )
                                            if closing_threat:
                                                bits.append(f"car behind at {_format_race_gap(float(gap_behind))}")
                                            if overtake_hunting and od_model.get("verdict"):
                                                bits.append(str(od_model["verdict"]))
                                                last_live_overtake_cue_ts = time.monotonic()
                                                prev_od_action = od_action
                                            if pit_trigger and pit_model.get("verdict"):
                                                bits.append(str(pit_model["verdict"]))
                                            lap_cue = (
                                                f"[LAP COMPLETE - RACE] {lap_label} ({a.get('lap_time_str')}, P{pos or '?'}): "
                                                f"{'; '.join(bits)}.{slip_part}{final_laps_note} Deliver 1 urgent tactical radio sentence."
                                            )

                                    if lap_cue and not in_rx_turn and not (controller.mic_mode == "ptt" and ptt_active):
                                        await _wait_for_straight(4.0)
                                        if session_alive and not stop_event.is_set() and not in_rx_turn:
                                            controller.log(f"[Lap] {lap_cue[:140]}")
                                            await safe_send_client_content(
                                                turns=types.Content(role="user", parts=[types.Part(text=lap_cue)]),
                                                turn_complete=True,
                                            )

                    async def stop_watcher() -> None:
                        await stop_event.wait()

                    tasks = [
                        asyncio.create_task(send_audio(), name="send_audio"),
                        asyncio.create_task(play_audio(), name="play_audio"),
                        asyncio.create_task(action_handler(), name="action_handler"),
                        asyncio.create_task(receive_loop(), name="receive_loop"),
                        asyncio.create_task(alert_watcher(), name="alert_watcher"),
                        asyncio.create_task(stop_watcher(), name="stop_watcher"),
                    ]
                    try:
                        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                    finally:
                        session_alive = False
                        for bg in list(bg_tasks):
                            bg.cancel()
                        if bg_tasks:
                            await asyncio.gather(*list(bg_tasks), return_exceptions=True)
                            bg_tasks.clear()
                    for t in pending:
                        t.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    for t in done:
                        if not t.cancelled():
                            exc = t.exception()
                            if exc is not None:
                                raise exc

                    if not stop_event.is_set():
                        controller.log(f"[{engineer_name}] Session closed by server. Reconnecting...")
            except asyncio.CancelledError:
                break
            except Exception as exc:
                log_runtime_error(err_logger, "Live session disconnected", exc)
                elapsed = time.monotonic() - connected_at
                err_low = str(exc).lower()
                if enable_fast_vad and elapsed < 5.0 and ("1007" in err_low or "realtime" in err_low or "activity" in err_low):
                    enable_fast_vad = False
                    backoff_sec = 1.0
                    controller.log(f"[{engineer_name}] Fast VAD config rejected; falling back to default server VAD.")
                elif (
                    any(tok in err_low for tok in ("1008", "not found", "1007", "invalid", "expired", "resum"))
                    or (used_resume_handle and elapsed < 5.0)
                ):
                    if resume_handle is not None or used_resume_handle is not None:
                        controller.log(f"[{engineer_name}] Cleared expired session handle; starting fresh session.")
                    resume_handle = None
                    backoff_sec = 1.0
                elif elapsed > 15.0:
                    backoff_sec = 2.0

                controller.update_status(radio="Connecting", readiness="Reconnecting")
                controller.log(f"[{engineer_name}] Reconnecting in {backoff_sec:.0f}s after error: {exc}")
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=backoff_sec)
                except asyncio.TimeoutError:
                    pass
                backoff_sec = min(backoff_sec * 2.0, 15.0)
    finally:
        ptt_listener.stop()
        audio_engine.stop()
        last_track = bridge.get_current_track()
        last_session_type = bridge.get_current_session_type()
        standalone_udp_summary = bridge.get_standalone_session_summary()
        await bridge.close()
        session_log_path = controller._session_log_path
        controller.close_session_log()

        # Visible 4-step graceful wrap-up pipeline (streamed into Pit-Wall Activity Log)
        log_rel = f"logs/{session_log_path.name}" if session_log_path is not None else "logs/"
        controller.log(f"[End Session 1/4] Saved session transcript ({log_rel}) and track PBs.")

        # Always persist compact standalone UDP session summary even when Pits n' Giggles is offline
        if standalone_udp_summary is not None:
            s_track = str(standalone_udp_summary.get("track") or last_track or "Unknown")
            s_type = str(standalone_udp_summary.get("session_type") or last_session_type or "Session")
            s_laps = int(standalone_udp_summary.get("lap_count") or 0)
            s_best = str(standalone_udp_summary.get("best_lap_str") or "")
            s_hot = str(standalone_udp_summary.get("top_corner_hotspot") or "")
            summary_bits = [f"{s_laps} timed lap(s)"]
            if s_best:
                summary_bits.append(f"best {s_best}")
            if s_hot:
                summary_bits.append(f"top hotspot: {s_hot}")
            standalone_line = " | ".join(summary_bits)
            try:
                memory.add_session_summary(
                    track=s_track,
                    session_type=s_type,
                    summary=standalone_line,
                    best_lap=s_best,
                    lap_count=s_laps,
                    top_corner_hotspot=s_hot,
                )
                controller.log(
                    f"[End Session 1/4] Logged standalone session ({s_track} {s_type}: {standalone_line}) to driver_memory.json."
                )
            except Exception as exc:
                log_runtime_error(err_logger, "Standalone session summary save failed", exc)

        if cfg.auto_learn_on_exit:
            controller.log("[End Session 2/4] Updating driver_memory.json from saved telemetry...")
            try:
                await run_post_session_learning(
                    api_key=cfg.api_key,
                    model=cfg.strategy_model,
                    memory=memory,
                    png_data_dir=cfg.png_data_dir,
                    driver_name=driver_name,
                    force=False,
                    fallback_track=last_track,
                    fallback_session_type=last_session_type,
                )
            except Exception as exc:
                log_runtime_error(err_logger, "Auto post-session learning failed", exc)
                controller.log(f"[End Session 2/4] Learning skipped ({exc}).")

            controller.log(f"[End Session 3/4] Evolving {engineer_name}'s chemistry in persona.md...")
            try:
                await evolve_persona_after_session(
                    api_key=cfg.api_key,
                    model=cfg.strategy_model,
                    persona_path=cfg.persona_path,
                    session_log_path=session_log_path,
                    engineer_name=engineer_name,
                    driver_name=driver_name,
                )
            except Exception as exc:
                log_runtime_error(err_logger, "Auto persona evolution failed", exc)
                controller.log(f"[End Session 3/4] Persona chemistry update skipped ({exc}).")
        else:
            controller.log("[End Session 2/4] Auto-learning disabled (AUTO_LEARN_ON_EXIT=false).")
            controller.log("[End Session 3/4] Persona evolution skipped (AUTO_LEARN_ON_EXIT=false).")

        pending_cnt = len(factory_queue.pending_tickets())
        if getattr(sys, "frozen", False):
            controller.log(
                f"[End Session 4/4] {factory_name} factory auto-patching skipped in compiled .exe build."
            )
        else:
            controller.log(f"[End Session 4/4] Checking {factory_name} factory queue ({pending_cnt} pending)...")
        if cfg.auto_factory_on_exit and pending_cnt > 0 and not getattr(sys, "frozen", False):
            try:
                await run_factory_workflow(
                    api_key=cfg.api_key,
                    model=cfg.strategy_model,
                    project_dir=cfg.project_dir,
                    queue=factory_queue,
                    backups=backups,
                    agy_cmd=cfg.agy_cmd,
                    factory_name=factory_name,
                    engineer_name=engineer_name,
                    launch_cmd=True,
                )
                controller.update_status(pending_tickets=len(factory_queue.pending_tickets()))
            except Exception as exc:
                log_runtime_error(err_logger, "Auto factory workflow failed", exc)
                controller.log(f"[End Session 4/4] {factory_name} factory run failed ({exc}).")

        controller.mark_session_saved()
        controller.log("[End Session] All files saved cleanly. You may now close this window.")


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def main() -> None:
    if getattr(sys, "frozen", False):
        if sys.stdout is None:
            sys.stdout = open(os.devnull, "w", encoding="utf-8")
        if sys.stderr is None:
            sys.stderr = open(os.devnull, "w", encoding="utf-8")

    env_path = PROJECT_DIR / ".env"
    example_path = PROJECT_DIR / ".env.example"
    err_logger = setup_error_logger(PROJECT_DIR)

    def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:
            return
        if args.exc_value is not None:
            log_runtime_error(
                err_logger,
                f"Unhandled exception in thread '{getattr(args.thread, 'name', 'unknown')}'",
                args.exc_value,
            )

    threading.excepthook = _thread_excepthook

    parser = argparse.ArgumentParser(description="F1 25 Two-Engineer Pit-Wall (Elena) + Factory (Marco)")
    parser.add_argument("--headless", action="store_true", help="Run terminal-only without the Pit-Wall Control Window")
    parser.add_argument("--test", action="store_true", help="Run full Pre-Flight Self-Test and exit")
    parser.add_argument("--udp-test", action="store_true", help="Run offline synthetic F1 25 UDP & micro-sector self-test")
    parser.add_argument("--learn", action="store_true", help="Summarize latest Pits n' Giggles session into driver_memory.json")
    parser.add_argument("--factory", action="store_true", help="Run Factory Systems Engineer on pending factory_queue.json tickets")
    parser.add_argument("--rollback", action="store_true", help="Restore the latest snapshot from .backups/")
    parser.add_argument("--mark-factory-applied", action="store_true", help="Mark pending factory tickets as applied")
    parser.add_argument("--debrief", type=str, default="", help="Run a quick text strategy/debrief query and exit")
    args = parser.parse_args()

    is_normal_gui_launch = not (
        args.headless
        or args.test
        or args.udp_test
        or args.learn
        or args.factory
        or args.rollback
        or args.mark_factory_applied
        or args.debrief
    )
    if is_normal_gui_launch and needs_first_run_setup(env_path):
        from ui_panel import run_first_run_wizard

        if not run_first_run_wizard(env_path, example_path):
            print("Setup cancelled.")
            sys.exit(0)

    cfg = load_config(PROJECT_DIR, sync_env=True)
    backups = BackupManager(cfg.project_dir)
    factory_queue = FactoryTicketQueue(cfg.queue_path)

    if args.rollback:
        ok, msg = backups.rollback_latest()
        print(f"[{cfg.factory_engineer_name}] {msg}")
        sys.exit(0 if ok else 1)

    if args.mark_factory_applied:
        count = factory_queue.mark_applied()
        print(f"[{cfg.factory_engineer_name}] Marked {count} ticket(s) as applied in {factory_queue.path.name}.")
        sys.exit(0)

    if args.udp_test:
        passed = asyncio.run(run_udp_self_test())
        sys.exit(0 if passed else 1)

    if not cfg.api_key or cfg.api_key.lower() in PLACEHOLDER_KEYS:
        print("Error: GEMINI_API_KEY is missing. Launch without --headless for First-Run Setup or edit .env.")
        sys.exit(1)

    memory = DriverMemoryStore(cfg.memory_path)
    pb_store = TrackPBStore(cfg.track_pbs_path)

    try:
        if args.factory:
            if getattr(sys, "frozen", False):
                print(f"[{cfg.factory_engineer_name}] Factory source patching is unavailable in compiled .exe builds.")
                sys.exit(0)
            asyncio.run(
                run_factory_workflow(
                    api_key=cfg.api_key,
                    model=cfg.strategy_model,
                    project_dir=cfg.project_dir,
                    queue=factory_queue,
                    backups=backups,
                    agy_cmd=cfg.agy_cmd,
                    factory_name=cfg.factory_engineer_name,
                    engineer_name=cfg.engineer_name,
                    launch_cmd=True,
                )
            )
        elif args.learn:
            asyncio.run(
                run_post_session_learning(
                    api_key=cfg.api_key,
                    model=cfg.strategy_model,
                    memory=memory,
                    png_data_dir=cfg.png_data_dir,
                    driver_name=cfg.driver_name,
                    force=True,
                )
            )
        elif args.debrief:
            print(asyncio.run(consult_strategy_helper(cfg.api_key, cfg.strategy_model, args.debrief)))
        elif args.test:
            gemini_tools = build_gemini_tools(cfg.enable_strategy_helper, driver_name=cfg.driver_name)
            system_instruction = build_system_instruction(
                memory,
                cfg.persona_path,
                engineer_name=cfg.engineer_name,
                factory_name=cfg.factory_engineer_name,
                driver_name=cfg.driver_name,
            )
            passed = asyncio.run(
                run_self_test(
                    cfg=cfg,
                    memory=memory,
                    pb_store=pb_store,
                    factory_queue=factory_queue,
                    backups=backups,
                    gemini_tools=gemini_tools,
                    system_instruction=system_instruction,
                    make_live_config_fn=make_live_config,
                    get_enriched_memory_fn=get_enriched_driver_memory,
                )
            )
            sys.exit(0 if passed else 1)
        else:
            controller = EngineerController(
                driver_name=cfg.driver_name,
                engineer_name=cfg.engineer_name,
                factory_name=cfg.factory_engineer_name,
                udp_port=cfg.udp_port,
                mic_mode=cfg.mic_mode,
                ptt_binding=cfg.ptt_binding,
                in_dev=cfg.in_dev,
                out_dev=cfg.out_dev,
                playback_gain=cfg.playback_gain,
                factory_queue=factory_queue,
            )
            engineer_kwargs = dict(
                cfg=cfg,
                controller=controller,
                memory=memory,
                pb_store=pb_store,
                factory_queue=factory_queue,
                backups=backups,
                err_logger=err_logger,
            )
            if args.headless:
                asyncio.run(run_engineer(**engineer_kwargs))
            else:
                from ui_panel import PitWallControlPanel

                worker_exc: list[BaseException] = []

                def _bg_worker() -> None:
                    try:
                        asyncio.run(run_engineer(**engineer_kwargs))
                    except BaseException as exc:
                        log_runtime_error(err_logger, "Background engineer thread error", exc)
                        worker_exc.append(exc)
                    finally:
                        controller.running = False

                bg_thread = threading.Thread(target=_bg_worker, name="elena-live-loop", daemon=True)
                bg_thread.start()

                panel = PitWallControlPanel(controller, cfg.project_dir)
                panel.run()
                bg_thread.join(timeout=25.0)
                if worker_exc:
                    raise worker_exc[0]
    except KeyboardInterrupt:
        print(f"\n[{cfg.engineer_name}] Radio offline.")
    except Exception as exc:
        log_runtime_error(err_logger, "Uncaught top-level exception", exc)
        raise


if __name__ == "__main__":
    main()
