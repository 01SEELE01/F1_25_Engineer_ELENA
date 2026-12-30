"""Real-time Gemini Live session runner, MicGate, and task supervision for ELENA.

Extracted from main.py during Audit Phase 5 (Step 6).
Architectural invariant: this module must NEVER import `main`.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from google import genai
from google.genai import errors
from google.genai import types
import numpy as np

from alerts import ProactiveAlertMonitor
from audio_engine import (
    CHUNK_SAMPLES,
    PLAY_SLICE_BYTES,
    TX_OFF_BEEP,
    TX_ON_BEEP,
    AudioEngine,
    RadioAudioFX,
    capture_primary_screen_jpeg,
    resolve_rx_start_beep,
)
from config import APP_VERSION_LABEL, AppConfig
from factory_engineer import (
    BackupManager,
    FactoryTicketQueue,
    log_runtime_error,
    run_factory_workflow,
)
from live.tools import (
    ToolContext,
    ToolResponseBatcher,
    build_gemini_tools,
    cancel_all_tool_tasks,
    process_live_tool_events,
)
from llm_helpers import (
    consult_strategy_helper,
    load_persona_instruction,
)
from memory_store import (
    DriverMemoryStore,
    TrackPBStore,
    canonicalize_track,
)
from micro_sectors import format_delta_ms
from race_models import format_gap_spoken
from speech import Priority, SpeechArbiter
from state import Session
from telemetry_client import (
    TelemetryBridge,
    compact_json,
    is_parc_ferme_session,
    is_practice_or_quali_session,
    is_time_trial_session,
)
from track_knowledge import get_track_briefing
from wheel_input import UnifiedPTTListener

PROACTIVE_STRATEGY_COOLDOWN_SEC = 90.0
PROACTIVE_THERMAL_STRATEGY_COOLDOWN_SEC = 180.0
AUTO_TYRE_SUSTAINED_OVERHEAT_C = 122
AUTO_TYRE_CRITICAL_PEAK_C = 125
AUTO_BRAKE_OVERHEAT_C = 1020


# ---------------------------------------------------------------------------
# Gemini Live System Instruction, Config & Pure Session Helpers
# ---------------------------------------------------------------------------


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


def _is_practice_or_tt_session(session_type: str) -> bool:
    """True ONLY for Practice (P1/P2/P3/Short P) or Time Trial — never Race, Sprint, or Qualifying."""
    low = (session_type or "").strip().lower()
    if not low or low == "unknown":
        return False
    if is_time_trial_session(low):
        return True
    return low in ("p1", "p2", "p3", "short p") or "practice" in low


def classify_session(session_type: str) -> str:
    """Classify a session name via `state.Session.from_name` (single source of truth)."""
    sess = Session.from_name(session_type)
    if sess is Session.UNKNOWN:
        return "race"
    return sess.value


def _alert_cue_key(text: str) -> str:
    """Map an alert text to a stable deduplicating SpeechArbiter key."""
    low = text.lower()
    if "red flag" in low:
        return "race:red_flag"
    if "virtual safety car" in low:
        return "race:vsc"
    if "safety car" in low:
        return "race:safety_car"
    if "yellow flag" in low:
        return "race:yellow_flag"
    if "blue flag" in low:
        return "race:blue_flag"
    if "blister" in low:
        return "race:blister"
    if "mechanical fault" in low or "drs fault" in low or "ers fault" in low or "gearbox damage" in low or "engine damage" in low:
        return "race:mech_fault"
    if "aero damage" in low or "wing" in low or "floor" in low:
        return "race:aero_damage"
    if "rain" in low or "weather" in low or "drying" in low:
        return "race:weather"
    if "tyre wear" in low:
        return "race:tyre_wear"
    if "fuel margin" in low:
        return "race:fuel"
    return "race:alert"


_TRACK_LIMIT_INFRINGEMENTS = frozenset({7, 8, 9, 24, 25, 26, 27, 28})


class RaceEventDispatcher:
    """Routes structured Packet 3 racecraft events through `SpeechArbiter`.

    Enforces global session/pause/on-track suppression, session-type gating,
    fastest-lap cooldown and deduplication, and SC/Red Flag DRSD de-duplication.
    """

    FASTEST_LAP_COOLDOWN_S: float = 60.0
    SC_DRSD_SUPPRESS_WINDOW_S: float = 20.0

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._last_ftlp_ts: float | None = None
        self._last_ftlp_sig: tuple[int | None, float | None] | None = None
        self._last_sc_alert_ts: float | None = None
        self._last_red_flag_alert_ts: float | None = None

    def reset(self) -> None:
        self._last_ftlp_ts = None
        self._last_ftlp_sig = None
        self._last_sc_alert_ts = None
        self._last_red_flag_alert_ts = None

    def note_safety_alert(self, *, safety_car: bool = False, red_flag: bool = False) -> None:
        now = self._clock()
        if safety_car:
            self._last_sc_alert_ts = now
        if red_flag:
            self._last_red_flag_alert_ts = now

    def process(
        self,
        events: list[dict[str, Any]],
        arbiter: SpeechArbiter,
        *,
        session_type: str,
        session_ended: bool,
        paused: bool,
        on_track: bool,
        log: Callable[[str], None] | None = None,
    ) -> list[str]:
        """Convert structured Packet 3 event records into SpeechArbiter cues."""
        if not events or session_ended or paused or not on_track:
            return []

        sess = Session.from_name(session_type)
        is_race = sess is Session.RACE
        now = self._clock()
        submitted_keys: list[str] = []

        for ev in events:
            code = str(ev.get("code") or "")
            if code == "DRSE":
                if not is_race:
                    continue
                cue = "[RACE EVENT] DRS is now enabled. Give a brief pit-wall callout."
                if log:
                    log(f"[Event] {cue}")
                arbiter.submit(cue, Priority.ALERT, ttl_s=10.0, key="race:drs")
                submitted_keys.append("race:drs")

            elif code == "DRSD":
                if not is_race:
                    continue
                reason_id = ev.get("reason_id")
                if (
                    reason_id == 1
                    and self._last_sc_alert_ts is not None
                    and (now - self._last_sc_alert_ts) <= self.SC_DRSD_SUPPRESS_WINDOW_S
                ):
                    continue
                if (
                    reason_id == 2
                    and self._last_red_flag_alert_ts is not None
                    and (now - self._last_red_flag_alert_ts) <= self.SC_DRSD_SUPPRESS_WINDOW_S
                ):
                    continue
                reason = str(ev.get("reason") or "track conditions")
                cue = f"[RACE EVENT] DRS disabled ({reason}). Inform the driver briefly."
                if log:
                    log(f"[Event] {cue}")
                arbiter.submit(cue, Priority.ALERT, ttl_s=10.0, key="race:drs")
                submitted_keys.append("race:drs")

            elif code == "PENA":
                if not ev.get("is_player"):
                    continue
                if sess in (Session.TIME_TRIAL, Session.UNKNOWN):
                    continue
                p_type = int(ev.get("penalty_type", -1))
                i_type = int(ev.get("infringement_type", -1))
                time_s = ev.get("time_s")
                inf_lbl = str(ev.get("infringement_label") or "")

                if p_type == 5:
                    if i_type in _TRACK_LIMIT_INFRINGEMENTS:
                        desc = "Track-limits warning"
                    else:
                        desc = f"Stewards warning ({inf_lbl})" if inf_lbl else "Stewards warning"
                elif p_type == 4:
                    desc = f"{time_s}-second time penalty" if time_s else "Time penalty"
                elif p_type == 0:
                    desc = "Drive-through penalty"
                elif p_type == 1:
                    desc = f"{time_s}-second stop-go penalty" if time_s else "Stop-go penalty"
                elif p_type == 2:
                    desc = "Grid penalty"
                elif p_type == 6:
                    desc = "Disqualification"
                else:
                    desc = str(ev.get("penalty_label") or "Stewards penalty")

                reason_part = f" for {inf_lbl}" if (inf_lbl and p_type != 5) else ""
                cue = f"[RACE EVENT] {desc}{reason_part}. Give a crisp 1-sentence radio update."
                if log:
                    log(f"[Event] {cue}")
                arbiter.submit(cue, Priority.ALERT, ttl_s=15.0, key="race:penalty")
                submitted_keys.append("race:penalty")

            elif code == "RTMT":
                if not is_race or not ev.get("ahead_of_player"):
                    continue
                driver = str(ev.get("driver") or "Car ahead")
                r_pos = ev.get("rival_pos")
                pos_txt = f" (P{r_pos})" if r_pos else ""
                cue = f"[RACE EVENT] {driver}{pos_txt} ahead of you has retired from the race. Inform the driver briefly."
                if log:
                    log(f"[Event] {cue}")
                arbiter.submit(cue, Priority.CHATTER, ttl_s=12.0, key="race:retirement")
                submitted_keys.append("race:retirement")

            elif code == "TMPT":
                if not is_race or not ev.get("is_teammate", True):
                    continue
                driver = str(ev.get("driver") or "").strip()
                who = f"Teammate ({driver})" if driver else "Your teammate"
                cue = f"[RACE EVENT] {who} is entering the pits. Give a brief pit-wall note."
                if log:
                    log(f"[Event] {cue}")
                arbiter.submit(cue, Priority.CHATTER, ttl_s=10.0, key="race:teammate_pit")
                submitted_keys.append("race:teammate_pit")

            elif code == "FTLP":
                if not is_race:
                    continue
                sig = (ev.get("vehicle_idx"), ev.get("lap_time_s"))
                if sig == self._last_ftlp_sig:
                    continue
                if self._last_ftlp_ts is not None and (now - self._last_ftlp_ts) < self.FASTEST_LAP_COOLDOWN_S:
                    continue
                self._last_ftlp_ts = now
                self._last_ftlp_sig = sig
                driver = str(ev.get("driver") or "A rival")
                lap_str = str(ev.get("lap_time_str") or f"{ev.get('lap_time_s')}s")
                cue = f"[RACE EVENT] New fastest lap set by {driver}: {lap_str}. Give a brief radio note."
                if log:
                    log(f"[Event] {cue}")
                arbiter.submit(cue, Priority.CHATTER, ttl_s=10.0, key="race:fastest_lap")
                submitted_keys.append("race:fastest_lap")

            elif code in ("DTSV", "SGSV"):
                if not is_race or not ev.get("is_player"):
                    continue
                if code == "DTSV":
                    desc = "Drive-through penalty served"
                else:
                    stop_s = ev.get("stop_time_s")
                    if stop_s is not None:
                        stop_txt = f"{stop_s:g}"
                        desc = f"{stop_txt}-second stop-go penalty served"
                    else:
                        desc = "Stop-go penalty served"
                cue = f"[RACE EVENT] {desc}. Confirm cleanly in one short radio sentence."
                if log:
                    log(f"[Event] {cue}")
                arbiter.submit(cue, Priority.CHATTER, ttl_s=10.0, key="race:penalty_served")
                submitted_keys.append("race:penalty_served")

        return submitted_keys


def handle_race_lifecycle_transition(
    arbiter: SpeechArbiter,
    *,
    prev_session_ended: bool,
    session_ended: bool,
    session_type: str,
    position: int | None = None,
) -> bool:
    """Submit exactly one race-end sign-off on False -> True transition during a Race."""
    if session_ended and not prev_session_ended and classify_session(session_type) == "race":
        arbiter.clear_namespace("race:")
        pos_part = f" Final position: P{position}." if position else ""
        arbiter.submit(
            f"[SESSION END] Chequered flag / race finished.{pos_part} "
            "Deliver 1 brief post-race sign-off with the final position and stop in-race callouts.",
            Priority.CHATTER,
            ttl_s=20.0,
            key="race:session_end",
        )
    return bool(session_ended)


def should_trigger_proactive_strategy(
    *,
    session_type: str,
    session_ended: bool,
    now_ts: float,
    last_trigger_ts: float,
    is_thermal: bool = False,
    peak_tyre_c: int = 0,
    sustained_hot_tyre_ticks: int = 0,
    peak_brake_c: int = 0,
    sustained_hot_brake_ticks: int = 0,
) -> bool:
    """Strictly gate all `[Strategy Desk][Auto]` triggers to active Race sessions.

    - Rejects Qualifying (Q1/Q2/Q3/Short Q/OSQ/Shootout), Practice, Time Trial, Unknown,
      and ended sessions (`session_ended=True`).
    - For thermal triggers, requires `>= 180.0s` cooldown since `last_trigger_ts` and
      either `peak_tyre_c >= 125`, (`peak_tyre_c >= 122` and `sustained_hot_tyre_ticks >= 2`),
      or (`peak_brake_c >= 1020` and `sustained_hot_brake_ticks >= 2`).
    """
    if session_ended or Session.from_name(session_type) is not Session.RACE:
        return False
    cooldown = PROACTIVE_THERMAL_STRATEGY_COOLDOWN_SEC if is_thermal else PROACTIVE_STRATEGY_COOLDOWN_SEC
    if last_trigger_ts > 0.0 and (now_ts - last_trigger_ts) < cooldown:
        return False
    if is_thermal:
        tyre_hot = (peak_tyre_c >= AUTO_TYRE_CRITICAL_PEAK_C) or (
            peak_tyre_c >= AUTO_TYRE_SUSTAINED_OVERHEAT_C and sustained_hot_tyre_ticks >= 2
        )
        brake_hot = peak_brake_c >= AUTO_BRAKE_OVERHEAT_C and sustained_hot_brake_ticks >= 2
        return tyre_hot or brake_hot
    return True


def _format_race_gap(gap_s: float) -> str:
    """Format closing race gaps via shared `format_gap_spoken` plus gearbox-proximity cue."""
    base = format_gap_spoken(gap_s)
    if not base:
        return f"{gap_s:.1f}s"
    tenths = int(round(gap_s * 10.0))
    if tenths <= 3 and base.endswith(")"):
        return f"{base[:-1]} — right on your gearbox)"
    return base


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


# ---------------------------------------------------------------------------
# Background Task Supervision
# ---------------------------------------------------------------------------


async def supervise(
    name: str,
    job: Callable[[], Awaitable[Any]],
    stop_event: asyncio.Event | None = None,
    backoff_s: float = 1.0,
    log: Callable[[str], None] | None = None,
) -> None:
    """Run an async background job and restart it on unexpected exceptions.

    - Returns cleanly if `job()` returns normally or `stop_event` is set.
    - Always re-raises `asyncio.CancelledError` immediately (never swallows cancellation).
    - On any other `Exception`, logs the error with `name` and restarts after `backoff_s`
      so a background loop bug cannot tear down Elena's live voice WebSocket session.
    """
    delay = max(0.0, float(backoff_s))
    while stop_event is None or not stop_event.is_set():
        try:
            await job()
            return
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if log is not None:
                try:
                    log(f"[Supervise] Task '{name}' crashed: {exc!r} — restarting in {delay:.2f}s.")
                except Exception:
                    pass
            if stop_event is not None and stop_event.is_set():
                return
            if stop_event is not None:
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=delay)
                    return
                except asyncio.TimeoutError:
                    pass
            elif delay > 0.0:
                await asyncio.sleep(delay)


# ---------------------------------------------------------------------------
# Stateful Half-Duplex Echo Gate & PTT/VAD Driver-Talking Tracker
# ---------------------------------------------------------------------------


class MicGate:
    """Owns PTT + VAD `driver_talking` gating and half-duplex speaker echo tail."""

    def __init__(
        self,
        *,
        initial_mode: str,
        open_mic_echo_gate: bool,
        echo_gate_tail_ms: int,
        arbiter: SpeechArbiter,
        out_queue: asyncio.Queue[Any],
        vad_rms_threshold: float = 0.015,
        vad_release_sec: float = 0.70,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.mic_mode: str = "vad" if initial_mode == "vad" else "ptt"
        self.open_mic_echo_gate: bool = bool(open_mic_echo_gate)
        self.echo_gate_tail_sec: float = max(0, int(echo_gate_tail_ms)) / 1000.0
        self.vad_rms_threshold: float = float(vad_rms_threshold)
        self.vad_release_sec: float = float(vad_release_sec)
        self._arbiter = arbiter
        self._out_queue = out_queue
        self._clock = clock

        self.in_rx_turn: bool = False
        self.playing_audio: bool = False
        self.last_playback_end_mono: float = 0.0
        self.echo_gate_was_closed: bool = False
        self.ptt_active: bool = self.mic_mode != "ptt"
        self.ptt_override_active: bool = False
        self.ptt_held: bool = False
        self.vad_speech_active: bool = False
        self.last_vad_voice_ts: float = 0.0

    def sync_driver_talking(self) -> None:
        self._arbiter.driver_talking = self.ptt_held or self.vad_speech_active

    def set_vad_active(self, active: bool) -> None:
        if self.vad_speech_active != active:
            self.vad_speech_active = active
            self.sync_driver_talking()

    def expire_vad_if_silent(self) -> None:
        if self.mic_mode == "vad" and self.vad_speech_active:
            if (self._clock() - self.last_vad_voice_ts) >= self.vad_release_sec:
                self.set_vad_active(False)

    def is_echo_gated(self) -> bool:
        if self.mic_mode != "vad" or not self.open_mic_echo_gate or self.ptt_override_active:
            return False
        if self.in_rx_turn or self.playing_audio or not self._out_queue.empty():
            return True
        return (self._clock() - self.last_playback_end_mono) < self.echo_gate_tail_sec

    def on_ptt_press(self) -> None:
        self.ptt_override_active = True
        self.ptt_active = True
        self.ptt_held = True
        self.sync_driver_talking()
        self.last_playback_end_mono = 0.0
        self.playing_audio = False

    def on_ptt_release(self) -> bool:
        """Update state on PTT release. Returns True if in PTT mode (TX ended)."""
        self.ptt_override_active = False
        self.ptt_held = False
        self.sync_driver_talking()
        if self.mic_mode == "ptt":
            self.ptt_active = False
            return True
        return False

    def on_mode_changed(self, new_mode: str) -> None:
        self.mic_mode = "vad" if new_mode == "vad" else "ptt"
        self.ptt_override_active = False
        self.ptt_held = False
        self.vad_speech_active = False
        self.sync_driver_talking()
        self.ptt_active = self.mic_mode != "ptt"

    def process_mic_rms(self, rms: float, *, muted: bool) -> tuple[bool, bool]:
        """Evaluate an incoming mic frame's RMS.

        Returns `(should_enqueue, drain_first)`.
        """
        if muted or not self.ptt_active:
            if self.vad_speech_active:
                self.set_vad_active(False)
            return False, False
        if self.is_echo_gated():
            self.echo_gate_was_closed = True
            if self.vad_speech_active:
                self.set_vad_active(False)
            return False, False
        if self.mic_mode == "vad":
            now_v = self._clock()
            if rms >= self.vad_rms_threshold:
                self.last_vad_voice_ts = now_v
                if not self.vad_speech_active:
                    self.set_vad_active(True)
            elif self.vad_speech_active and (now_v - self.last_vad_voice_ts) >= self.vad_release_sec:
                self.set_vad_active(False)
        drain_first = self.echo_gate_was_closed
        if drain_first:
            self.echo_gate_was_closed = False
        return True, drain_first

    def reset_for_connection(self) -> None:
        self.in_rx_turn = False
        self.playing_audio = False


# ---------------------------------------------------------------------------
# Live Session Runner
# ---------------------------------------------------------------------------


class LiveSessionRunner:
    """Owns the Gemini Live connect/reconnect loop, audio transport, and supervised watchers."""

    def __init__(
        self,
        *,
        cfg: AppConfig,
        controller: Any,
        memory: DriverMemoryStore,
        pb_store: TrackPBStore,
        factory_queue: FactoryTicketQueue,
        backups: BackupManager,
        err_logger: Any,
        post_session: Any = None,
        bridge_cls: Any = TelemetryBridge,
        ptt_listener_cls: Any = UnifiedPTTListener,
        audio_engine_cls: Any = AudioEngine,
        client_cls: Any = genai.Client,
        rx_beep_resolver: Callable[[Path], tuple[bytes, str]] = resolve_rx_start_beep,
        supervise_backoff_s: float = 1.0,
    ):
        self.cfg = cfg
        self.controller = controller
        self.memory = memory
        self.pb_store = pb_store
        self.factory_queue = factory_queue
        self.backups = backups
        self.err_logger = err_logger
        self.post_session = post_session
        self.bridge_cls = bridge_cls
        self.ptt_listener_cls = ptt_listener_cls
        self.audio_engine_cls = audio_engine_cls
        self.client_cls = client_cls
        self.rx_beep_resolver = rx_beep_resolver
        self.supervise_backoff_s = supervise_backoff_s

    async def run(self) -> None:
        cfg = self.cfg
        controller = self.controller
        memory = self.memory
        pb_store = self.pb_store
        factory_queue = self.factory_queue
        backups = self.backups
        err_logger = self.err_logger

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

        bridge = self.bridge_cls(
            mcp_url=cfg.mcp_url,
            udp_enabled=cfg.udp_enabled,
            udp_host=cfg.udp_host,
            udp_port=cfg.udp_port,
            pb_store=pb_store,
        )
        mcp_ok, mcp_tools, mcp_err = await bridge.start()
        if mcp_ok:
            controller.log(
                f"[Telemetry] Connected to Pits n' Giggles MCP ({bridge.mcp.endpoint_url}) -> {len(mcp_tools)} tools."
            )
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
        rx_start_beep_pcm, rx_beep_source = self.rx_beep_resolver(cfg.project_dir)
        controller.log(f"[Radio] Incoming cue ready: {rx_beep_source}.")

        preempted_turn_pending = False

        # Single shared SpeechArbiter bound dynamically to the active Live session
        active_send_cb: Any = None
        active_interrupt_cb: Any = None

        async def _arbiter_send(text: str) -> None:
            if active_send_cb is None:
                raise RuntimeError("No active live session for speech dispatch.")
            sent_ok = await active_send_cb(text)
            if not sent_ok:
                raise RuntimeError("Live session unavailable for speech dispatch.")

        async def _arbiter_interrupt() -> None:
            if active_interrupt_cb is not None:
                await active_interrupt_cb()

        arbiter = SpeechArbiter(
            _arbiter_send,
            on_straight=lambda: not bridge.is_cornering_or_braking(),
            interrupt=_arbiter_interrupt,
        )
        mic_gate = MicGate(
            initial_mode=controller.mic_mode,
            open_mic_echo_gate=cfg.open_mic_echo_gate,
            echo_gate_tail_ms=cfg.echo_gate_tail_ms,
            arbiter=arbiter,
            out_queue=out_queue,
        )

        def _enqueue_mic_frame(pcm: bytes, drain_first: bool) -> None:
            if drain_first:
                _drain_queue(mic_queue)
            _put_drop_oldest(mic_queue, pcm)

        def _on_ptt_press() -> None:
            mic_gate.on_ptt_press()

            def _start_tx() -> None:
                barge_in_event.set()
                _drain_queue(out_queue)
                _drain_queue(mic_queue)
                arbiter.turn_finished()
                if cfg.radio_beep:
                    _put_drop_oldest(out_queue, (TX_ON_BEEP, False))

            loop.call_soon_threadsafe(_start_tx)
            controller.update_status(radio="TX")
            controller.log(
                "[RADIO] PTT OVERRIDE ON (echo gate bypassed)"
                if controller.mic_mode == "vad"
                else "[RADIO] TX ON (talking...)"
            )

        def _on_ptt_release() -> None:
            if mic_gate.on_ptt_release():
                if cfg.radio_beep:
                    loop.call_soon_threadsafe(_put_drop_oldest, out_queue, (TX_OFF_BEEP, False))
                loop.call_soon_threadsafe(_put_drop_oldest, mic_queue, None)
                controller.log("[RADIO] TX OFF")
            controller.update_status(radio="Online")

        ptt_listener = self.ptt_listener_cls(controller.ptt_binding, _on_ptt_press, _on_ptt_release)
        ptt_listener.set_enabled(True)

        def _on_mode_changed(new_mode: str) -> None:
            mic_gate.on_mode_changed(new_mode)
            controller.update_status(radio="Online")

        last_mic_err_ts = 0.0

        def mic_callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            nonlocal last_mic_err_ts
            try:
                rms = float(np.sqrt(np.mean(indata.astype(np.float32) ** 2))) / 32768.0
                controller.update_mic_level(rms)
                should_enqueue, drain_first = mic_gate.process_mic_rms(rms, muted=controller.muted)
                if not should_enqueue:
                    return
                if not loop.is_closed():
                    loop.call_soon_threadsafe(_enqueue_mic_frame, indata.tobytes(), drain_first)
            except Exception as mic_exc:
                now_m = time.monotonic()
                if (now_m - last_mic_err_ts) >= 5.0:
                    last_mic_err_ts = now_m
                    log_runtime_error(err_logger, "Mic audio callback error", mic_exc)

        audio_engine = self.audio_engine_cls(
            controller.in_dev,
            controller.out_dev,
            mic_callback,
            playback_gain=controller.playback_gain,
            output_level_cb=controller.update_output_level,
        )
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

        client = self.client_cls(api_key=cfg.api_key, http_options={"api_version": "v1beta"})
        alert_monitor = ProactiveAlertMonitor(cooldown_sec=cfg.alert_cooldown_sec)
        backoff_sec = 2.0
        guided_check_offered = False
        startup_preflight_done = False
        resume_handle: str | None = None
        enable_fast_vad = True
        silence_keepalive = bytes(CHUNK_SAMPLES * 2)
        mic_physical_ok = controller.evaluate_mic_health()

        def _supervise_log(msg: str) -> None:
            controller.log(msg)
            log_runtime_error(err_logger, msg, RuntimeError(msg))

        try:
            ptt_listener.start()
            audio_engine.start()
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
                        conn_stop = asyncio.Event()
                        last_ws_tx = time.monotonic()
                        mic_gate.reset_for_connection()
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
                                    if (time.monotonic() - last_ws_tx) >= 24.0 and not mic_gate.in_rx_turn:
                                        await safe_send_realtime(
                                            audio=types.Blob(data=silence_keepalive, mime_type="audio/pcm;rate=16000")
                                        )
                                    continue
                                if item is None:
                                    await safe_send_realtime(audio_stream_end=True)
                                elif not mic_gate.is_echo_gated():
                                    await safe_send_realtime(audio=types.Blob(data=item, mime_type="audio/pcm;rate=16000"))

                        async def playback_loop() -> None:
                            while session_alive and not stop_event.is_set():
                                audio_bytes, apply_fx = await out_queue.get()
                                barge_in_event.clear()
                                processed = radio_fx.process(audio_bytes) if apply_fx else audio_bytes
                                mic_gate.playing_audio = True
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
                                        mic_gate.last_playback_end_mono = time.monotonic()
                                finally:
                                    mic_gate.playing_audio = False
                                    if out_queue.empty():
                                        controller.update_output_level(0.0)

                        async def _dispatch_speech_cue(text: str) -> bool:
                            return await safe_send_client_content(
                                turns=types.Content(role="user", parts=[types.Part(text=text)]),
                                turn_complete=True,
                            )

                        async def _interrupt_active_output() -> None:
                            nonlocal preempted_turn_pending
                            barge_in_event.set()
                            _drain_queue(out_queue)
                            radio_fx.reset()
                            controller.update_output_level(0.0)
                            if mic_gate.in_rx_turn:
                                preempted_turn_pending = True
                                mic_gate.in_rx_turn = False
                            for _ in range(8):
                                if not mic_gate.playing_audio:
                                    break
                                await asyncio.sleep(0.01)

                        active_send_cb = _dispatch_speech_cue
                        active_interrupt_cb = _interrupt_active_output
                        arbiter.turn_finished()

                        async def arbiter_pump() -> None:
                            while session_alive and not conn_stop.is_set() and not stop_event.is_set():
                                mic_gate.expire_vad_if_silent()
                                await arbiter.pump()
                                await asyncio.sleep(0.1)

                        async def action_watcher() -> None:
                            while session_alive and not conn_stop.is_set() and not stop_event.is_set():
                                action, payload = await action_queue.get()
                                if action == "wheel_setup_check":
                                    cue = (
                                        f"[GUIDED CHECK] {driver_name} triggered the pre-session 15-second Wheel & Setup Check. "
                                        "Call inspect_controls_health and inspect_current_setup, ask them to press full throttle, "
                                        "full brake, and lock-to-lock steering if samples are sparse, and report findings concisely."
                                    )
                                    arbiter.submit(cue, Priority.DRIVER, ttl_s=20.0, key="ui:wheel_setup_check")
                                elif action == "screen_look":
                                    focus = str(payload or "F1 25 menu")
                                    res = await _send_single_screen_frame(focus)
                                    if res.get("captured"):
                                        cue = (
                                            f"[SCREEN LOOK] I just sent you a single screenshot of my F1 25 display ({focus}). "
                                            "Read the visible Wheel Calibration, Force Feedback, or Setup sliders and give concise advice."
                                        )
                                        arbiter.submit(cue, Priority.DRIVER, ttl_s=20.0, key="ui:screen_look")
                                    else:
                                        controller.log(f"[Vision] {res.get('error')}")
                                elif action == "radio_test":
                                    arbiter.submit(
                                        f"Radio check {engineer_name}, loud and clear?",
                                        Priority.DRIVER,
                                        ttl_s=15.0,
                                        key="ui:radio_test",
                                    )
                                elif action == "preflight_test":
                                    mic_ok = controller.evaluate_mic_health()
                                    cue = (
                                        "[PRE-FLIGHT TEST] Call get_driver_memory right now to verify live tool execution, "
                                        "then confirm in one short English radio sentence that pit-wall radio and telemetry tools are ready."
                                    )
                                    arbiter.submit(cue, Priority.DRIVER, ttl_s=20.0, key="ui:preflight_test")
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
                                active_formula = str(models_obj.get("formula") or "")
                                active_has_ers = bool(models_obj.get("has_ers", True))
                                ctx_payload = compact_json(
                                    {
                                        "focus": focus or "general",
                                        "session_type": active_sess,
                                        "formula": active_formula,
                                        "has_ers": active_has_ers,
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
                                    formula=active_formula,
                                    has_ers=active_has_ers,
                                )
                                if not answer or '"error":' in answer:
                                    answer = (
                                        "Strategy desk link is momentarily congested — hold current plan, "
                                        "manage tyre temps, and ask again next lap if needed."
                                    )
                                if not session_alive or stop_event.is_set():
                                    return
                                if parc_ferme and not active_has_ers:
                                    pf_hint = " (Parc Fermé / F2 car: brake bias tweaks only, no ERS.)"
                                elif parc_ferme:
                                    pf_hint = " (Parc Fermé: in-car BB/diff/ERS tweaks only.)"
                                else:
                                    pf_hint = ""
                                report = (
                                    f"[STRATEGY DESK REPORT] {answer.strip()}{pf_hint} — "
                                    f"Relay this to {driver_name} in 1-2 punchy radio sentences."
                                )
                                controller.log(f"[Strategy Desk] Queuing report -> {answer.strip()[:120]}")
                                arbiter.submit(report, Priority.ALERT, ttl_s=20.0, key="race:strategy")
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
                                if Session.from_name(active_sess) is not Session.RACE:
                                    return
                                parc_ferme = is_parc_ferme_session(active_sess)
                                setup_json = await bridge.inspect_current_setup()
                                snap_json = await bridge.get_race_snapshot("player")
                                models_json = await bridge.get_race_snapshot("models")
                                models_obj = json.loads(models_json) if models_json.startswith("{") else {}
                                active_formula = str(models_obj.get("formula") or "")
                                active_has_ers = bool(models_obj.get("has_ers", True))
                                briefing = get_track_briefing(active_track)
                                slip_flags = list((lap_analysis or {}).get("slip_events") or [])
                                ctx_payload = compact_json(
                                    {
                                        "trigger": trigger_reason,
                                        "track": active_track,
                                        "session_type": active_sess,
                                        "formula": active_formula,
                                        "has_ers": active_has_ers,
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
                                tweak_hint = (
                                    "exact brake bias or driving fix (F2 car: no ERS)"
                                    if not active_has_ers
                                    else "exact BB/diff/ERS or setup/driving fix"
                                )
                                q = (
                                    f"Proactive pit-wall diagnostic triggered by: {trigger_reason}. "
                                    f"Give ONE crisp 1-line engineering recommendation ({tweak_hint})."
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
                                    formula=active_formula,
                                    has_ers=active_has_ers,
                                )
                                if not rec or '"error":' in rec:
                                    return
                                if not session_alive or stop_event.is_set():
                                    return
                                if parc_ferme and not active_has_ers:
                                    pf_note = " (Parc Fermé / F2 car: brake bias only, no ERS.)"
                                elif parc_ferme:
                                    pf_note = " (Parc Fermé active: in-car BB/diff/ERS only.)"
                                else:
                                    pf_note = ""
                                cue = (
                                    f"[STRATEGY DESK] {rec.strip()}{pf_note} "
                                    f"Deliver this as a crisp 1-sentence pit-wall engineering callout to {driver_name}."
                                )
                                controller.log(f"[Strategy Desk][Auto] -> {rec.strip()[:120]}")
                                arbiter.submit(cue, Priority.ALERT, ttl_s=20.0, key="race:strategy")
                            except asyncio.CancelledError:
                                return
                            except Exception as desk_exc:
                                log_runtime_error(err_logger, "Proactive strategy desk job failed", desk_exc)

                        def _dispatch_strategy_desk(question: str, focus: str) -> None:
                            job = asyncio.create_task(
                                _run_strategy_desk_job(question, focus),
                                name="strategy_desk_job",
                            )
                            bg_tasks.add(job)
                            job.add_done_callback(bg_tasks.discard)

                        tool_ctx = ToolContext(
                            cfg=cfg,
                            telemetry=bridge,
                            memory=memory,
                            factory_queue=factory_queue,
                            controller=controller,
                            engineer_name=engineer_name,
                            driver_name=driver_name,
                            dry_run=False,
                            screen_capture=_send_single_screen_frame,
                            strategy_desk_dispatch=_dispatch_strategy_desk,
                            mcp_fallback=bridge.call_tool,
                            pb_store=pb_store,
                            err_logger=err_logger,
                        )
                        active_tool_tasks: dict[str, asyncio.Task[Any]] = {}
                        tool_batcher = ToolResponseBatcher()

                        async def receive_loop() -> None:
                            nonlocal resume_handle, preempted_turn_pending
                            user_transcript_buf: list[str] = []
                            model_transcript_buf: list[str] = []
                            while session_alive and not stop_event.is_set():
                                got_any_msg = False
                                async for msg in session.receive():
                                    got_any_msg = True
                                    if stop_event.is_set():
                                        break
                                    upd = getattr(msg, "session_resumption_update", None)
                                    if upd and getattr(upd, "resumable", False) and getattr(upd, "new_handle", None):
                                        resume_handle = upd.new_handle
                                    if getattr(msg, "go_away", None):
                                        controller.log(
                                            f"[{engineer_name}] Server rotating session cleanly; resumption handle saved."
                                        )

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
                                        mic_gate.in_rx_turn = False
                                        if preempted_turn_pending:
                                            preempted_turn_pending = False
                                        else:
                                            arbiter.turn_finished()
                                        if model_transcript_buf:
                                            controller.log(f"[{engineer_name}] {''.join(model_transcript_buf).strip()}")
                                            model_transcript_buf.clear()
                                        controller.update_status(
                                            radio="TX"
                                            if (controller.mic_mode == "ptt" and mic_gate.ptt_active)
                                            else "Online"
                                        )

                                    if getattr(msg, "tool_call", None) and msg.tool_call.function_calls:
                                        if user_transcript_buf:
                                            controller.log(f"[You] {''.join(user_transcript_buf).strip()}")
                                            user_transcript_buf.clear()

                                    process_live_tool_events(
                                        msg,
                                        ctx=tool_ctx,
                                        send_tool_response=safe_send_tool_response,
                                        active_tool_tasks=active_tool_tasks,
                                        batcher=tool_batcher,
                                    )

                                    if sc and sc.model_turn and sc.model_turn.parts:
                                        if user_transcript_buf:
                                            controller.log(f"[You] {''.join(user_transcript_buf).strip()}")
                                            user_transcript_buf.clear()
                                        for part in sc.model_turn.parts:
                                            if part.inline_data and part.inline_data.data:
                                                if not mic_gate.in_rx_turn:
                                                    mic_gate.in_rx_turn = True
                                                    preempted_turn_pending = False
                                                    mic_gate.set_vad_active(False)
                                                    arbiter.turn_started()
                                                    controller.update_status(radio="Speaking")
                                                    if cfg.radio_beep:
                                                        await out_queue.put((rx_start_beep_pcm, False))
                                                await out_queue.put((part.inline_data.data, True))

                                    if sc and sc.turn_complete:
                                        mic_gate.in_rx_turn = False
                                        preempted_turn_pending = False
                                        arbiter.turn_finished()
                                        radio_fx.reset()
                                        if user_transcript_buf:
                                            controller.log(f"[You] {''.join(user_transcript_buf).strip()}")
                                            user_transcript_buf.clear()
                                        if model_transcript_buf:
                                            controller.log(f"[{engineer_name}] {''.join(model_transcript_buf).strip()}")
                                            model_transcript_buf.clear()
                                        controller.update_status(
                                            radio="TX"
                                            if (controller.mic_mode == "ptt" and mic_gate.ptt_active)
                                            else "Online"
                                        )

                                if not got_any_msg:
                                    break

                        # Persist per-connection alert watcher state across supervised restarts
                        watcher_state: dict[str, Any] = {
                            "last_injected_track": "",
                            "injected_briefing_tracks": set(),
                            "prev_top_loss_zone": "",
                            "prev_od_action": "",
                            "prev_session_ended": False,
                            "last_live_overtake_cue_ts": 0.0,
                            "last_auto_strategy_ts": 0.0,
                            "last_auto_thermal_strategy_ts": 0.0,
                            "sustained_hot_tyre_ticks": 0,
                            "sustained_hot_brake_ticks": 0,
                            "first_tick": True,
                            "event_dispatcher": RaceEventDispatcher(),
                        }

                        async def alert_watcher() -> None:
                            nonlocal guided_check_offered

                            def _maybe_trigger_proactive_strategy(
                                reason: str,
                                track_name: str,
                                sess_name: str,
                                lap_analysis: dict[str, Any] | None = None,
                                *,
                                session_ended: bool = False,
                                is_thermal: bool = False,
                                peak_tyre_c: int = 0,
                                sustained_hot_tyre_ticks: int = 0,
                                peak_brake_c: int = 0,
                                sustained_hot_brake_ticks: int = 0,
                            ) -> None:
                                if not cfg.enable_strategy_helper:
                                    return
                                now_ts = time.monotonic()
                                last_ts = (
                                    watcher_state["last_auto_thermal_strategy_ts"]
                                    if is_thermal
                                    else watcher_state["last_auto_strategy_ts"]
                                )
                                if not should_trigger_proactive_strategy(
                                    session_type=sess_name,
                                    session_ended=session_ended,
                                    now_ts=now_ts,
                                    last_trigger_ts=last_ts,
                                    is_thermal=is_thermal,
                                    peak_tyre_c=peak_tyre_c,
                                    sustained_hot_tyre_ticks=sustained_hot_tyre_ticks,
                                    peak_brake_c=peak_brake_c,
                                    sustained_hot_brake_ticks=sustained_hot_brake_ticks,
                                ):
                                    return
                                watcher_state["last_auto_strategy_ts"] = now_ts
                                if is_thermal:
                                    watcher_state["last_auto_thermal_strategy_ts"] = now_ts
                                job = asyncio.create_task(
                                    _run_proactive_strategy_job(reason, track_name, sess_name, lap_analysis),
                                    name="proactive_strategy_desk",
                                )
                                bg_tasks.add(job)
                                job.add_done_callback(bg_tasks.discard)

                            while session_alive and not conn_stop.is_set() and not stop_event.is_set():
                                await asyncio.sleep(1.5 if watcher_state["first_tick"] else cfg.alert_interval_sec)
                                watcher_state["first_tick"] = False
                                if not session_alive or conn_stop.is_set() or stop_event.is_set():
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

                                if detected_track and detected_track != watcher_state["last_injected_track"]:
                                    watcher_state["last_injected_track"] = detected_track
                                    watcher_state["prev_top_loss_zone"] = ""
                                    watcher_state["prev_od_action"] = ""
                                    ctx_parts: list[str] = []
                                    if detected_track not in watcher_state["injected_briefing_tracks"]:
                                        briefing = get_track_briefing(detected_track)
                                        if briefing:
                                            watcher_state["injected_briefing_tracks"].add(detected_track)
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

                                live_pos = (
                                    bridge.udp.state.get("lap", {}).get("pos")
                                    if bridge.udp is not None and bridge.udp.is_receiving
                                    else None
                                )
                                watcher_state["prev_session_ended"] = handle_race_lifecycle_transition(
                                    arbiter,
                                    prev_session_ended=watcher_state["prev_session_ended"],
                                    session_ended=snap.session_ended,
                                    session_type=live_sess_t,
                                    position=live_pos,
                                )

                                if snap.session_ended:
                                    alert_monitor.evaluate_categorized(snap)
                                    bridge.pop_completed_lap()
                                    bridge.pop_race_events()
                                    watcher_state["event_dispatcher"].reset()
                                    watcher_state["prev_od_action"] = ""
                                    watcher_state["sustained_hot_tyre_ticks"] = 0
                                    watcher_state["sustained_hot_brake_ticks"] = 0
                                    continue

                                if (
                                    cfg.auto_wheel_check_on_start
                                    and not guided_check_offered
                                    and snap.active
                                    and not snap.paused
                                    and snap.on_track
                                    and _is_practice_or_tt_session(live_sess_t)
                                ):
                                    guided_check_offered = True
                                    track_str = detected_track or "the circuit"
                                    controller.log(
                                        f"[Pre-Session] Car on track at {track_str} ({live_sess_t}) — offering wheel & setup check."
                                    )
                                    greet = (
                                        f"[PRE-SESSION] {driver_name} just rolled out at {track_str}. "
                                        "Do a brief casual radio check—no 'Welcome to' tour-guide opener—and ask if they "
                                        "want a quick 15-second pedal/wheel check down the straight."
                                    )
                                    arbiter.submit(greet, Priority.CHATTER, ttl_s=20.0, key="presession:wheel_check")

                                if (
                                    snap.on_track
                                    and not snap.paused
                                    and not snap.session_ended
                                    and Session.from_name(live_sess_t) is Session.RACE
                                ):
                                    if snap.peak_tyre_temp_c >= AUTO_TYRE_SUSTAINED_OVERHEAT_C:
                                        watcher_state["sustained_hot_tyre_ticks"] += 1
                                    else:
                                        watcher_state["sustained_hot_tyre_ticks"] = 0

                                    if snap.peak_brake_temp_c >= AUTO_BRAKE_OVERHEAT_C:
                                        watcher_state["sustained_hot_brake_ticks"] += 1
                                    else:
                                        watcher_state["sustained_hot_brake_ticks"] = 0

                                    if (
                                        snap.peak_tyre_temp_c >= AUTO_TYRE_CRITICAL_PEAK_C
                                        or watcher_state["sustained_hot_tyre_ticks"] >= 2
                                    ):
                                        _maybe_trigger_proactive_strategy(
                                            f"severe tyre overheating ({snap.peak_tyre_temp_c}C)",
                                            detected_track,
                                            live_sess_t,
                                            session_ended=snap.session_ended,
                                            is_thermal=True,
                                            peak_tyre_c=snap.peak_tyre_temp_c,
                                            sustained_hot_tyre_ticks=watcher_state["sustained_hot_tyre_ticks"],
                                            peak_brake_c=snap.peak_brake_temp_c,
                                            sustained_hot_brake_ticks=watcher_state["sustained_hot_brake_ticks"],
                                        )
                                    elif watcher_state["sustained_hot_brake_ticks"] >= 2:
                                        _maybe_trigger_proactive_strategy(
                                            f"sustained severe brake overheating ({snap.peak_brake_temp_c}C)",
                                            detected_track,
                                            live_sess_t,
                                            session_ended=snap.session_ended,
                                            is_thermal=True,
                                            peak_tyre_c=snap.peak_tyre_temp_c,
                                            sustained_hot_tyre_ticks=watcher_state["sustained_hot_tyre_ticks"],
                                            peak_brake_c=snap.peak_brake_temp_c,
                                            sustained_hot_brake_ticks=watcher_state["sustained_hot_brake_ticks"],
                                        )
                                else:
                                    watcher_state["sustained_hot_tyre_ticks"] = 0
                                    watcher_state["sustained_hot_brake_ticks"] = 0

                                urgent_cues, normal_cues = alert_monitor.evaluate_categorized(snap)
                                for cue_text in urgent_cues:
                                    cue_key = _alert_cue_key(cue_text)
                                    if cue_key == "race:red_flag":
                                        watcher_state["event_dispatcher"].note_safety_alert(red_flag=True)
                                    elif cue_key in ("race:safety_car", "race:vsc"):
                                        watcher_state["event_dispatcher"].note_safety_alert(safety_car=True)
                                    controller.log(f"[URGENT] {cue_text}")
                                    arbiter.submit(
                                        cue_text,
                                        Priority.URGENT,
                                        ttl_s=10.0,
                                        key=cue_key,
                                    )
                                for cue_text in normal_cues:
                                    controller.log(f"[Alert] {cue_text}")
                                    arbiter.submit(
                                        cue_text,
                                        Priority.ALERT,
                                        ttl_s=30.0,
                                        key=_alert_cue_key(cue_text),
                                    )

                                race_events = bridge.pop_race_events()
                                if race_events:
                                    watcher_state["event_dispatcher"].process(
                                        race_events,
                                        arbiter,
                                        session_type=live_sess_t,
                                        session_ended=snap.session_ended,
                                        paused=snap.paused,
                                        on_track=snap.on_track,
                                        log=controller.log,
                                    )

                                if is_race_live and snap.active and not snap.paused and snap.on_track:
                                    live_models_now = bridge.get_live_race_models().get("models") or {}
                                    live_od = live_models_now.get("overtake_defense") or {}
                                    cur_od_action = str(live_od.get("action") or "")
                                    now_od_ts = time.monotonic()
                                    if (
                                        watcher_state["prev_od_action"] == "clear_air"
                                        and cur_od_action == "overtake"
                                        and (now_od_ts - watcher_state["last_live_overtake_cue_ts"]) >= 60.0
                                        and live_od.get("verdict")
                                    ):
                                        watcher_state["last_live_overtake_cue_ts"] = now_od_ts
                                        battle_cue = (
                                            f"[RACE BATTLE] {live_od['verdict']}. "
                                            "Deliver 1 crisp, urgent pit-wall radio sentence."
                                        )
                                        controller.log(f"[Battle] {battle_cue[:140]}")
                                        arbiter.submit(battle_cue, Priority.ALERT, ttl_s=5.0, key="race:battle")
                                    if cur_od_action:
                                        watcher_state["prev_od_action"] = cur_od_action
                                else:
                                    watcher_state["prev_od_action"] = ""

                                lap_ev = bridge.pop_completed_lap()
                                if lap_ev is not None:
                                    a = lap_ev.get("analysis") or {}
                                    sess_t = str(a.get("session_type") or bridge.get_current_session_type() or "")
                                    delta_pb_ms = int(a.get("delta_to_session_pb_ms") or 0)
                                    losses = a.get("biggest_losses") or []
                                    top_loss = losses[0] if losses else None
                                    slip_events = a.get("slip_events") or []
                                    rivals = lap_ev.get("rivals") or {}
                                    gap_behind = lap_ev.get("gap_behind_s")
                                    pos = lap_ev.get("pos")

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
                                            session_ended=snap.session_ended,
                                        )
                                    elif cur_top_zone and cur_top_zone == watcher_state["prev_top_loss_zone"] and top_loss_ms >= 80:
                                        _maybe_trigger_proactive_strategy(
                                            f"recurring #1 hotspot 2 laps running at {cur_top_zone} ({top_loss.get('issue', '')})",
                                            detected_track or str(a.get("track") or ""),
                                            sess_t,
                                            a,
                                            session_ended=snap.session_ended,
                                        )
                                    elif (
                                        Session.from_name(sess_t) is Session.RACE
                                        and (
                                            peak_tyre >= AUTO_TYRE_CRITICAL_PEAK_C
                                            or (
                                                peak_tyre >= AUTO_TYRE_SUSTAINED_OVERHEAT_C
                                                and watcher_state["sustained_hot_tyre_ticks"] >= 2
                                            )
                                            or (
                                                peak_brake >= AUTO_BRAKE_OVERHEAT_C
                                                and watcher_state["sustained_hot_brake_ticks"] >= 2
                                            )
                                        )
                                    ):
                                        _maybe_trigger_proactive_strategy(
                                            f"thermal overheat on lap {a.get('lap_num')} (tyre {peak_tyre}C, brake {peak_brake}C)",
                                            detected_track or str(a.get("track") or ""),
                                            sess_t,
                                            a,
                                            session_ended=snap.session_ended,
                                            is_thermal=True,
                                            peak_tyre_c=peak_tyre,
                                            sustained_hot_tyre_ticks=watcher_state["sustained_hot_tyre_ticks"],
                                            peak_brake_c=peak_brake,
                                            sustained_hot_brake_ticks=watcher_state["sustained_hot_brake_ticks"],
                                        )
                                    watcher_state["prev_top_loss_zone"] = cur_top_zone

                                    if cfg.auto_lap_callouts:
                                        slip_part = (
                                            f" Wheel slip: {'; '.join(slip_events[:2])}."
                                            if slip_events
                                            else ""
                                        )
                                        lap_cue = ""
                                        sess_cat = classify_session(sess_t)
                                        if sess_cat == "time_trial":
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
                                        elif sess_cat == "qualifying":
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
                                        elif sess_cat == "practice":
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
                                            live_models = bridge.get_live_race_models().get("models") or {}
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
                                                    watcher_state["last_live_overtake_cue_ts"] = time.monotonic()
                                                    watcher_state["prev_od_action"] = od_action
                                                if pit_trigger and pit_model.get("verdict"):
                                                    bits.append(str(pit_model["verdict"]))
                                                lap_cue = (
                                                    f"[LAP COMPLETE - RACE] {lap_label} ({a.get('lap_time_str')}, P{pos or '?'}): "
                                                    f"{'; '.join(bits)}.{slip_part}{final_laps_note} Deliver 1 urgent tactical radio sentence."
                                                )

                                        if lap_cue:
                                            controller.log(f"[Lap] {lap_cue[:140]}")
                                            arbiter.submit(lap_cue, Priority.CHATTER, ttl_s=20.0, key="race:lap_note")

                        async def stop_watcher() -> None:
                            await stop_event.wait()

                        tasks = [
                            asyncio.create_task(send_audio(), name="send_audio"),
                            asyncio.create_task(playback_loop(), name="playback_loop"),
                            asyncio.create_task(
                                supervise(
                                    "action_watcher",
                                    action_watcher,
                                    stop_event=conn_stop,
                                    backoff_s=self.supervise_backoff_s,
                                    log=_supervise_log,
                                ),
                                name="action_watcher",
                            ),
                            asyncio.create_task(receive_loop(), name="receive_loop"),
                            asyncio.create_task(
                                supervise(
                                    "alert_watcher",
                                    alert_watcher,
                                    stop_event=conn_stop,
                                    backoff_s=self.supervise_backoff_s,
                                    log=_supervise_log,
                                ),
                                name="alert_watcher",
                            ),
                            asyncio.create_task(
                                supervise(
                                    "arbiter_pump",
                                    arbiter_pump,
                                    stop_event=conn_stop,
                                    backoff_s=self.supervise_backoff_s,
                                    log=_supervise_log,
                                ),
                                name="arbiter_pump",
                            ),
                            asyncio.create_task(stop_watcher(), name="stop_watcher"),
                        ]
                        try:
                            done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                        finally:
                            session_alive = False
                            conn_stop.set()
                            active_send_cb = None
                            active_interrupt_cb = None
                            arbiter.turn_finished()
                            await cancel_all_tool_tasks(active_tool_tasks, batcher=tool_batcher)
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
                    is_resumable_api_err = (
                        isinstance(exc, errors.APIError)
                        and getattr(exc, "code", None) in (1007, 1008)
                    )
                    if (
                        enable_fast_vad
                        and elapsed < 5.0
                        and isinstance(exc, errors.APIError)
                        and getattr(exc, "code", None) == 1007
                    ):
                        enable_fast_vad = False
                        backoff_sec = 1.0
                        controller.log(
                            f"[{engineer_name}] Fast VAD config rejected; falling back to default server VAD."
                        )
                    elif is_resumable_api_err or (used_resume_handle and elapsed < 5.0):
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
            arbiter.reset_state()
            try:
                ptt_listener.stop()
            except Exception as exc:
                log_runtime_error(err_logger, "PTT listener stop failed", exc)
            try:
                audio_engine.stop()
            except Exception as exc:
                log_runtime_error(err_logger, "Audio engine stop failed", exc)
            last_track = bridge.get_current_track()
            last_session_type = bridge.get_current_session_type()
            standalone_udp_summary = bridge.get_standalone_session_summary()
            await bridge.close()
            session_log_path = getattr(controller, "_session_log_path", None)
            if hasattr(controller, "flush_session_log"):
                controller.flush_session_log()

            try:
                if self.post_session is not None:
                    await self.post_session.run(
                        session_log_path=session_log_path,
                        last_track=last_track,
                        last_session_type=last_session_type,
                        standalone_udp_summary=standalone_udp_summary,
                    )
                else:
                    controller.mark_session_saved()
                    controller.log("[End Session] All files saved cleanly. You may now close this window.")
            finally:
                controller.close_session_log()
