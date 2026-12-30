"""F1 25 Two-Engineer Pit-Wall (Elena) + Factory (Marco) AI Race Engineer.

100% cloud-offloaded speech recognition, reasoning, and voice synthesis via
Google Gemini API (v1beta) so F1 25 maintains full FPS (<2% CPU, <100 MB RAM, 0% GPU).

Wiring & CLI entrypoint. Live session loop lives in `live/session.py`, unified
9-tool registry lives in `live/tools.py`, and local-first bounded post-session
wrap-up lives in `post/wrapup.py`.
"""

from __future__ import annotations

import argparse
import asyncio
from collections import deque
from datetime import datetime
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any

from google import genai

from audio_engine import (
    PLAYBACK_GAIN_DEFAULT,
    AudioEngine,
    check_virtual_mic_warning,
    clamp_playback_gain,
    resolve_rx_start_beep,
)
from config import PLACEHOLDER_KEYS, AppConfig, get_app_dir, load_config, needs_first_run_setup
from factory_engineer import (
    BackupManager,
    FactoryTicketQueue,
    log_runtime_error,
    run_factory_workflow,
    setup_error_logger,
)
from live.session import (
    PROACTIVE_STRATEGY_COOLDOWN_SEC,
    LiveSessionRunner,
    MicGate,
    _alert_cue_key,
    _drain_queue,
    _format_race_gap,
    _is_practice_or_tt_session,
    _put_drop_oldest,
    build_system_instruction,
    classify_session,
    handle_race_lifecycle_transition,
    make_live_config,
    supervise,
)
from live.tools import (
    build_gemini_tools,
    get_enriched_driver_memory,
)
from llm_helpers import (
    consult_strategy_helper,
    run_post_session_learning,
)
from memory_store import (
    DriverMemoryStore,
    TrackPBStore,
)
from post.wrapup import (
    DEFAULT_POST_SESSION_DEADLINE_S,
    PostSessionRunner,
    run_post_session_wrapup,
)
from preflight import run_self_test, run_udp_self_test
from telemetry_client import TelemetryBridge
from wheel_input import PTTBinding, UnifiedPTTListener

PROJECT_DIR = get_app_dir()


# ---------------------------------------------------------------------------
# Thread-Safe UI Controller Bridge (ui_panel.py interacts only through this)
# ---------------------------------------------------------------------------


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

    def flush_session_log(self) -> None:
        with self._lock:
            fh = self._session_log_file
        if fh is not None:
            try:
                fh.flush()
            except Exception:
                pass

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
                    self._session_log_file.flush()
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
# Thin Entrypoint Wiring LiveSessionRunner + PostSessionRunner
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
    """Wire and run ELENA's live voice session and bounded post-session wrap-up."""
    post_runner = PostSessionRunner(
        cfg=cfg,
        controller=controller,
        memory=memory,
        factory_queue=factory_queue,
        backups=backups,
        err_logger=err_logger,
        deadline_s=DEFAULT_POST_SESSION_DEADLINE_S,
    )
    session_runner = LiveSessionRunner(
        cfg=cfg,
        controller=controller,
        memory=memory,
        pb_store=pb_store,
        factory_queue=factory_queue,
        backups=backups,
        err_logger=err_logger,
        post_session=post_runner,
        bridge_cls=TelemetryBridge,
        ptt_listener_cls=UnifiedPTTListener,
        audio_engine_cls=AudioEngine,
        client_cls=genai.Client,
        rx_beep_resolver=resolve_rx_start_beep,
    )
    await session_runner.run()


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
