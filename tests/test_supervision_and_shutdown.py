"""Offline regression suite for Audit Phase 5 (Step 6):
- supervise() restart & CancelledError propagation
- PostSessionRunner local-first Phase A + bounded Phase B shutdown deadline
- B7 startup failure cleanup for both audio_engine.start() and ptt_listener.start()
- MicGate PTT/VAD + echo-gate state machine
- Clean dependency boundary check (state, speech, live, post never import main)
"""

from __future__ import annotations

import ast
import asyncio
import json
import logging
from pathlib import Path
import time
from types import SimpleNamespace

import pytest

from live.session import LiveSessionRunner, MicGate, supervise
import main
from memory_store import DriverMemoryStore, TrackPBStore
from post.wrapup import DEFAULT_POST_SESSION_DEADLINE_S, PostSessionRunner
from speech import SpeechArbiter
from wheel_input import PTTBinding


# ---------------------------------------------------------------------------
# 1. supervise() behavior
# ---------------------------------------------------------------------------


def test_supervise_restarts_failed_task_while_sibling_stays_alive():
    async def _run():
        attempts = 0
        logs: list[str] = []
        sibling_ticks = 0
        stop_ev = asyncio.Event()
        restarted_ok = asyncio.Event()

        async def flaky_job():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("simulated bad telemetry frame")
            restarted_ok.set()
            await stop_ev.wait()

        async def healthy_sibling():
            nonlocal sibling_ticks
            while not stop_ev.is_set():
                sibling_ticks += 1
                await asyncio.sleep(0.01)

        sup_task = asyncio.create_task(
            supervise("alert_watcher", flaky_job, stop_event=stop_ev, backoff_s=0.02, log=logs.append)
        )
        sib_task = asyncio.create_task(healthy_sibling())

        await asyncio.wait_for(restarted_ok.wait(), timeout=1.0)
        assert not sib_task.done(), "Sibling task must remain alive when supervised task crashes"
        await asyncio.sleep(0.03)
        stop_ev.set()
        await asyncio.gather(sup_task, sib_task)

        assert attempts == 2
        assert sibling_ticks >= 2
        assert any("alert_watcher" in line and "simulated bad telemetry frame" in line for line in logs)

    asyncio.run(_run())


def test_supervise_propagates_cancelled_error_immediately():
    async def _run():
        attempts = 0
        started = asyncio.Event()

        async def blocking_job():
            nonlocal attempts
            attempts += 1
            started.set()
            await asyncio.sleep(10.0)

        task = asyncio.create_task(supervise("arbiter_pump", blocking_job, backoff_s=0.05))
        await asyncio.wait_for(started.wait(), timeout=1.0)
        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

        assert attempts == 1

    asyncio.run(_run())


def test_supervise_exits_cleanly_on_stop_during_backoff():
    async def _run():
        stop_ev = asyncio.Event()
        attempts = 0

        async def failing_job():
            nonlocal attempts
            attempts += 1
            raise ValueError("transient boom")

        task = asyncio.create_task(
            supervise("action_watcher", failing_job, stop_event=stop_ev, backoff_s=5.0)
        )
        await asyncio.sleep(0.02)
        t0 = time.monotonic()
        stop_ev.set()
        await asyncio.wait_for(task, timeout=0.5)
        elapsed = time.monotonic() - t0

        assert attempts == 1
        assert elapsed < 0.5

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. PostSessionRunner: Phase A local save first + bounded Phase B deadline
# ---------------------------------------------------------------------------


def _make_stub_controller(log_path: Path | None = None):
    logs: list[str] = []

    class _StubController:
        def __init__(self):
            self.session_saved = False
            self.pending_tickets = 0
            self._session_log_path = log_path
            self.logs = logs

        def log(self, msg: str) -> None:
            logs.append(msg)

        def update_status(self, **kwargs):
            if "pending_tickets" in kwargs:
                self.pending_tickets = kwargs["pending_tickets"]

        def mark_session_saved(self) -> None:
            self.session_saved = True

    return _StubController()


def _make_stub_cfg(tmp_path: Path, *, auto_learn: bool = True, auto_factory: bool = False):
    return SimpleNamespace(
        api_key="test-placeholder",
        strategy_model="gemini-3-flash-preview",
        engineer_name="Elena",
        factory_engineer_name="Marco",
        driver_name="Driver",
        project_dir=tmp_path,
        logs_dir=tmp_path / "logs",
        persona_path=tmp_path / "persona.md",
        png_data_dir=tmp_path / "png",
        agy_cmd="agy",
        auto_learn_on_exit=auto_learn,
        auto_factory_on_exit=auto_factory,
    )


def test_post_session_phase_a_completes_before_phase_b_and_enforces_deadline(tmp_path: Path):
    assert DEFAULT_POST_SESSION_DEADLINE_S <= 20.0

    mem_path = tmp_path / "driver_memory.json"
    memory = DriverMemoryStore(mem_path)
    queue = main.FactoryTicketQueue(tmp_path / "factory_queue.json")
    backups = main.BackupManager(tmp_path)
    controller = _make_stub_controller(tmp_path / "logs" / "session_test.log")
    cfg = _make_stub_cfg(tmp_path, auto_learn=True, auto_factory=False)
    err_logger = logging.getLogger("test_post_session_deadline")

    phase_a_persisted_before_phase_b = False
    persona_called = False

    async def hanging_learning(**kwargs):
        nonlocal phase_a_persisted_before_phase_b
        # Verify Phase A already flushed driver_memory.json to disk BEFORE Phase B runs
        raw = json.loads(mem_path.read_text(encoding="utf-8"))
        sessions = raw.get("recent_sessions") or []
        phase_a_persisted_before_phase_b = any(
            s.get("track") == "Monza" and s.get("lap_count") == 5 for s in sessions
        )
        await asyncio.sleep(5.0)

    async def should_not_run_persona(**kwargs):
        nonlocal persona_called
        persona_called = True

    runner = PostSessionRunner(
        cfg=cfg,
        controller=controller,
        memory=memory,
        factory_queue=queue,
        backups=backups,
        err_logger=err_logger,
        deadline_s=0.2,
        learning_fn=hanging_learning,
        persona_fn=should_not_run_persona,
    )

    t0 = time.monotonic()
    res = asyncio.run(
        runner.run(
            session_log_path=tmp_path / "logs" / "session_test.log",
            last_track="Monza",
            last_session_type="Race",
            standalone_udp_summary={
                "track": "Monza",
                "session_type": "Race",
                "lap_count": 5,
                "best_lap_str": "1:21.450",
                "top_corner_hotspot": "T1 Rettifilo",
            },
        )
    )
    elapsed = time.monotonic() - t0

    assert phase_a_persisted_before_phase_b is True
    assert res.phase_a_saved is True
    assert res.standalone_summary_saved is True
    assert res.timed_out is True
    assert res.learning_completed is False
    assert res.persona_completed is False
    assert persona_called is False
    assert controller.session_saved is True
    assert elapsed < 1.0

    # Local JSON remains valid and contains the Phase A record
    saved = json.loads(mem_path.read_text(encoding="utf-8"))
    assert any(s.get("track") == "Monza" and s.get("best_lap") == "1:21.450" for s in saved["recent_sessions"])


def test_post_session_shared_budget_across_multiple_steps(tmp_path: Path):
    mem_path = tmp_path / "driver_memory.json"
    memory = DriverMemoryStore(mem_path)
    queue = main.FactoryTicketQueue(tmp_path / "factory_queue.json")
    backups = main.BackupManager(tmp_path)
    controller = _make_stub_controller()
    cfg = _make_stub_cfg(tmp_path, auto_learn=True, auto_factory=False)
    err_logger = logging.getLogger("test_post_session_shared")

    async def fast_learning(**kwargs):
        await asyncio.sleep(0.05)

    async def slow_persona(**kwargs):
        await asyncio.sleep(3.0)

    runner = PostSessionRunner(
        cfg=cfg,
        controller=controller,
        memory=memory,
        factory_queue=queue,
        backups=backups,
        err_logger=err_logger,
        deadline_s=0.18,
        learning_fn=fast_learning,
        persona_fn=slow_persona,
    )

    res = asyncio.run(
        runner.run(
            session_log_path=None,
            last_track="Spa",
            last_session_type="Q3",
            standalone_udp_summary=None,
        )
    )

    assert res.phase_a_saved is True
    assert res.learning_completed is True
    assert res.persona_completed is False
    assert res.timed_out is True
    assert controller.session_saved is True


# ---------------------------------------------------------------------------
# 3. B7 Startup failure cleanup (both audio_engine.start & ptt_listener.start)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("fail_target", ["audio", "ptt"])
def test_startup_failure_still_closes_telemetry_bridge(tmp_path: Path, fail_target: str):
    persona = tmp_path / "persona.md"
    persona.write_text("# Persona\nBe concise.\n", encoding="utf-8")

    memory = DriverMemoryStore(tmp_path / "driver_memory.json")
    pb_store = TrackPBStore(tmp_path / "track_pbs.json")
    queue = main.FactoryTicketQueue(tmp_path / "factory_queue.json")
    backups = main.BackupManager(tmp_path)
    err_logger = logging.getLogger(f"test_b7_{fail_target}")

    controller = main.EngineerController(
        driver_name="Driver",
        engineer_name="Elena",
        factory_name="Marco",
        udp_port=20777,
        mic_mode="ptt",
        ptt_binding=PTTBinding(source="keyboard", key_name="V"),
        in_dev=None,
        out_dev=None,
        factory_queue=queue,
    )
    controller.evaluate_mic_health = lambda: True  # offline: avoid audio device probe

    cfg = SimpleNamespace(
        api_key="test-placeholder",
        live_model="gemini-3.1-flash-live-preview",
        strategy_model="gemini-3-flash-preview",
        engineer_name="Elena",
        factory_engineer_name="Marco",
        driver_name="Driver",
        project_dir=tmp_path,
        logs_dir=tmp_path / "logs",
        persona_path=persona,
        png_data_dir=tmp_path / "png",
        mcp_url="http://127.0.0.1:1/mcp",
        udp_enabled=False,
        udp_host="127.0.0.1",
        udp_port=20777,
        synced_env_keys=[],
        enable_strategy_helper=False,
        radio_fx_enabled=False,
        echo_gate_tail_ms=0,
        open_mic_echo_gate=False,
        radio_beep=False,
        alert_cooldown_sec=30.0,
        alert_interval_sec=1.0,
        auto_preflight_on_start=False,
        auto_wheel_check_on_start=False,
        auto_lap_callouts=False,
        auto_learn_on_exit=False,
        auto_factory_on_exit=False,
        agy_cmd="agy",
    )

    events: list[str] = []

    class FakeBridge:
        def __init__(self, **kwargs):
            self.udp = None
            self.udp_error = ""
            self.udp_auto_switched_note = ""
            self.mcp = SimpleNamespace(endpoint_url="http://127.0.0.1:1/mcp")

        async def start(self):
            events.append("bridge.start")
            return False, [], "offline"

        def telemetry_source_label(self):
            return "Offline"

        def telemetry_micro_sector_status(self):
            return "Waiting"

        def get_current_track(self):
            return ""

        def get_current_session_type(self):
            return ""

        def get_standalone_session_summary(self):
            return None

        def is_cornering_or_braking(self):
            return False

        async def close(self):
            events.append("bridge.close")

    class FakePTT:
        def __init__(self, binding, on_press, on_release):
            self.binding = binding

        def set_enabled(self, enabled):
            pass

        def start(self):
            events.append("ptt.start")
            if fail_target == "ptt":
                raise RuntimeError("ptt hook failed")

        def stop(self):
            events.append("ptt.stop")

    class FakeAudio:
        def __init__(self, *args, **kwargs):
            pass

        def start(self):
            events.append("audio.start")
            if fail_target == "audio":
                raise RuntimeError("audio device failed")

        def stop(self):
            events.append("audio.stop")

    post_runner = PostSessionRunner(
        cfg=cfg,
        controller=controller,
        memory=memory,
        factory_queue=queue,
        backups=backups,
        err_logger=err_logger,
        deadline_s=1.0,
    )
    runner = LiveSessionRunner(
        cfg=cfg,
        controller=controller,
        memory=memory,
        pb_store=pb_store,
        factory_queue=queue,
        backups=backups,
        err_logger=err_logger,
        post_session=post_runner,
        bridge_cls=FakeBridge,
        ptt_listener_cls=FakePTT,
        audio_engine_cls=FakeAudio,
        client_cls=lambda **kwargs: SimpleNamespace(),
        rx_beep_resolver=lambda _dir: (b"\x00\x00", "synthetic"),
    )

    with pytest.raises(RuntimeError, match="failed"):
        asyncio.run(runner.run())

    assert "bridge.close" in events
    assert "ptt.stop" in events
    assert "audio.stop" in events
    assert controller.session_saved is True


# ---------------------------------------------------------------------------
# 4. MicGate state machine (PTT + VAD + echo tail)
# ---------------------------------------------------------------------------


def test_mic_gate_combines_ptt_and_vad_and_echo_tail():
    now = [100.0]

    async def noop_send(_text: str) -> None:
        return None

    arbiter = SpeechArbiter(noop_send, clock=lambda: now[0])
    out_q: asyncio.Queue = asyncio.Queue()
    gate = MicGate(
        initial_mode="vad",
        open_mic_echo_gate=True,
        echo_gate_tail_ms=300,
        arbiter=arbiter,
        out_queue=out_q,
        clock=lambda: now[0],
    )

    # Voice activity above threshold sets driver_talking
    should_send, drain = gate.process_mic_rms(0.05, muted=False)
    assert should_send is True and drain is False
    assert arbiter.driver_talking is True

    # Silence expires VAD after release window
    now[0] += 0.80
    gate.expire_vad_if_silent()
    assert arbiter.driver_talking is False

    # Echo gate blocks frames during RX turn and within tail window
    gate.in_rx_turn = True
    assert gate.is_echo_gated() is True
    should_send, _ = gate.process_mic_rms(0.08, muted=False)
    assert should_send is False

    # PTT override immediately bypasses echo gate and sets driver_talking
    gate.on_ptt_press()
    assert gate.is_echo_gated() is False
    assert arbiter.driver_talking is True

    # Releasing PTT clears driver_talking
    gate.on_ptt_release()
    assert arbiter.driver_talking is False


# ---------------------------------------------------------------------------
# 5. Architectural import boundary check
# ---------------------------------------------------------------------------


def test_modules_never_import_main():
    root = Path(__file__).resolve().parent.parent
    checked_files: list[Path] = [root / "state.py"]
    for pkg in ("speech", "live", "post"):
        checked_files.extend(sorted((root / pkg).glob("*.py")))
    checked_files.append(root / "ui_panel.py")

    assert len(checked_files) >= 7, "Expected state.py, speech/, live/, post/, and ui_panel.py"

    for py_file in checked_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "main" and not alias.name.startswith("main."), (
                        f"{py_file.name} illegally imports {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "main" and not mod.startswith("main."), (
                    f"{py_file.name} illegally imports from {mod}"
                )
