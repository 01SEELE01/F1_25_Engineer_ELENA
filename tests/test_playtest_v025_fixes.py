"""Offline regression tests for the v0.2.5 (Early Beta) Playtest Bugfix & Polish Patch.

Covers all 5 empirical issues from logs/session_2026-12-29_16-28-05.log:
  1. Pre-telemetry car-class honesty (formula='Unknown', telemetry_connected=False, never F1 Modern / has_ers=True).
  2. Strict Race-only gating & >=122C/125C + >=180s thermal debounce for [Strategy Desk][Auto].
  3. Unambiguous spoken gap formatting for 1.0s-9.9s across race_models.py & live/session.py.
  4. Same-turn multi-tool response coalescing (60ms micro-batch) without breaking B5 interruption safety.
  5. Post-session wrap-up logging written to logs/session_*.log before close + persona.proposed.md generation.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from google.genai import types

import config
from factory_engineer import BackupManager, FactoryTicketQueue
from live.session import (
    AUTO_TYRE_CRITICAL_PEAK_C,
    AUTO_TYRE_SUSTAINED_OVERHEAT_C,
    PROACTIVE_THERMAL_STRATEGY_COOLDOWN_SEC,
    LiveSessionRunner,
    _format_race_gap,
    should_trigger_proactive_strategy,
)
from live.tools import (
    ToolContext,
    ToolResponseBatcher,
    cancel_all_tool_tasks,
    dispatch,
    process_live_tool_events,
)
import llm_helpers
import main
from memory_store import DriverMemoryStore, TrackPBStore
from post.wrapup import PostSessionRunner
from race_models import PitWallModelEngine, format_gap_spoken
from state import RaceState, merge_race_states
from telemetry_client import PRE_TELEMETRY_HONESTY_NOTE, TelemetryBridge
from wheel_input import PTTBinding


# ---------------------------------------------------------------------------
# 1. Pre-Telemetry Car Class Honesty
# ---------------------------------------------------------------------------


def test_inactive_race_state_and_bridge_report_unknown_formula_without_claiming_f1(tmp_path: Path) -> None:
    rs = RaceState()
    assert rs.active is False
    assert rs.formula == "Unknown"
    assert rs.has_ers is None

    # Merging an inactive/unknown primary preserves a known fallback formula
    known = RaceState(active=True, formula="F2", has_ers=False)
    merged = merge_race_states(RaceState(), known)
    assert merged.formula == "F2"
    assert merged.has_ers is False

    # Fresh TelemetryBridge with neither MCP nor UDP receiving
    bridge = TelemetryBridge(udp_enabled=False)
    assert bridge.is_telemetry_connected() is False

    cfg = SimpleNamespace(setups_dir=tmp_path / "setups", png_data_dir=tmp_path / "png", factory_engineer_name="Marco")
    ctx = ToolContext(
        cfg=cfg,
        telemetry=bridge,
        memory=DriverMemoryStore(tmp_path / "driver_memory.json"),
        factory_queue=FactoryTicketQueue(tmp_path / "factory_queue.json"),
        controller=None,
        engineer_name="Elena",
        driver_name="Driver",
    )

    sent: list[types.FunctionResponse] = []

    async def _send(resps: list[types.FunctionResponse]) -> bool:
        sent.extend(resps)
        return True

    async def _run() -> None:
        r_snap = await dispatch(ctx, _send, SimpleNamespace(id="p1", name="get_race_snapshot", args={"scope": "player"}))
        r_models = await dispatch(ctx, _send, SimpleNamespace(id="p2", name="get_race_snapshot", args={"scope": "models"}))
        r_setup = await dispatch(ctx, _send, SimpleNamespace(id="p3", name="inspect_current_setup", args={}))

        for resp in (r_snap, r_models, r_setup):
            payload = json.loads(resp.response["result"])
            assert payload["telemetry_connected"] is False
            assert payload["formula"] == "Unknown"
            assert payload["formula"] != "F1 Modern"
            assert payload.get("has_ers") is not True
            assert payload["note"] == PRE_TELEMETRY_HONESTY_NOTE

    asyncio.run(_run())


def test_tools_annotate_empty_or_inactive_snapshot_from_custom_telemetry(tmp_path: Path) -> None:
    class _InactiveTelemetry:
        active = False

        def get_current_track(self) -> str:
            return ""

        async def get_race_snapshot(self, scope: str = "player") -> str:
            return "{}"

        async def inspect_current_setup(self) -> str:
            return json.dumps({"status": "setup_unavailable", "track": "Unknown"})

    ctx = ToolContext(
        cfg=SimpleNamespace(setups_dir=tmp_path / "setups", png_data_dir=tmp_path / "png", factory_engineer_name="Marco"),
        telemetry=_InactiveTelemetry(),
        memory=DriverMemoryStore(tmp_path / "driver_memory.json"),
        factory_queue=FactoryTicketQueue(tmp_path / "factory_queue.json"),
        controller=None,
        engineer_name="Elena",
        driver_name="Driver",
    )

    async def _noop(resps: list[types.FunctionResponse]) -> bool:
        return True

    async def _run() -> None:
        r1 = await dispatch(ctx, _noop, SimpleNamespace(id="x1", name="get_race_snapshot", args={"scope": "player"}))
        r2 = await dispatch(ctx, _noop, SimpleNamespace(id="x2", name="inspect_current_setup", args={}))
        for resp in (r1, r2):
            data = json.loads(resp.response["result"])
            assert data["telemetry_connected"] is False
            assert data["formula"] == "Unknown"
            assert "trust the driver's stated car category" in data["note"]

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 2. Gate & Debounce [Strategy Desk][Auto] Thermal Triggers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "non_race_session",
    ["Q1", "Q2", "Q3", "Short Q", "OSQ", "Sprint Shootout", "Qualifying", "P1", "P2", "P3", "Practice 1", "Time Trial", "TT", "", "Unknown"],
)
def test_auto_strategy_rejects_all_non_race_sessions(non_race_session: str) -> None:
    assert (
        should_trigger_proactive_strategy(
            session_type=non_race_session,
            session_ended=False,
            now_ts=500.0,
            last_trigger_ts=0.0,
            is_thermal=True,
            peak_tyre_c=135,
            sustained_hot_tyre_ticks=4,
            peak_brake_c=1100,
            sustained_hot_brake_ticks=4,
        )
        is False
    )
    assert (
        should_trigger_proactive_strategy(
            session_type=non_race_session,
            session_ended=False,
            now_ts=500.0,
            last_trigger_ts=0.0,
            is_thermal=False,
        )
        is False
    )


def test_auto_strategy_rejects_session_ended_and_enforces_race_thermal_thresholds_and_180s_cooldown() -> None:
    assert AUTO_TYRE_SUSTAINED_OVERHEAT_C == 122
    assert AUTO_TYRE_CRITICAL_PEAK_C == 125
    assert PROACTIVE_THERMAL_STRATEGY_COOLDOWN_SEC >= 180.0

    # Rejected when session_ended=True even in Race with 135C
    assert (
        should_trigger_proactive_strategy(
            session_type="Race",
            session_ended=True,
            now_ts=500.0,
            last_trigger_ts=0.0,
            is_thermal=True,
            peak_tyre_c=135,
            sustained_hot_tyre_ticks=3,
        )
        is False
    )

    # Normal 113C-117C cornering peaks must NOT fire
    for temp in (113, 117, 121):
        assert (
            should_trigger_proactive_strategy(
                session_type="Race",
                session_ended=False,
                now_ts=500.0,
                last_trigger_ts=0.0,
                is_thermal=True,
                peak_tyre_c=temp,
                sustained_hot_tyre_ticks=5,
            )
            is False
        )

    # Single-tick 122C spike is NOT sustained yet -> blocked
    assert (
        should_trigger_proactive_strategy(
            session_type="Race",
            session_ended=False,
            now_ts=500.0,
            last_trigger_ts=0.0,
            is_thermal=True,
            peak_tyre_c=122,
            sustained_hot_tyre_ticks=1,
        )
        is False
    )

    # Sustained >=122C (2+ ticks) in active Race -> allowed
    assert (
        should_trigger_proactive_strategy(
            session_type="Race",
            session_ended=False,
            now_ts=500.0,
            last_trigger_ts=0.0,
            is_thermal=True,
            peak_tyre_c=122,
            sustained_hot_tyre_ticks=2,
        )
        is True
    )

    # Critical peak >=125C on 1 tick -> allowed
    assert (
        should_trigger_proactive_strategy(
            session_type="Race",
            session_ended=False,
            now_ts=500.0,
            last_trigger_ts=0.0,
            is_thermal=True,
            peak_tyre_c=125,
            sustained_hot_tyre_ticks=1,
        )
        is True
    )

    # Within 180s thermal cooldown -> blocked even at 130C
    assert (
        should_trigger_proactive_strategy(
            session_type="Race",
            session_ended=False,
            now_ts=620.0,
            last_trigger_ts=500.0,
            is_thermal=True,
            peak_tyre_c=130,
            sustained_hot_tyre_ticks=3,
        )
        is False
    )

    # At >= 180s cooldown -> allowed again
    assert (
        should_trigger_proactive_strategy(
            session_type="Race",
            session_ended=False,
            now_ts=680.0,
            last_trigger_ts=500.0,
            is_thermal=True,
            peak_tyre_c=126,
            sustained_hot_tyre_ticks=1,
        )
        is True
    )


# ---------------------------------------------------------------------------
# 3. Unambiguous Spoken Gap Labels for 1.0s-9.9s
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "gap_s,expected",
    [
        (0.3, "0.3s (3 tenths)"),
        (1.0, "1.0s (1 second)"),
        (1.5, "1.5s (1 point 5 seconds)"),
        (2.0, "2.0s (2 seconds)"),
        (3.2, "3.2s (3 point 2 seconds)"),
        (9.4, "9.4s (9 point 4 seconds)"),
        (12.3, "12.3s"),
    ],
)
def test_spoken_gap_formatter_unambiguous_labels(gap_s: float, expected: str) -> None:
    assert format_gap_spoken(gap_s) == expected


def test_race_gap_helper_and_pit_wall_models_share_unambiguous_spoken_gaps() -> None:
    assert _format_race_gap(0.3) == "0.3s (3 tenths — right on your gearbox)"
    assert _format_race_gap(1.0) == "1.0s (1 second)"
    assert _format_race_gap(1.5) == "1.5s (1 point 5 seconds)"
    assert _format_race_gap(2.0) == "2.0s (2 seconds)"
    assert _format_race_gap(9.4) == "9.4s (9 point 4 seconds)"
    assert _format_race_gap(12.3) == "12.3s"

    eng = PitWallModelEngine()
    res = eng.evaluate(
        track="Silverstone",
        session_type="Race",
        session_uid=9025,
        lap=4,
        total_laps=5,
        position=1,
        gap_ahead_s=None,
        gap_behind_s=1.5,
    )
    gaps_model = res["models"]["gaps"]
    assert gaps_model["gap_behind_spoken"] == "1.5s (1 point 5 seconds)"
    assert "1 point 5 seconds" in res["brief"]["gaps"]


# ---------------------------------------------------------------------------
# 4. Same-Turn Multi-Tool Coalescing Without Breaking B5
# ---------------------------------------------------------------------------


def test_multi_tool_micro_batch_sends_one_combined_response_and_survives_interruption(tmp_path: Path) -> None:
    class _ActiveTelemetry:
        def get_current_track(self) -> str:
            return "Silverstone"

        async def get_race_snapshot(self, scope: str = "player") -> str:
            await asyncio.sleep(0.01)
            return json.dumps({"scope": scope, "track": "Silverstone", "telemetry_connected": True})

        async def inspect_current_setup(self) -> str:
            await asyncio.sleep(0.01)
            return json.dumps({"source": "udp_car_setup", "front_wing": 30})

    memory = DriverMemoryStore(tmp_path / "driver_memory.json")
    ctx = ToolContext(
        cfg=SimpleNamespace(setups_dir=tmp_path / "setups", png_data_dir=tmp_path / "png", factory_engineer_name="Marco"),
        telemetry=_ActiveTelemetry(),
        memory=memory,
        factory_queue=FactoryTicketQueue(tmp_path / "factory_queue.json"),
        controller=None,
        engineer_name="Elena",
        driver_name="Driver",
        pb_store=TrackPBStore(tmp_path / "track_pbs.json"),
    )

    frames_sent: list[list[types.FunctionResponse]] = []

    async def _send_frame(responses: list[types.FunctionResponse]) -> bool:
        frames_sent.append(list(responses))
        return True

    async def _run() -> None:
        active_tool_tasks: dict[str, asyncio.Task[Any]] = {}
        batcher = ToolResponseBatcher(window_s=0.060)

        # Two sibling tool_call frames arriving 15ms apart + immediate server_content.interrupted=True (B5)
        msg1 = SimpleNamespace(
            tool_call=SimpleNamespace(
                function_calls=[SimpleNamespace(id="m1", name="get_race_snapshot", args={"scope": "player"})]
            ),
            tool_call_cancellation=None,
            server_content=None,
        )
        msg_interrupt = SimpleNamespace(
            tool_call=None,
            tool_call_cancellation=None,
            server_content=SimpleNamespace(interrupted=True),
        )
        msg2 = SimpleNamespace(
            tool_call=SimpleNamespace(
                function_calls=[SimpleNamespace(id="m2", name="get_race_snapshot", args={"scope": "models"})]
            ),
            tool_call_cancellation=None,
            server_content=None,
        )

        tasks1 = process_live_tool_events(
            msg1, ctx=ctx, send_tool_response=_send_frame, active_tool_tasks=active_tool_tasks, batcher=batcher
        )
        # Immediate interruption must NOT cancel m1
        process_live_tool_events(
            msg_interrupt, ctx=ctx, send_tool_response=_send_frame, active_tool_tasks=active_tool_tasks, batcher=batcher
        )
        assert not tasks1[0].cancelled()

        await asyncio.sleep(0.015)
        tasks2 = process_live_tool_events(
            msg2, ctx=ctx, send_tool_response=_send_frame, active_tool_tasks=active_tool_tasks, batcher=batcher
        )

        results = await asyncio.gather(*(tasks1 + tasks2))
        await asyncio.sleep(0)
        assert len(results) == 2
        assert active_tool_tasks == {}
        await cancel_all_tool_tasks(active_tool_tasks, batcher=batcher)

    asyncio.run(_run())

    # Exactly ONE combined send_tool_response frame containing both tool responses in order
    assert len(frames_sent) == 1
    assert [r.id for r in frames_sent[0]] == ["m1", "m2"]


# ---------------------------------------------------------------------------
# 5. Post-Session Wrap-Up Logging Before Close & persona.proposed.md Generation
# ---------------------------------------------------------------------------


def test_post_session_wrapup_writes_to_session_log_before_close_and_creates_persona_proposal(
    tmp_path: Path, monkeypatch
) -> None:
    persona_path = tmp_path / "persona.md"
    persona_original = (
        "# Elena Moretti\n\n"
        "## Evolving Relationship\n"
        "<!-- EVOLVING_RELATIONSHIP_START -->\n"
        "- Baseline relationship note.\n"
        "<!-- EVOLVING_RELATIONSHIP_END -->\n"
    )
    persona_path.write_text(persona_original, encoding="utf-8")
    persona_bytes_before = persona_path.read_bytes()

    memory = DriverMemoryStore(tmp_path / "driver_memory.json")
    pb_store = TrackPBStore(tmp_path / "track_pbs.json")
    queue = FactoryTicketQueue(tmp_path / "factory_queue.json")
    backups = BackupManager(tmp_path)
    err_logger = logging.getLogger("test_v025_wrapup")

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
    controller.evaluate_mic_health = lambda: True

    cfg = SimpleNamespace(
        api_key="test-placeholder",
        live_model="gemini-4-live",
        strategy_model="gemini-4-hydrogen",
        engineer_name="Elena",
        factory_engineer_name="Marco",
        driver_name="Driver",
        project_dir=tmp_path,
        logs_dir=tmp_path / "logs",
        persona_path=persona_path,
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
        auto_learn_on_exit=True,
        auto_factory_on_exit=False,
        agy_cmd="agy",
    )

    # Mock cloud text model returning asterisk bullets (must still normalize to '- ' and save!)
    async def _fake_text_model(api_key: str, model: str, prompt: str, timeout: float = 14.0) -> str:
        return (
            "```\n"
            "* Driver likes sharp tactical race calls in 5-lap sprints.\n"
            "* Watch rear traction out of Stowe and Turn 3.\n"
            "```"
        )

    monkeypatch.setattr(llm_helpers, "call_text_model", _fake_text_model)

    class _FakeBridge:
        def __init__(self, **kwargs: Any) -> None:
            self.udp = None
            self.udp_error = ""
            self.udp_auto_switched_note = ""
            self.mcp = SimpleNamespace(endpoint_url="http://127.0.0.1:1/mcp")

        async def start(self):
            return False, [], "offline"

        def telemetry_source_label(self) -> str:
            return "Waiting"

        def telemetry_micro_sector_status(self) -> str:
            return "Waiting"

        def get_current_track(self) -> str:
            return "Silverstone"

        def get_current_session_type(self) -> str:
            return "Race"

        def get_standalone_session_summary(self):
            return {
                "track": "Silverstone",
                "session_type": "Race",
                "lap_count": 5,
                "best_lap_str": "1:43.020",
                "top_corner_hotspot": "Stowe",
            }

        def is_cornering_or_braking(self) -> bool:
            return False

        async def close(self) -> None:
            return None

    class _FakePTT:
        def __init__(self, binding: Any, on_press: Any, on_release: Any) -> None:
            self.binding = binding

        def set_enabled(self, enabled: bool) -> None:
            pass

        def start(self) -> None:
            pass

        def stop(self) -> None:
            pass

    class _FakeAudio:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def start(self) -> None:
            # Simulate a real radio conversation logged BEFORE End Session is triggered
            controller.log("[You] Give me a setup for Spain F2.")
            controller.log("[Elena] Copy, F2 setup baseline ready.")
            controller.log("[You] Gap behind?")
            controller.log("[Elena] One point five seconds clear, hold the inside into Stowe.")
            controller.request_end_session()

        def stop(self) -> None:
            pass

    post_runner = PostSessionRunner(
        cfg=cfg,
        controller=controller,
        memory=memory,
        factory_queue=queue,
        backups=backups,
        err_logger=err_logger,
        deadline_s=5.0,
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
        bridge_cls=_FakeBridge,
        ptt_listener_cls=_FakePTT,
        audio_engine_cls=_FakeAudio,
        client_cls=lambda **kwargs: SimpleNamespace(),
        rx_beep_resolver=lambda _dir: (b"\x00\x00", "synthetic"),
    )

    asyncio.run(runner.run())

    # Session log file must be closed AFTER wrap-up and contain [End Session 1/4..4/4] + final saved line
    assert controller._session_log_file is None
    log_path = controller._session_log_path
    assert log_path is not None and log_path.exists()
    log_text = log_path.read_text(encoding="utf-8")
    assert "[End Session 1/4]" in log_text
    assert "[End Session 2/4] Learning:" in log_text
    assert "[End Session 3/4] Persona proposal: saved" in log_text
    assert "[End Session 4/4]" in log_text
    assert "[End Session] All files saved cleanly." in log_text

    # persona.proposed.md generated cleanly while persona.md remains byte-for-byte untouched
    proposal = tmp_path / "persona.proposed.md"
    assert proposal.exists()
    assert persona_path.read_bytes() == persona_bytes_before
    proposed_text = proposal.read_text(encoding="utf-8")
    assert "- Driver likes sharp tactical race calls in 5-lap sprints." in proposed_text
    assert "- Watch rear traction out of Stowe and Turn 3." in proposed_text


def test_version_bumped_to_v025() -> None:
    assert config.APP_VERSION == "0.2.5-beta"
    assert config.APP_VERSION_LABEL == "v0.2.5 (Early Beta)"
