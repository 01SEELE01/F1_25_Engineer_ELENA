"""Offline tests for session classification, config defaults, and reconnect/cleanup safety."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from google.genai import errors

import config
import main


@pytest.mark.parametrize(
    "session_name",
    [
        "Q1",
        "Q2",
        "Q3",
        "Short Q",
        "OSQ",
        "Sprint Shootout",
        "q1",
        "q2",
        "q3",
        "short q",
        "osq",
        "sprint shootout",
        "SPRINT SHOOTOUT",
        "Qualifying",
        "Sprint Qualifying",
        "  Q2  ",
    ],
)
def test_qualifying_sessions_classified_as_qualifying_not_practice(session_name: str) -> None:
    result = main.classify_session(session_name)
    assert result == "qualifying"
    assert result != "practice"


@pytest.mark.parametrize("session_name", ["P1", "P2", "P3", "Practice 1", "Short P"])
def test_practice_sessions_classified_as_practice(session_name: str) -> None:
    assert main.classify_session(session_name) == "practice"


@pytest.mark.parametrize("session_name", ["Race", "race", "Grand Prix Race"])
def test_race_sessions_classified_as_race(session_name: str) -> None:
    assert main.classify_session(session_name) == "race"


@pytest.mark.parametrize("session_name", ["Time Trial", "TT", "time trial"])
def test_time_trial_sessions_classified_as_time_trial(session_name: str) -> None:
    assert main.classify_session(session_name) == "time_trial"


def test_auto_factory_on_exit_defaults_false_and_respects_frozen(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("AUTO_FACTORY_ON_EXIT", raising=False)
    monkeypatch.setattr(config, "resolve_audio_device", lambda raw, kind: None)

    cfg = config.load_config(tmp_path, sync_env=False)
    assert cfg.auto_factory_on_exit is False

    # Even if explicitly enabled in environment, frozen builds must keep it False
    monkeypatch.setenv("AUTO_FACTORY_ON_EXIT", "true")
    monkeypatch.setattr(config.sys, "frozen", True, raising=False)
    frozen_cfg = config.load_config(tmp_path, sync_env=False)
    assert frozen_cfg.auto_factory_on_exit is False


def test_exact_nine_tool_budget() -> None:
    tools = main.build_gemini_tools(include_strategy_tool=True, driver_name="Driver")
    names = [fd.name for t in tools for fd in (t.function_declarations or [])]
    assert len(names) == 9


def test_bridge_closed_when_audio_start_fails(tmp_path: Path, monkeypatch) -> None:
    """B7: TelemetryBridge.close() and ptt_listener.stop() must run if audio_engine.start() raises."""
    events: list[str] = []

    class _FakeBridge:
        udp = None
        udp_error = None
        udp_auto_switched_note = ""

        def __init__(self, **kwargs) -> None:
            pass

        async def start(self):
            events.append("bridge_start")
            return False, [], "offline"

        async def close(self):
            events.append("bridge_close")

        def telemetry_source_label(self) -> str:
            return "Offline"

        def telemetry_micro_sector_status(self) -> str:
            return "Waiting"

        def get_current_track(self) -> str:
            return ""

        def get_current_session_type(self) -> str:
            return ""

        def get_standalone_session_summary(self):
            return None

    class _FakePTT:
        def __init__(self, binding, on_press, on_release) -> None:
            self.binding = binding

        def set_enabled(self, enabled: bool) -> None:
            pass

        def start(self) -> None:
            events.append("ptt_start")

        def stop(self) -> None:
            events.append("ptt_stop")

    class _FailingAudio:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def start(self) -> None:
            events.append("audio_start_fail")
            raise RuntimeError("Audio device unavailable")

        def stop(self) -> None:
            events.append("audio_stop")

    class _FakeClient:
        def __init__(self, *args, **kwargs) -> None:
            pass

    monkeypatch.setattr(main, "TelemetryBridge", _FakeBridge)
    monkeypatch.setattr(main, "UnifiedPTTListener", _FakePTT)
    monkeypatch.setattr(main, "AudioEngine", _FailingAudio)
    monkeypatch.setattr(main.genai, "Client", _FakeClient)
    monkeypatch.setattr(main, "resolve_rx_start_beep", lambda project_dir: (b"\x00\x00", "mock"))
    monkeypatch.setattr(main, "check_virtual_mic_warning", lambda in_dev: (False, "Mic", None))
    monkeypatch.setattr(config, "resolve_audio_device", lambda raw, kind: None)

    monkeypatch.delenv("AUTO_LEARN_ON_EXIT", raising=False)
    monkeypatch.delenv("AUTO_FACTORY_ON_EXIT", raising=False)
    cfg = config.load_config(tmp_path, sync_env=False)
    cfg.auto_learn_on_exit = False
    cfg.auto_factory_on_exit = False

    memory = main.DriverMemoryStore(tmp_path / "driver_memory.json")
    pb_store = main.TrackPBStore(tmp_path / "track_pbs.json")
    queue = main.FactoryTicketQueue(tmp_path / "factory_queue.json")
    backups = main.BackupManager(tmp_path)
    controller = main.EngineerController(
        driver_name="Driver",
        engineer_name="Elena",
        factory_name="Marco",
        mic_mode="ptt",
        ptt_binding=cfg.ptt_binding,
        in_dev=None,
        out_dev=None,
        factory_queue=queue,
    )

    with pytest.raises(RuntimeError, match="Audio device unavailable"):
        asyncio.run(
            main.run_engineer(
                cfg=cfg,
                controller=controller,
                memory=memory,
                pb_store=pb_store,
                factory_queue=queue,
                backups=backups,
                err_logger=None,
            )
        )

    assert "bridge_start" in events
    assert "ptt_start" in events
    assert "audio_start_fail" in events
    assert "ptt_stop" in events
    assert "audio_stop" in events
    assert "bridge_close" in events


def test_api_error_type_available_for_typed_reconnect_checks() -> None:
    err_1007 = errors.APIError(1007, {"error": {"message": "bad payload"}})
    err_1008 = errors.APIError(1008, {"error": {"message": "policy"}})
    err_500 = errors.APIError(500, {"error": {"message": "invalid something"}})
    generic = RuntimeError("invalid string message")

    assert isinstance(err_1007, errors.APIError) and getattr(err_1007, "code", None) in (1007, 1008)
    assert isinstance(err_1008, errors.APIError) and getattr(err_1008, "code", None) in (1007, 1008)
    assert not (isinstance(err_500, errors.APIError) and getattr(err_500, "code", None) in (1007, 1008))
    assert not (isinstance(generic, errors.APIError) and getattr(generic, "code", None) in (1007, 1008))
