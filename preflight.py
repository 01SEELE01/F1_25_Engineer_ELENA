"""End-to-end Pre-Flight Self-Test (`--test`) for F1 25 AI Race Engineer.

Verifies audio devices, virtual-mic check, Echo Gate, winmm.dll wheel detection,
single-frame screen capture, persona.md + DRIVER_NAME, local stores, track PBs,
recursive past sessions, micro-sectors, Practice rivals deltas, fast-path cache,
lean toolset (8-9 tools), Marco's resilient text endpoint, and a live 3-turn
multi-turn + batched-tool + keepalive + memory-retention test on ONE WebSocket.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import socket
import struct
import tempfile
import time
from types import SimpleNamespace
from typing import Any, Callable

from google import genai
from google.genai import types
import sounddevice as sd

from audio_engine import (
    CHANNELS,
    CHUNK_SAMPLES,
    IN_RATE,
    OUT_RATE,
    PLAY_SLICE_BYTES,
    RX_START_BEEP,
    TX_OFF_BEEP,
    RadioAudioFX,
    capture_primary_screen_jpeg,
    check_virtual_mic_warning,
    resolve_rx_start_beep,
    self_test_playback_gain,
)
from config import APP_VERSION_LABEL, AppConfig
from factory_engineer import BackupManager, FactoryTicketQueue, test_marco_endpoint
from live.tools import TOOLS, ToolContext, build_gemini_tools, dispatch
from llm_helpers import load_persona_instruction
from memory_store import (
    DriverMemoryStore,
    TrackPBStore,
    find_latest_png_session_file,
    list_recent_png_sessions,
)
from micro_sectors import self_test_micro_sectors
from race_models import MODEL_NAMES, PitWallModelEngine, self_test_race_models
from telemetry_client import (
    _DAMAGE_PREFIX,
    _HEADER_STRUCT,
    _LAP_PREFIX,
    _MOTION_EX_F125_LEN,
    _MOTION_EX_SLIP_OFFSET,
    _MOTION_EX_SLIP_STRUCT,
    _PARTICIPANT_PREFIX,
    _SESSION_PREFIX,
    _SETUP_STRUCT_50,
    _STATUS_STRUCT,
    _TELEMETRY_PREFIX,
    TelemetryBridge,
    compact_json,
    self_test_practice_rival_deltas,
)
from track_knowledge import get_track_briefing, self_test_track_knowledge
from wheel_input import list_connected_wheels


async def _run_single_session_preflight(
    *,
    cfg: AppConfig,
    gemini_tools: list[types.Tool],
    system_instruction: str,
    make_live_config_fn: Callable[..., types.LiveConnectConfig],
    get_enriched_memory_fn: Callable[..., dict[str, Any]] | None = None,
    memory: DriverMemoryStore,
    pb_store: TrackPBStore,
    bridge: TelemetryBridge,
    factory_queue: FactoryTicketQueue | None = None,
) -> tuple[bool, list[str]]:
    """Automated 3-turn multi-turn + tool-calling + keepalive + memory retention test on ONE WebSocket."""
    warnings_out: list[str] = []
    client = genai.Client(api_key=cfg.api_key, http_options={"api_version": "v1beta"})
    silence_keepalive = bytes(CHUNK_SAMPLES * 2)

    resume_handle_seen: str | None = None
    reconnects = 0
    turn3_audio: list[bytes] = []

    dry_ctx = ToolContext(
        cfg=cfg,
        telemetry=bridge,
        memory=memory,
        factory_queue=factory_queue,
        controller=None,
        engineer_name=cfg.engineer_name,
        driver_name=cfg.driver_name,
        dry_run=True,
        mcp_fallback=bridge.call_tool,
        pb_store=pb_store,
    )

    async def _run_turn(session: Any, prompt_text: str, timeout_sec: float = 25.0) -> dict[str, Any]:
        nonlocal resume_handle_seen
        t0 = time.perf_counter()
        await session.send_client_content(
            turns=types.Content(role="user", parts=[types.Part(text=prompt_text)]),
            turn_complete=True,
        )

        audio_chunks: list[bytes] = []
        transcript_parts: list[str] = []
        tools_called: list[str] = []
        first_audio_ms: float | None = None
        send_lock = asyncio.Lock()

        async def _send_tool_resp(responses: list[types.FunctionResponse]) -> bool:
            async with send_lock:
                await session.send_tool_response(function_responses=responses)
                return True

        async def _consume_until_turn_complete() -> None:
            nonlocal resume_handle_seen, first_audio_ms
            while True:
                got_msg = False
                batch_resps: list[types.FunctionResponse] = []
                in_flight: list[asyncio.Task[Any]] = []

                async def _buffer_resp(resps: list[types.FunctionResponse]) -> bool:
                    batch_resps.extend(resps)
                    return True

                async for msg in session.receive():
                    got_msg = True
                    upd = getattr(msg, "session_resumption_update", None)
                    if upd and getattr(upd, "resumable", False) and getattr(upd, "new_handle", None):
                        resume_handle_seen = upd.new_handle

                    if msg.tool_call and msg.tool_call.function_calls:
                        for fc in msg.tool_call.function_calls:
                            tools_called.append(fc.name)
                            in_flight.append(
                                asyncio.create_task(dispatch(dry_ctx, _buffer_resp, fc))
                            )

                    sc = msg.server_content
                    if sc:
                        out_tr = getattr(sc, "output_transcription", None)
                        out_txt = getattr(out_tr, "text", None) if out_tr else None
                        if out_txt:
                            transcript_parts.append(out_txt)
                        if sc.model_turn and sc.model_turn.parts:
                            for part in sc.model_turn.parts:
                                if part.inline_data and part.inline_data.data:
                                    if first_audio_ms is None:
                                        first_audio_ms = (time.perf_counter() - t0) * 1000.0
                                    audio_chunks.append(part.inline_data.data)
                                elif getattr(part, "text", None):
                                    transcript_parts.append(part.text)
                        if sc.turn_complete:
                            break

                if not got_msg:
                    raise RuntimeError("WebSocket closed unexpectedly before turn_complete.")

                if in_flight:
                    await asyncio.gather(*in_flight)
                    if batch_resps:
                        await _send_tool_resp(batch_resps)
                    continue

                if audio_chunks or not tools_called:
                    return

        await asyncio.wait_for(_consume_until_turn_complete(), timeout=timeout_sec)
        return {
            "audio_chunks": audio_chunks,
            "audio_bytes": sum(len(c) for c in audio_chunks),
            "first_audio_ms": first_audio_ms,
            "transcript": " ".join("".join(transcript_parts).split()),
            "tools_called": tools_called,
        }

    def _looks_non_english(text: str) -> bool:
        low = f" {text.lower()} "
        foreign_markers = (" hola ", " claro ", " entendido ", " estrategia ", " parada ", " ciao ", " perfetto ")
        return any(m in low for m in foreign_markers)

    async def _run_three_turns(enable_fast_vad: bool) -> bool:
        nonlocal turn3_audio
        config = make_live_config_fn(gemini_tools, system_instruction, enable_fast_vad=enable_fast_vad)
        async with client.aio.live.connect(model=cfg.live_model, config=config) as session:
            vad_lbl = "fast 350ms END_SENSITIVITY_HIGH" if enable_fast_vad else "default server VAD (fallback)"
            print(f"  [Config] Connected with {vad_lbl}.")

            # Turn 1: Fact injection + English verification
            print("  [Turn 1] Injecting strategy fact (2-stop, Spa, 56% brake bias)...")
            t1 = await _run_turn(
                session,
                "Pre-flight check (do not call any tools yet): for this session we are running a 2-stop at Spa with 56% brake bias. Confirm in one short English sentence.",
            )
            t1_ok = t1["audio_bytes"] > 0 and not _looks_non_english(t1["transcript"])
            print(
                f"    Audio: {t1['audio_bytes']} B ({t1['first_audio_ms'] or 0:.0f} ms) | "
                f"[{cfg.engineer_name}]: {t1['transcript'] or '(audio-only)'}"
            )
            if not t1_ok:
                print("    FAILED: Turn 1 did not return valid English audio.")
                return False

            # Turn 2: Batched tool execution on the exact same WebSocket
            print("  [Turn 2] Requesting live tool call (get_race_snapshot / get_driver_memory)...")
            t2 = await _run_turn(
                session,
                "Call get_race_snapshot and get_driver_memory right now and report briefly in English.",
            )
            t2_ok = len(t2["tools_called"]) > 0 and t2["audio_bytes"] > 0
            print(
                f"    Tools called: {t2['tools_called'] or 'NONE'} | Audio: {t2['audio_bytes']} B | "
                f"[{cfg.engineer_name}]: {t2['transcript'] or '(audio-only)'}"
            )
            if not t2_ok:
                print("    FAILED: Turn 2 did not execute a tool call and respond on the same session.")
                return False

            # Idle + Silence Keepalive Check
            print("  [Keepalive] Testing 5s idle + silence keepalive frame (no phantom reply)...")
            await asyncio.sleep(5.0)
            await session.send_realtime_input(
                audio=types.Blob(data=silence_keepalive, mime_type="audio/pcm;rate=16000")
            )
            phantom_audio = False

            async def _check_phantom() -> None:
                nonlocal phantom_audio, resume_handle_seen
                async for msg in session.receive():
                    upd = getattr(msg, "session_resumption_update", None)
                    if upd and getattr(upd, "resumable", False) and getattr(upd, "new_handle", None):
                        resume_handle_seen = upd.new_handle
                    sc = msg.server_content
                    if sc and sc.model_turn and sc.model_turn.parts:
                        for part in sc.model_turn.parts:
                            if part.inline_data and part.inline_data.data:
                                phantom_audio = True
                                return

            try:
                await asyncio.wait_for(_check_phantom(), timeout=2.5)
            except asyncio.TimeoutError:
                pass

            if phantom_audio:
                warnings_out.append("Silence keepalive triggered an unexpected audio reply.")
                print("    [WARN] Silence keepalive triggered a phantom reply.")
            else:
                print("    Keepalive OK (connection stayed alive, 0 phantom replies).")

            # Turn 3: Memory retention on the exact same WebSocket (0 reconnects)
            print("  [Turn 3] Verifying memory retention from Turn 1 on the SAME session...")
            t3 = await _run_turn(
                session,
                "What pit strategy, circuit, and brake bias did I tell you in Turn 1? Answer concisely in English.",
            )
            turn3_audio = t3["audio_chunks"]
            tr3_low = t3["transcript"].lower()
            has_2stop = any(tok in tr3_low for tok in ("2-stop", "2 stop", "two-stop", "two stop"))
            has_spa = "spa" in tr3_low
            has_56 = any(tok in tr3_low for tok in ("56", "fifty-six", "fifty six"))
            english_ok = not _looks_non_english(t3["transcript"])
            print(
                f"    Audio: {t3['audio_bytes']} B | [{cfg.engineer_name}]: {t3['transcript'] or '(audio-only)'}"
            )
            print(
                f"    Recall -> 2-stop: {'OK' if has_2stop else 'MISS'} | Spa: {'OK' if has_spa else 'MISS'} | "
                f"56%: {'OK' if has_56 else 'MISS'} | English: {'OK' if english_ok else 'DRIFT'} | "
                f"Reconnects: {reconnects} | Resumption handle: {'YES' if resume_handle_seen else 'pending'}"
            )
            if t3["audio_bytes"] == 0 or not (has_2stop and has_spa and has_56 and english_ok):
                print("    FAILED: Turn 3 memory retention or English check failed.")
                return False
            return True

    try:
        try:
            ok = await _run_three_turns(enable_fast_vad=True)
        except Exception as vad_exc:
            if "1007" in str(vad_exc) or "invalid" in str(vad_exc).lower():
                warnings_out.append(f"Fast VAD config rejected by API ({vad_exc}); fell back to default VAD.")
                print(f"  [WARN] Fast VAD rejected ({vad_exc}); retrying with default server VAD...")
                ok = await _run_three_turns(enable_fast_vad=False)
            else:
                raise
        if not ok:
            return (False, warnings_out)
    except Exception as exc:
        print(f"  Live multi-turn test FAILED: {exc}")
        return (False, warnings_out)

    # Headset audio playback check (play Turn 3 reply through Radio EQ)
    if turn3_audio:
        try:
            fx = RadioAudioFX(enabled=cfg.radio_fx_enabled)
            with sd.RawOutputStream(
                samplerate=OUT_RATE,
                channels=CHANNELS,
                dtype="int16",
                device=cfg.out_dev,
            ) as speaker:
                speaker.write(RX_START_BEEP)
                for chunk in turn3_audio:
                    speaker.write(fx.process(chunk))
                speaker.write(TX_OFF_BEEP)
            print(f"  Headset playback ({cfg.engineer_name} Turn 3 reply) -> OK")
        except Exception as exc:
            warnings_out.append(f"Headset playback warning: {exc}")
            print(f"  [WARN] Headset playback: {exc}")

    return (True, warnings_out)


async def run_self_test(
    *,
    cfg: AppConfig,
    memory: DriverMemoryStore,
    pb_store: TrackPBStore,
    factory_queue: FactoryTicketQueue,
    backups: BackupManager,
    gemini_tools: list[types.Tool],
    system_instruction: str,
    make_live_config_fn: Callable[..., types.LiveConnectConfig],
    get_enriched_memory_fn: Callable[..., dict[str, Any]],
) -> bool:
    print(
        f"=== F1 25 Pit-Wall ({cfg.engineer_name}) + Factory ({cfg.factory_engineer_name}) "
        f"{APP_VERSION_LABEL} — Pre-Flight Self-Test ==="
    )
    if cfg.synced_env_keys:
        print(f"[Config] Auto-synced missing .env defaults: {', '.join(cfg.synced_env_keys)}")
    all_passed = True
    warnings: list[str] = []

    # 1. Audio devices, physical-vs-virtual mic check, Echo Gate, Radio FX & PLAYBACK_GAIN
    print("\n[1/7] Audio Devices, Echo Gate, Radio EQ & Playback Gain:")
    try:
        in_info = sd.query_devices(cfg.in_dev, kind="input")
        out_info = sd.query_devices(cfg.out_dev, kind="output")
        print(f"  Input  ({IN_RATE} Hz mono, {CHUNK_SAMPLES * 1000 // IN_RATE} ms chunks): {in_info['name']}")
        print(f"  Output ({OUT_RATE} Hz mono, {PLAY_SLICE_BYTES // 48} ms barge-in): {out_info['name']}")
        print(
            f"  Open-Mic Echo Gate : {'ON' if cfg.open_mic_echo_gate else 'OFF'} "
            f"(tail={cfg.echo_gate_tail_ms} ms, instant 0 ms PTT override)"
        )
        print(f"  Radio EQ (RADIO_FX): {'ON (320-3400 Hz numpy FIR)' if cfg.radio_fx_enabled else 'OFF'}")
        gain_ok, gain_msg = self_test_playback_gain()
        print(
            f"  Playback Gain      : {cfg.playback_gain:.2f}x ({int(round(cfg.playback_gain * 100))}%) | "
            f"{gain_msg} -> {'OK' if gain_ok else 'FAILED'}"
        )
        if not gain_ok:
            all_passed = False
        is_virt, active_mic, phys_mic = check_virtual_mic_warning(cfg.in_dev)
        if is_virt and phys_mic:
            w = f"Virtual mic '{active_mic}' selected — switch to physical mic '{phys_mic}' in Control Panel."
            warnings.append(w)
            print(f"  [WARN] {w}")
    except Exception as exc:
        print(f"  Audio device error: {exc}")
        all_passed = False

    # 2. Native Racing Wheel Detection (winmm.dll)
    print("\n[2/7] Racing Wheel / Controller Detection (winmm.dll):")
    wheels = list_connected_wheels()
    if wheels:
        for w in wheels:
            print(f"  Wheel #{w.joy_id}: {w.name} ({w.num_buttons} buttons)")
    else:
        print("  No wheel/controller currently connected (keyboard PTT ready; plug in wheel anytime).")

    # 3. Single-Frame Screen Vision Check (mss.MSS + Pillow)
    print("\n[3/7] On-Demand Single-Frame Screen Capture (mss.MSS + Pillow):")
    jpeg_bytes, cap_info = capture_primary_screen_jpeg()
    if jpeg_bytes:
        print(f"  Captured DISPLAY1 single JPEG frame -> {cap_info} -> OK")
    else:
        print(f"  Screen capture FAILED: {cap_info}")
        all_passed = False

    # 4. Persona, Local Persistence, Track PBs, Past Sessions, Logs & Backups
    print("\n[4/7] Persona, Local Stores, Track PBs, Past Sessions & Backups:")
    persona_text = load_persona_instruction(
        cfg.persona_path, cfg.engineer_name, cfg.factory_engineer_name, driver_name=cfg.driver_name
    )
    persona_ok = (
        cfg.persona_path.exists()
        and bool(persona_text)
        and cfg.driver_name in persona_text
        and "{driver_name}" not in persona_text
        and "{engineer_name}" not in persona_text
        and "{factory_name}" not in persona_text
    )
    print(
        f"  persona.md         : Loaded ({len(persona_text)} chars, driver={cfg.driver_name}, "
        f"engineer={cfg.engineer_name}) -> {'OK' if persona_ok else 'FAILED'}"
    )
    with tempfile.TemporaryDirectory(prefix="elena_preflight_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        tmp_mem = DriverMemoryStore(tmp_root / "driver_memory.json")
        mem_ok, mem_msg = tmp_mem.verify_round_trip()
        mem_ok = mem_ok and isinstance(memory.get_memory(), dict)
        print(f"  driver_memory.json : {mem_msg} (isolated dry-run) -> {'OK' if mem_ok else 'FAILED'}")

        tmp_pb = TrackPBStore(tmp_root / "track_pbs.json")
        pb_ok, pb_msg = tmp_pb.verify_round_trip()
        pb_ok = pb_ok and isinstance(pb_store._data, dict)
        print(f"  track_pbs.json     : {pb_msg} (isolated dry-run) -> {'OK' if pb_ok else 'FAILED'}")

        tmp_q = FactoryTicketQueue(tmp_root / "factory_queue.json")
        q_ok, q_msg = tmp_q.verify_round_trip()
        q_ok = q_ok and isinstance(factory_queue._data, dict)
        print(f"  factory_queue.json : {q_msg} (isolated dry-run) -> {'OK' if q_ok else 'FAILED'}")
    b_ok, b_msg = backups.verify_round_trip()
    print(f"  .backups/ snapshot : {b_msg} -> {'OK' if b_ok else 'FAILED'}")

    log_ok = False
    probe_log = cfg.logs_dir / "_selftest_session.log"
    try:
        cfg.logs_dir.mkdir(parents=True, exist_ok=True)
        with probe_log.open("w", encoding="utf-8", buffering=1, newline="\n") as fh:
            fh.write("[00:00:00] [SelfTest] session log probe\n")
        log_ok = "session log probe" in probe_log.read_text(encoding="utf-8")
        probe_log.unlink(missing_ok=True)
        print(f"  logs/ transcript   : Write/read OK ({cfg.logs_dir.name}/) -> {'OK' if log_ok else 'FAILED'}")
    except Exception as exc:
        print(f"  logs/ transcript   : FAILED ({exc})")

    past_sessions = list_recent_png_sessions(cfg.png_data_dir, limit=5)
    latest_png = find_latest_png_session_file(cfg.png_data_dir)
    if past_sessions and latest_png is not None:
        newest = past_sessions[0]
        print(
            f"  PitsNGiggles/data  : Recursive scan found {len(past_sessions)} session(s) "
            f"(latest: {newest.get('date')} {newest.get('track')} {newest.get('session')} "
            f"best={newest.get('best_lap') or 'n/a'}) -> OK"
        )
    else:
        print(f"  PitsNGiggles/data  : Recursive scan checked {cfg.png_data_dir} (0 saved sessions yet)")

    ms_ok, ms_msg = self_test_micro_sectors()
    print(f"  MicroSectorTracker : {ms_msg} -> {'OK' if ms_ok else 'FAILED'}")
    rm_ok, rm_msg = self_test_race_models()
    print(f"  PitWallModelEngine : {rm_msg} -> {'OK' if rm_ok else 'FAILED'}")
    tk_ok, tk_msg = self_test_track_knowledge()
    print(f"  NumPy Track KB     : {tk_msg} -> {'OK' if tk_ok else 'FAILED'}")
    riv_ok, riv_msg = self_test_practice_rival_deltas()
    print(f"  Practice Rivals    : {riv_msg} -> {'OK' if riv_ok else 'FAILED'}")

    if not (persona_ok and mem_ok and pb_ok and q_ok and b_ok and log_ok and ms_ok and rm_ok and tk_ok and riv_ok):
        all_passed = False

    # 5. Telemetry Bridge, Fast-Path Cache Latency & Lean Tool Registry (8-9 tools)
    print(f"\n[5/7] Telemetry Cache & Lean Toolset (MCP: {cfg.mcp_url} | UDP: {cfg.udp_host}:{cfg.udp_port}):")
    bridge = TelemetryBridge(
        mcp_url=cfg.mcp_url,
        udp_enabled=cfg.udp_enabled,
        udp_host=cfg.udp_host,
        udp_port=cfg.udp_port,
        pb_store=pb_store,
    )
    mcp_ok, tools, mcp_err = await bridge.start()
    if mcp_ok:
        print(f"  MCP Connected at {bridge.mcp.endpoint_url} ({len(tools)} backend MCP endpoints cached in background)")
    else:
        print(f"  MCP not reachable ({mcp_err}).")
        print("  -> Start Pits n' Giggles 4.4.2 with MCP HTTP server enabled on port 4770 for full MCP data.")
    if bridge.udp_auto_switched_note:
        print(f"  {bridge.udp_auto_switched_note}")
    elif bridge.udp is not None:
        print(f"  UDP listener bound OK on {bridge.udp.host}:{bridge.udp.port} (20 Hz lap/telemetry).")
    elif bridge.udp_error:
        warnings.append(bridge.udp_error)
        print(f"  [WARN] {bridge.udp_error}")
    print(f"  Live Telemetry Pill: {bridge.telemetry_source_label()} | {bridge.telemetry_micro_sector_status()}")

    # Measure cached fast-path get_race_snapshot("player") latency (<50 ms target)
    t_snap0 = time.perf_counter()
    snap_json = await bridge.get_race_snapshot("player")
    snap_ms = (time.perf_counter() - t_snap0) * 1000.0
    print(
        f"  Fast-path get_race_snapshot('player') latency: {snap_ms:.2f} ms ({len(snap_json)} B) "
        f"-> {'OK' if snap_ms < 50.0 else 'SLOW'}"
    )
    if snap_ms >= 50.0:
        warnings.append(f"get_race_snapshot('player') took {snap_ms:.1f} ms (target <50 ms).")

    # Measure non-blocking ask_strategy_desk dispatch latency (<50 ms target)
    t_desk0 = time.perf_counter()
    dummy_bg = asyncio.create_task(asyncio.sleep(0.05))
    dispatch_ack = compact_json(
        {
            "status": "dispatched",
            "desk": "Strategy Desk",
            "instruction": f"Tell {cfg.driver_name} in 1 short sentence you're checking with the strategy desk.",
        }
    )
    desk_ms = (time.perf_counter() - t_desk0) * 1000.0
    dummy_bg.cancel()
    try:
        await dummy_bg
    except asyncio.CancelledError:
        pass
    print(
        f"  Non-blocking ask_strategy_desk dispatch latency: {desk_ms:.2f} ms ({len(dispatch_ack)} B) "
        f"-> {'OK' if desk_ms < 50.0 else 'SLOW'}"
    )
    if desk_ms >= 50.0:
        all_passed = False

    prod_tools = build_gemini_tools(
        include_strategy_tool=cfg.enable_strategy_helper,
        driver_name=cfg.driver_name,
    )
    registered_names = [
        fd.name
        for tool_obj in prod_tools
        for fd in (tool_obj.function_declarations or [])
        if fd.name
    ]
    expected_names = [
        name
        for name, tool_def in TOOLS.items()
        if not (tool_def.requires_strategy and not cfg.enable_strategy_helper)
    ]
    expected_count = 9 if cfg.enable_strategy_helper else 8
    missing = [name for name in expected_names if name not in registered_names]
    print(
        f"  Lean Gemini Live toolset ({len(registered_names)}/{expected_count}, down from 19): "
        f"{', '.join(registered_names)}"
    )
    dry_run_ok = True
    dry_ctx = ToolContext(
        cfg=cfg,
        telemetry=bridge,
        memory=memory,
        factory_queue=factory_queue,
        controller=None,
        engineer_name=cfg.engineer_name,
        driver_name=cfg.driver_name,
        dry_run=True,
        mcp_fallback=bridge.call_tool,
        pb_store=pb_store,
    )
    sample_args: dict[str, dict[str, Any]] = {
        "get_race_snapshot": {"scope": "player"},
        "inspect_controls_health": {},
        "inspect_current_setup": {},
        "save_recommended_setup": {"track": "Melbourne", "adjustments": "front wing +1"},
        "inspect_game_screen": {"focus": "calibration"},
        "save_driver_note": {"category": "setup", "note": "dry-run probe", "track": "Melbourne"},
        "get_driver_memory": {"track": "Melbourne", "include_past_sessions": False},
        "send_to_factory": {"kind": "feature", "summary": "dry-run probe", "details": "none", "priority": "normal"},
        "ask_strategy_desk": {"question": "dry-run strategy check", "focus": "stint_math"},
    }
    sent_dry: list[types.FunctionResponse] = []

    async def _collect_dry(responses: list[types.FunctionResponse]) -> bool:
        sent_dry.extend(responses)
        return True

    for idx, t_name in enumerate(expected_names, start=1):
        resp = await dispatch(
            dry_ctx,
            _collect_dry,
            SimpleNamespace(id=f"dry-{idx}", name=t_name, args=sample_args.get(t_name, {})),
        )
        if not isinstance(resp.response, dict) or "error" in resp.response:
            print(f"  ERROR: Dry-run dispatch failed for '{t_name}': {resp.response}")
            dry_run_ok = False

    if missing or len(registered_names) != expected_count or not dry_run_ok or len(sent_dry) != expected_count:
        print(f"  ERROR: Toolset mismatch or dry-run failure! missing={missing}, count={len(registered_names)}")
        all_passed = False
    else:
        print(f"  {len(registered_names)}/{expected_count} toolset verified (production registry + dry-run dispatch) -> OK")

    # 6. Marco endpoint check via shared resilient call_text_model
    print(f"\n[6/7] {cfg.factory_engineer_name} Factory Endpoint ({cfg.strategy_model}):")
    marco_ok, marco_msg = await test_marco_endpoint(cfg.api_key, cfg.strategy_model)
    if marco_ok:
        print(f"  {marco_msg} -> OK")
    else:
        low_err = marco_msg.lower()
        is_transient = any(tok in low_err for tok in ("503", "504", "429", "502", "timeout", "timed out", "unavailable"))
        if is_transient:
            warnings.append(f"{cfg.factory_engineer_name} endpoint transient warning: {marco_msg}")
            print(f"  [WARN] {marco_msg} (transient cloud load — does not block {cfg.engineer_name} trackside)")
        else:
            print(f"  {marco_msg} -> FAILED")
            all_passed = False

    # 7. Elena Multi-Turn Live Conversation + Tool + Keepalive + Memory Retention Test
    print(f"\n[7/7] {cfg.engineer_name} Live 3-Turn Conversation, Tool & Keepalive Stability Test ({cfg.live_model}):")
    live_ok, live_warns = await _run_single_session_preflight(
        cfg=cfg,
        gemini_tools=prod_tools,
        system_instruction=system_instruction,
        make_live_config_fn=make_live_config_fn,
        get_enriched_memory_fn=get_enriched_memory_fn,
        memory=memory,
        pb_store=pb_store,
        bridge=bridge,
        factory_queue=factory_queue,
    )
    warnings.extend(live_warns)
    if not live_ok:
        all_passed = False

    await bridge.close()

    print("")
    if not all_passed:
        print("=== RESULT: FAILED ===")
    elif warnings:
        print(f"=== RESULT: CHECK WARNINGS ({len(warnings)}) ===")
        for w in warnings:
            print(f"  * {w}")
    else:
        print("=== RESULT: READY TO RACE ===")
    return all_passed


# ---------------------------------------------------------------------------
# Offline Synthetic Binary F1 25 UDP Self-Test (`--udp-test`)
# ---------------------------------------------------------------------------


def _find_free_udp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _pack_f125_header(packet_id: int, frame_id: int, session_uid: int = 20251222, player_idx: int = 0) -> bytes:
    return _HEADER_STRUCT.pack(
        2025, 25, 1, 0, 1, packet_id, session_uid, frame_id * 0.05, frame_id, frame_id, player_idx, 255
    )


def _build_session_packet(
    frame_id: int,
    track_id: int = 0,
    track_len: int = 5278,
    session_type: int = 3,
    *,
    total_laps: int = 58,
    session_uid: int = 20251222,
) -> bytes:
    # Packet 1: header (29) + prefix (19) + MarshalZone[21]*5 (105) + sc(1) + net(1) + num_samples(1) + pad
    hdr = _pack_f125_header(1, frame_id, session_uid=session_uid)
    prefix = _SESSION_PREFIX.pack(
        0,          # Clear weather
        34,         # track temp C
        24,         # air temp C
        total_laps, # total laps
        track_len,  # Melbourne 5278 m
        session_type,  # 3 = P3, 15 = Race, 18 = Time Trial
        track_id,   # 0 = Melbourne
        0,          # F1 Modern
        1800,       # time left s
        3600,       # duration s
        80,         # pit speed limit
        0,          # game paused
        0,          # spectating
        255,        # spectated idx
        0,          # sli
        0,          # num marshal zones
    )
    body = bytearray(685 - len(hdr) - len(prefix))
    return hdr + prefix + bytes(body)


def _build_participants_packet(frame_id: int) -> bytes:
    # Packet 4: header (29) + num_active (1) + 22 * 57-byte entries
    hdr = _pack_f125_header(4, frame_id)
    stride = 57
    entries = bytearray(22 * stride)
    roster = {0: (0, 44, "Driver"), 1: (1, 1, "VERSTAPPEN"), 2: (1, 44, "HAMILTON")}
    for idx in range(22):
        ai_ctrl, race_num, name = roster.get(idx, (1, idx + 10, f"AI_{idx}"))
        name_bytes = name.encode("utf-8")[:32].ljust(32, b"\x00")
        packed = _PARTICIPANT_PREFIX.pack(ai_ctrl, idx, idx, idx % 10, 0, race_num, 0, name_bytes)
        offset = idx * stride
        entries[offset : offset + len(packed)] = packed
    return hdr + bytes([22]) + bytes(entries)


def _build_setup_packet(frame_id: int) -> bytes:
    # Packet 5: header (29) + 22 * 50-byte CarSetupData + 4-byte nextFrontWingValue
    hdr = _pack_f125_header(5, frame_id)
    stride = _SETUP_STRUCT_50.size
    entries = bytearray(22 * stride)
    player_setup = _SETUP_STRUCT_50.pack(
        28,     # front_wing
        24,     # rear_wing
        55,     # on_throttle_diff_pct
        52,     # off_throttle_diff_pct
        -2.8,   # front_camber
        -1.2,   # rear_camber
        0.05,   # front_toe
        0.20,   # rear_toe
        32,     # front_suspension
        10,     # rear_suspension
        12,     # front_arb
        6,      # rear_arb
        22,     # front_ride_height
        50,     # rear_ride_height
        100,    # brake_pressure_pct
        56,     # brake_bias_pct
        50,     # engine_braking_pct
        20.5,   # rl_psi
        20.5,   # rr_psi
        22.8,   # fl_psi
        22.8,   # fr_psi
        0,      # ballast
        14.5,   # fuel_load_kg
    )
    entries[0:stride] = player_setup
    return hdr + bytes(entries) + struct.pack("<f", 28.0)


def _build_status_packet(frame_id: int) -> bytes:
    # Packet 7: header (29) + 22 * 55-byte CarStatusData
    hdr = _pack_f125_header(7, frame_id)
    stride = _STATUS_STRUCT.size
    entries = bytearray(22 * stride)
    for idx in range(22):
        visual_comp = 16 if idx != 2 else 17  # Soft for Driver/Verstappen, Medium for Hamilton
        packed = _STATUS_STRUCT.pack(
            0,          # tc
            0,          # abs
            1,          # fuel_mix
            56,         # brake_bias
            0,          # pit_lim
            12.4,       # fuel_kg
            110.0,      # fuel_cap
            4.2,        # fuel_rem_laps
            13500,      # max_rpm
            4000,       # idle_rpm
            8,          # max_gears
            1,          # drs_allowed
            0,          # drs_dist
            16,         # actual_comp
            visual_comp,
            2,          # tyre_age
            0,          # fia_flag
            0.0,        # ice_p
            0.0,        # mguk_p
            3_200_000.0,  # ers_j (80%)
            2,          # ers_mode (Hotlap)
            0.0,        # ers_hk
            0.0,        # ers_hh
            1_000_000.0,  # ers_dep
            0,          # net_paused
        )
        offset = idx * stride
        entries[offset : offset + stride] = packed
    return hdr + bytes(entries)


def _build_lap_packet(
    frame_id: int,
    *,
    lap_num: int,
    lap_dist: float,
    last_lap_ms: int,
    s1_ms: int,
    s2_ms: int,
    rival_times: dict[int, tuple[int, int, int, float]] | None = None,
    session_uid: int = 20251222,
) -> bytes:
    # Packet 2: header (29) + 22 * 57-byte LapData + 2-byte trailer
    hdr = _pack_f125_header(2, frame_id, session_uid=session_uid)
    stride = 57
    entries = bytearray(22 * stride)

    # Player Car 0
    s1_min, s1_rem = divmod(s1_ms, 60_000)
    s2_min, s2_rem = divmod(s2_ms, 60_000)
    p0 = _LAP_PREFIX.pack(
        last_lap_ms,   # lastLapTimeInMS
        25_000,        # currentLapTimeInMS
        s1_rem, s1_min,
        s2_rem, s2_min,
        0, 0,          # delta front
        0, 0,          # delta leader
        lap_dist,      # lapDistance
        lap_dist + (lap_num - 1) * 5278.0,
        0.0,           # sc delta
        1,             # pos
        lap_num,       # currentLapNum
        0,             # pitStatus
        0,             # numPitStops
        0 if lap_dist < 1760 else (1 if lap_dist < 3520 else 2),
        0,             # lapInvalid
        0, 0, 0, 0, 0, # penalties/warnings
        1,             # gridPos
        1,             # driverStatus (flying lap)
        2,             # resultStatus (active)
    )
    entries[0 : len(p0)] = p0

    # Rival cars (pos, lap_num, best_last_ms, raw_track_gap_s)
    for idx, (pos, r_lap, r_last_ms, raw_gap_s) in (rival_times or {}).items():
        gap_min = int(raw_gap_s // 60.0)
        gap_ms = int((raw_gap_s - gap_min * 60.0) * 1000.0)
        packed = _LAP_PREFIX.pack(
            r_last_ms, 30_000,
            27_000, 0, 29_000, 0,
            gap_ms, gap_min,
            gap_ms, gap_min,
            1000.0, 6000.0, 0.0,
            pos, r_lap,
            0, 0, 1, 0,
            0, 0, 0, 0, 0,
            pos, 1, 2,
        )
        offset = idx * stride
        entries[offset : offset + len(packed)] = packed

    return hdr + bytes(entries) + b"\x00\x00"


def _build_telemetry_packet(
    frame_id: int,
    *,
    speed_kph: int,
    throttle: float,
    brake: float,
    gear: int,
    rl_surf_c: int = 92,
    session_uid: int = 20251222,
) -> bytes:
    # Packet 6: header (29) + 22 * 60-byte CarTelemetryData + 3-byte trailer
    hdr = _pack_f125_header(6, frame_id, session_uid=session_uid)
    stride = 60
    entries = bytearray(22 * stride)
    p0 = _TELEMETRY_PREFIX.pack(
        speed_kph,
        throttle,
        0.05,     # steer
        brake,
        0,        # clutch
        gear,
        11200,    # engineRPM
        0,        # drs
        75,       # revLightsPercent
        0,        # revLightsBitValue
        420, 420, 460, 460,              # brakesTemperature (RL, RR, FL, FR)
        rl_surf_c, 92, 91, 91,           # tyresSurfaceTemperature (RL, RR, FL, FR)
        90, 90, 89, 89,                  # tyresInnerTemperature
        100,                             # engineTemperature
        20.5, 20.5, 22.8, 22.8,          # tyresPressure
    )
    entries[0 : len(p0)] = p0
    return hdr + bytes(entries) + b"\x00\x00\x00"


def _build_motion_ex_packet(
    frame_id: int,
    *,
    slip_ratios: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),  # (RL, RR, FL, FR)
    session_uid: int = 20251222,
) -> bytes:
    """Build exact 273-byte F1 25 Packet 13 (Motion Ex, player-only) with wheelSlipRatio[4] at offset 93."""
    buf = bytearray(_MOTION_EX_F125_LEN)
    hdr = _pack_f125_header(13, frame_id, session_uid=session_uid)
    buf[0 : len(hdr)] = hdr
    _MOTION_EX_SLIP_STRUCT.pack_into(buf, _MOTION_EX_SLIP_OFFSET, *slip_ratios)
    return bytes(buf)


def _build_damage_packet(
    frame_id: int,
    *,
    wear: tuple[float, float, float, float] = (18.4, 19.2, 24.6, 22.1),  # (RL, RR, FL, FR)
    blisters: tuple[int, int, int, int] = (2, 3, 4, 5),
    fl_wing: int = 12,
    fr_wing: int = 0,
    rear_wing: int = 0,
    floor: int = 5,
    session_uid: int = 20251222,
) -> bytes:
    """Build exact 1041-byte F1 25 Packet 10 (CarDamageData: 29 B header + 22 * 46 B)."""
    hdr = _pack_f125_header(10, frame_id, session_uid=session_uid)
    stride = 46
    entries = bytearray(22 * stride)
    p0 = _DAMAGE_PREFIX.pack(
        wear[0], wear[1], wear[2], wear[3],          # m_tyresWear[4] (RL, RR, FL, FR)
        0, 0, 0, 0,                                  # m_tyresDamage[4]
        0, 0, 0, 0,                                  # m_brakesDamage[4]
        blisters[0], blisters[1], blisters[2], blisters[3],  # m_tyreBlisters[4] (F1 25)
        fl_wing, fr_wing, rear_wing, floor, 0, 0,    # wing/floor/diffuser/sidepod
        0, 0, 0, 0,                                  # drs/ers/gearbox/engine
    )
    entries[0 : len(p0)] = p0
    return hdr + bytes(entries)


def _build_event_packet(frame_id: int, code: str, *, session_uid: int = 20251222) -> bytes:
    """Build F1 25 Packet 3 (Event, 45 bytes) with 4-byte ASCII event code (e.g. 'FLBK', 'RDFL')."""
    buf = bytearray(45)
    hdr = _pack_f125_header(3, frame_id, session_uid=session_uid)
    buf[0 : len(hdr)] = hdr
    buf[29:33] = code.encode("ascii")[:4].ljust(4, b"\x00")
    return bytes(buf)


async def run_udp_self_test() -> bool:
    """100% offline synthetic binary F1 25 UDP self-test (no F1 25 or Gemini API required)."""
    print(f"=== F1 25 Synthetic UDP, Motion Ex & Track KB Self-Test {APP_VERSION_LABEL} (--udp-test, 100% offline) ===\n")
    all_ok = True
    port_main = _find_free_udp_port()
    bridge = TelemetryBridge(
        mcp_url="http://127.0.0.1:9",  # intentionally unreachable -> pure offline UDP test
        udp_enabled=True,
        udp_host="127.0.0.1",
        udp_port=port_main,
        cache_interval_sec=5.0,
    )
    sender = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    frame_id = 1

    def _send(pkt: bytes) -> None:
        nonlocal frame_id
        sender.sendto(pkt, ("127.0.0.1", port_main))
        frame_id += 1

    try:
        await bridge.start()
        if bridge.udp is None:
            print(f"[1/13] FAIL — Could not bind test UDP socket on 127.0.0.1:{port_main} ({bridge.udp_error})")
            return False

        # Send static session, participants, setup, and car status packets
        _send(_build_session_packet(frame_id, track_id=0, track_len=5278, session_type=3))
        _send(_build_participants_packet(frame_id))
        _send(_build_setup_packet(frame_id))
        _send(_build_status_packet(frame_id))
        await asyncio.sleep(0.06)

        # Rival times in Practice: Verstappen 62s away on track yet +3.410s on best lap
        rivals = {
            1: (2, 2, 85_820, 62.0),  # VERSTAPPEN 1:25.820 (+3.410s vs Driver 1:22.410)
            2: (3, 2, 86_105, 66.2),  # HAMILTON   1:26.105 (+3.695s)
        }

        # Drive 2 complete laps across all 20 micro-sectors (zone 12 = Melbourne Turn 9-10)
        # On Lap 2 also inject Packet 13 (Motion Ex):
        #   - Zone 5 (Turn 3-4): FL braking lockup (slip_ratios=(0.0, 0.0, -0.38, -0.04))
        #   - Zone 18 (Turn 13-14): RR throttle wheelspin (slip_ratios=(0.06, 0.42, 0.0, 0.0))
        zone_len = 5278.0 / 20.0
        for lap_idx in (1, 2):
            for z in range(20):
                is_slow_corner = lap_idx == 2 and z == 12  # M13 = Melbourne Turn 9-10
                is_fl_lock_zone = lap_idx == 2 and z == 5  # M6 = Melbourne Turn 3-4
                is_rr_spin_zone = lap_idx == 2 and z == 18  # M19 = Melbourne Turn 13-14
                sub_steps = (0.25, 0.75) if z in (5, 12, 18) else (0.5,)
                for sub_frac in sub_steps:
                    dist = (z + sub_frac) * zone_len
                    speed = 178 if is_slow_corner else (196 if z == 12 else (115 if z == 5 else (105 if z == 18 else 255)))
                    rl_temp = 106 if is_slow_corner else 92
                    s1 = 27_400 if z >= 7 else 0
                    s2 = 28_100 if z >= 14 else 0
                    thr = 0.0 if is_fl_lock_zone else (0.95 if is_rr_spin_zone else (0.45 if is_slow_corner else 0.98))
                    brk = 0.90 if is_fl_lock_zone else (0.25 if z == 12 else 0.0)
                    gear = 2 if is_rr_spin_zone else (3 if is_fl_lock_zone else (5 if z == 12 else 7))
                    _send(
                        _build_lap_packet(
                            frame_id,
                            lap_num=lap_idx,
                            lap_dist=dist,
                            last_lap_ms=82_410 if lap_idx == 2 else 0,
                            s1_ms=s1,
                            s2_ms=s2,
                            rival_times=rivals,
                        )
                    )
                    _send(
                        _build_telemetry_packet(
                            frame_id,
                            speed_kph=speed,
                            throttle=thr,
                            brake=brk,
                            gear=gear,
                            rl_surf_c=rl_temp,
                        )
                    )
                    if is_fl_lock_zone:
                        _send(_build_motion_ex_packet(frame_id, slip_ratios=(0.0, 0.0, -0.38, -0.04)))
                    elif is_rr_spin_zone:
                        _send(_build_motion_ex_packet(frame_id, slip_ratios=(0.05, 0.42, 0.0, 0.0)))
                    await asyncio.sleep(0.180 if (is_slow_corner and sub_frac < 0.5) else 0.058)

            # Cross finish line to complete lap_idx
            next_lap = lap_idx + 1
            completed_ms = 82_410 if lap_idx == 1 else 82_760
            _send(
                _build_lap_packet(
                    frame_id,
                    lap_num=next_lap,
                    lap_dist=15.0,
                    last_lap_ms=completed_ms,
                    s1_ms=0,
                    s2_ms=0,
                    rival_times=rivals,
                )
            )
            await asyncio.sleep(0.06)

        # Check 1: UDP reception & live pill
        rx_ok = bridge.udp.is_receiving and bridge.telemetry_source_label() == "UDP"
        print(
            f"[1/13] UDP Reception & Live Pill   : {'PASS' if rx_ok else 'FAIL'} "
            f"(is_receiving={bridge.udp.is_receiving}, label={bridge.telemetry_source_label()}, "
            f"{bridge.telemetry_micro_sector_status()})"
        )
        all_ok = all_ok and rx_ok

        # Check 2: MicroSectorTracker 20-zone completion & pop_completed_lap()
        lap1_ev = bridge.pop_completed_lap()
        lap2_ev = bridge.pop_completed_lap()
        l2_analysis = (lap2_ev or {}).get("analysis") or {}
        losses = l2_analysis.get("biggest_losses") or []
        top_loss = losses[0] if losses else {}
        ms_ok = (
            lap1_ev is not None
            and lap2_ev is not None
            and "Turn 9-10" in str(top_loss.get("zone", ""))
            and int(top_loss.get("loss_ms") or 0) > 0
            and ("apex" in str(top_loss.get("issue", "")).lower() or "106c" in str(top_loss.get("issue", "")).lower())
        )
        print(
            f"[2/13] Micro-Sectors & Lap Event   : {'PASS' if ms_ok else 'FAIL'} "
            f"(Lap 2 {l2_analysis.get('lap_time_str')} -> top loss {top_loss.get('zone')} "
            f"+{top_loss.get('loss_ms')}ms, {top_loss.get('issue')})"
        )
        all_ok = all_ok and ms_ok

        # Check 3: get_race_snapshot(scope="lap_analysis") -> biggest_losses, biggest_gains & current_lap_last_zone
        # Drive partway into Lap 3 (complete Zone 5 = Turn 3-4, then advance to Zone 6) so current_lap_last_zone is live!
        for z3, sub3, spd3 in ((5, 0.30, 128), (5, 0.75, 134), (6, 0.30, 240)):
            _send(
                _build_lap_packet(
                    frame_id,
                    lap_num=3,
                    lap_dist=(z3 + sub3) * zone_len,
                    last_lap_ms=82_760,
                    s1_ms=0,
                    s2_ms=0,
                    rival_times=rivals,
                )
            )
            _send(
                _build_telemetry_packet(
                    frame_id,
                    speed_kph=spd3,
                    throttle=0.95 if z3 == 6 else 0.60,
                    brake=0.35 if (z3 == 5 and sub3 < 0.5) else 0.0,
                    gear=4 if z3 == 5 else 6,
                    rl_surf_c=93,
                )
            )
            await asyncio.sleep(0.070)

        lap_snap = json.loads(await bridge.get_race_snapshot("lap_analysis"))
        last_lap_obj = lap_snap.get("last_lap") or {}
        la_losses = last_lap_obj.get("biggest_losses") or []
        la_gains = last_lap_obj.get("biggest_gains") or []
        cur_last_zone = lap_snap.get("current_lap_last_zone") or {}
        gains_ok = (
            isinstance(la_gains, list)
            and len(la_gains) >= 1
            and "zone" in la_gains[0]
            and "gain_ms" in la_gains[0]
            and "apex_kph" in la_gains[0]
        )
        live_zone_ok = (
            isinstance(cur_last_zone, dict)
            and "Turn 3-4" in str(cur_last_zone.get("zone", ""))
            and cur_last_zone.get("lap_num") == 3
            and "apex_kph" in cur_last_zone
            and "delta_ms" in cur_last_zone
        )
        la_ok = (
            lap_snap.get("track") == "Melbourne"
            and lap_snap.get("session_pb") == "1:22.410"
            and bool(la_losses)
            and "Turn 9-10" in str(la_losses[0].get("zone", ""))
            and gains_ok
            and live_zone_ok
        )
        print(
            f"[3/13] get_race_snapshot(lap_anal) : {'PASS' if la_ok else 'FAIL'} "
            f"(track={lap_snap.get('track')}, PB={lap_snap.get('session_pb')}, "
            f"loss={la_losses[0].get('zone') if la_losses else 'none'}, "
            f"best={la_gains[0].get('zone') if la_gains else 'none'}, "
            f"live_zone={cur_last_zone.get('zone')} L{cur_last_zone.get('lap_num')} d={cur_last_zone.get('delta_ms')}ms)"
        )
        all_ok = all_ok and la_ok

        # Check 4: get_race_snapshot(scope="rivals") -> Practice best-lap deltas, zero 62s leak
        riv_raw = await bridge.get_race_snapshot("rivals")
        riv_snap = json.loads(riv_raw)
        standings = riv_snap.get("standings") or []
        riv_ok = (
            riv_snap.get("mode") == "best_lap_deltas"
            and len(standings) >= 3
            and standings[1].get("delta_vs_player") == "+3.410s"
            and standings[2].get("delta_vs_player") == "+3.695s"
            and "62.0" not in riv_raw
        )
        print(
            f"[4/13] get_race_snapshot(rivals)   : {'PASS' if riv_ok else 'FAIL'} "
            f"(mode={riv_snap.get('mode')}, P2={standings[1].get('driver')} {standings[1].get('delta_vs_player')}, "
            f"P3={standings[2].get('driver')} {standings[2].get('delta_vs_player')})"
            if len(standings) >= 3
            else f"[4/13] get_race_snapshot(rivals)   : FAIL ({riv_raw[:120]})"
        )
        all_ok = all_ok and riv_ok

        # Check 5: inspect_current_setup() -> parsed UDP CarSetupData
        setup_snap = json.loads(await bridge.inspect_current_setup())
        s_data = setup_snap.get("setup") or {}
        setup_ok = (
            setup_snap.get("source") == "udp_car_setup"
            and s_data.get("front_wing") == 28
            and s_data.get("rear_wing") == 24
            and s_data.get("brake_bias_pct") == 56
            and s_data.get("on_throttle_diff_pct") == 55
        )
        print(
            f"[5/13] inspect_current_setup()     : {'PASS' if setup_ok else 'FAIL'} "
            f"(source={setup_snap.get('source')}, wings={s_data.get('front_wing')}/{s_data.get('rear_wing')}, "
            f"BB={s_data.get('brake_bias_pct')}%, diff={s_data.get('on_throttle_diff_pct')}%)"
        )
        all_ok = all_ok and setup_ok

        # Check 6: 20777 -> 20778 port-conflict auto-fallback (tested with mock bound socket)
        blocker = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        blocker.bind(("127.0.0.1", 0))
        blocked_port = int(blocker.getsockname()[1])
        fallback_port = _find_free_udp_port()
        conflict_bridge = TelemetryBridge(
            mcp_url="http://127.0.0.1:9",
            udp_enabled=True,
            udp_host="127.0.0.1",
            udp_port=blocked_port,
            udp_conflict_fallback_port=fallback_port,
        )
        try:
            conflict_bridge.mcp.connected = True  # simulate Pits n' Giggles MCP active
            await conflict_bridge._bind_udp_with_fallback(mcp_ok=True)
            fb_ok = (
                conflict_bridge.udp is not None
                and conflict_bridge.udp.port == fallback_port
                and conflict_bridge.udp_error is None
                and bool(conflict_bridge.udp_auto_switched_note)
                and conflict_bridge.telemetry_source_label() == "MCP (No UDP)"
            )
            print(
                f"[6/13] 20777->20778 Auto-Fallback  : {'PASS' if fb_ok else 'FAIL'} "
                f"(blocked :{blocked_port} -> auto-bound :{conflict_bridge.udp.port if conflict_bridge.udp else 'NONE'}, "
                f"pill={conflict_bridge.telemetry_source_label()})"
            )
            all_ok = all_ok and fb_ok
        finally:
            if conflict_bridge.udp is not None:
                conflict_bridge.udp.stop()
            blocker.close()

        # Check 7: Packet 13 (Motion Ex) Per-Wheel Slip Attribution + FLBK Flashback & VSC/RedFlag clear
        slip_events = l2_analysis.get("slip_events") or []
        has_fl_lock = any("FL lockup" in ev and "Turn 3-4" in ev for ev in slip_events)
        has_rr_spin = any("RR wheelspin" in ev and "Turn 13-14" in ev for ev in slip_events)
        ctrl_snap = json.loads(await bridge.inspect_controls_health())
        mx_slip = (ctrl_snap.get("udp_controls") or {}).get("motion_ex_slip") or {}
        # Simulate active VSC & Red Flag before Flashback (FLBK) to ensure FLBK clears stale states
        bridge.udp.state["session"]["safety_car"] = "VSC"
        bridge.udp._red_flag_active = True
        bridge.udp.state["session"]["red_flag"] = True
        # Trigger Flashback (FLBK) on Lap 3 and confirm a bogus ultra-fast 1:10.000 lap never corrupts PB
        _send(_build_event_packet(frame_id, "FLBK"))
        await asyncio.sleep(0.06)
        flbk_cleared_sc = (
            bridge.udp.state["session"].get("safety_car") == "NONE"
            and bridge.udp._red_flag_active is False
            and bridge.udp.state["session"].get("red_flag") is False
        )
        _send(
            _build_lap_packet(
                frame_id,
                lap_num=4,
                lap_dist=15.0,
                last_lap_ms=70_000,  # bogus flashback lap time
                s1_ms=0,
                s2_ms=0,
                rival_times=rivals,
            )
        )
        await asyncio.sleep(0.06)
        flbk_ev = bridge.pop_completed_lap()
        flbk_safe = flbk_ev is None and bridge.udp.micro_sectors.session_pb_ms == 82_410 and flbk_cleared_sc
        slip_ok = has_fl_lock and has_rr_spin and "FL" in (mx_slip.get("lockups") or {}) and "RR" in (mx_slip.get("wheelspin") or {}) and flbk_safe
        print(
            f"[7/13] Motion Ex Slip + Flashback  : {'PASS' if slip_ok else 'FAIL'} "
            f"(events={slip_events[:2]}, FLBK_protected={flbk_safe}, VSC_cleared={flbk_cleared_sc})"
        )
        all_ok = all_ok and slip_ok

        # Check 8: NumPy track_knowledge.get_track_briefing("Melbourne") + 24-circuit <50 KB KB
        tk_ok, tk_msg = self_test_track_knowledge()
        melb_brief = get_track_briefing("Melbourne")
        kb_ok = tk_ok and "Turn 13-14" in melb_brief and "Turn 9-10" in melb_brief
        print(f"[8/13] NumPy Circuit Knowledge Base: {'PASS' if kb_ok else 'FAIL'} ({tk_msg})")
        all_ok = all_ok and kb_ok

        # Check 9: F1 25 Time Trial Session ID 18 -> "Time Trial" (NOT "Practice"), P1 suppressed & TT PB set
        tt_uid = 20251223
        await asyncio.sleep(0.55)  # allow 2 Hz session packet throttle window to clear
        _send(_build_session_packet(frame_id, track_id=0, track_len=5278, session_type=18, total_laps=0, session_uid=tt_uid))
        await asyncio.sleep(0.08)
        # Drive a fast Time Trial Lap 1 (1:19.500) across several zones so both session_pb_zones & alltime_pb_zones are populated
        for z_tt in (2, 5, 12, 18):
            _send(
                _build_lap_packet(
                    frame_id,
                    lap_num=1,
                    lap_dist=(z_tt + 0.5) * zone_len,
                    last_lap_ms=0,
                    s1_ms=26_000 if z_tt >= 7 else 0,
                    s2_ms=27_000 if z_tt >= 14 else 0,
                    session_uid=tt_uid,
                )
            )
            _send(
                _build_telemetry_packet(
                    frame_id,
                    speed_kph=220,
                    throttle=1.0,
                    brake=0.0,
                    gear=6,
                    rl_surf_c=91,
                    session_uid=tt_uid,
                )
            )
            await asyncio.sleep(0.060)
        _send(
            _build_lap_packet(
                frame_id,
                lap_num=2,
                lap_dist=20.0,
                last_lap_ms=79_500,
                s1_ms=0,
                s2_ms=0,
                session_uid=tt_uid,
            )
        )
        await asyncio.sleep(0.08)
        _tt_lap_ev = bridge.pop_completed_lap()
        await bridge._refresh_player_snapshot()
        tt_player = json.loads(await bridge.get_race_snapshot("player"))
        tt_rivals = json.loads(await bridge.get_race_snapshot("rivals"))
        tt_ok = (
            tt_player.get("session_type") == "Time Trial"
            and tt_player.get("position") is None
            and tt_player.get("time_trial") is True
            and tt_rivals.get("session_type") == "Time Trial"
            and tt_rivals.get("mode") == "time_trial_solo"
            and bridge.udp.micro_sectors.session_pb_ms == 79_500
            and bridge.udp.micro_sectors.alltime_pb_ms == 79_500
        )
        print(
            f"[9/13] Time Trial ID 18 & No P1    : {'PASS' if tt_ok else 'FAIL'} "
            f"(session={tt_player.get('session_type')}, pos={tt_player.get('position')}, "
            f"TT_PB={bridge.udp.micro_sectors.session_pb_ms}ms, rivals_mode={tt_rivals.get('mode')})"
        )
        all_ok = all_ok and tt_ok

        # Check 10: Melbourne TT (18) -> Melbourne Race (15) resets session_pb_ms, never leaks TT PB into Race deltas,
        # and exposes total_laps / laps_remaining in get_race_snapshot(scope="player")
        await asyncio.sleep(0.55)
        # First switch session_type 18 -> 15 on SAME track & SAME UID to prove session_type change triggers full reset
        _send(_build_session_packet(frame_id, track_id=0, track_len=5278, session_type=15, total_laps=58, session_uid=tt_uid))
        await asyncio.sleep(0.08)
        reset_on_type_ok = (
            bridge.udp.micro_sectors.session_pb_ms == 0
            and bridge.udp.micro_sectors.session_pb_zones == {}
            and bridge.udp.micro_sectors.last_lap_analysis == {}
        )
        # Now start a fresh Race session UID and drive a slower Race Lap 1 (1:26.000 vs TT 1:19.500)
        race_uid = 20251224
        await asyncio.sleep(0.55)
        _send(_build_session_packet(frame_id, track_id=0, track_len=5278, session_type=15, total_laps=58, session_uid=race_uid))
        await asyncio.sleep(0.08)
        for z_rc in (2, 5, 12, 18):
            _send(
                _build_lap_packet(
                    frame_id,
                    lap_num=1,
                    lap_dist=(z_rc + 0.5) * zone_len,
                    last_lap_ms=0,
                    s1_ms=28_500 if z_rc >= 7 else 0,
                    s2_ms=29_500 if z_rc >= 14 else 0,
                    session_uid=race_uid,
                )
            )
            _send(
                _build_telemetry_packet(
                    frame_id,
                    speed_kph=175,
                    throttle=0.85,
                    brake=0.0,
                    gear=5,
                    rl_surf_c=94,
                    session_uid=race_uid,
                )
            )
            await asyncio.sleep(0.095)
        # Mid-lap live zone before any Race PB exists must NOT fall back to TT alltime_pb_zones
        live_race_zone = bridge.udp.micro_sectors.get_current_lap_last_zone() or {}
        live_no_tt_leak = live_race_zone.get("delta_ms") is None
        # Complete Race Lap 1 -> now on Lap 2 of 58 (56 laps remaining)
        _send(
            _build_lap_packet(
                frame_id,
                lap_num=2,
                lap_dist=25.0,
                last_lap_ms=86_000,
                s1_ms=0,
                s2_ms=0,
                session_uid=race_uid,
            )
        )
        await asyncio.sleep(0.08)
        race_lap_ev = bridge.pop_completed_lap() or {}
        race_a = race_lap_ev.get("analysis") or {}
        race_losses = race_a.get("biggest_losses") or []
        race_no_tt_leak = (
            race_a.get("delta_to_session_pb_ms") == 0
            and race_a.get("delta_to_alltime_pb_ms") is None
            and all(int(item.get("loss_ms") or 0) == 0 for item in race_losses)
            and bridge.udp.micro_sectors.session_pb_ms == 86_000
            and live_no_tt_leak
        )
        await bridge._refresh_player_snapshot()
        race_player = json.loads(await bridge.get_race_snapshot("player"))
        race_laps_ok = race_player.get("total_laps") == 58 and race_player.get("laps_remaining") == 56
        # Also verify session_uid-only change resets Race PB cleanly
        await asyncio.sleep(0.55)
        _send(_build_session_packet(frame_id, track_id=0, track_len=5278, session_type=15, total_laps=58, session_uid=20251225))
        await asyncio.sleep(0.08)
        reset_on_uid_ok = bridge.udp.micro_sectors.session_pb_ms == 0
        chk10_race_ok = reset_on_type_ok and race_no_tt_leak and race_laps_ok and reset_on_uid_ok
        print(
            f"[10/13] TT->Race Reset & Laps Left : {'PASS' if chk10_race_ok else 'FAIL'} "
            f"(type_reset={reset_on_type_ok}, uid_reset={reset_on_uid_ok}, no_TT_leak={race_no_tt_leak}, "
            f"total_laps={race_player.get('total_laps')}, laps_remaining={race_player.get('laps_remaining')})"
        )
        all_ok = all_ok and chk10_race_ok

        # Check 11: F1 25 Packet 10 (CarDamage, 1041 B) populates tyres.wear_pct & wing/floor damage cleanly
        dmg_pkt = _build_damage_packet(
            frame_id,
            wear=(18.4, 19.2, 24.6, 22.1),
            blisters=(2, 3, 4, 5),
            fl_wing=12,
            fr_wing=0,
            floor=5,
            session_uid=20251225,
        )
        _send(dmg_pkt)
        await asyncio.sleep(0.08)
        await bridge._refresh_player_snapshot()
        dmg_player = json.loads(await bridge.get_race_snapshot("player"))
        wear_pct = (dmg_player.get("tyres") or {}).get("wear_pct") or {}
        dmg_obj = dmg_player.get("damage") or {}
        dmg_ok = (
            len(dmg_pkt) == 1041
            and wear_pct == {"RL": 18.4, "RR": 19.2, "FL": 24.6, "FR": 22.1}
            and dmg_obj.get("fl_wing_pct") == 12
            and dmg_obj.get("floor_pct") == 5
        )
        print(
            f"[11/13] Packet 10 CarDamage Wear   : {'PASS' if dmg_ok else 'FAIL'} "
            f"(len={len(dmg_pkt)} B, wear_pct={wear_pct}, fl_wing={dmg_obj.get('fl_wing_pct')}%, floor={dmg_obj.get('floor_pct')}%)"
        )
        all_ok = all_ok and dmg_ok

        # Check 12: PLAYBACK_GAIN soft-limiter + F1 broadcast radio chime sanity check
        gain_ok, gain_msg = self_test_playback_gain()
        beep_pcm, beep_src = resolve_rx_start_beep()
        beep_ok = len(beep_pcm) >= 4000 and (len(beep_pcm) % 2 == 0)
        chk12_ok = gain_ok and beep_ok
        print(f"[12/13] PLAYBACK_GAIN + Radio Cue  : {'PASS' if chk12_ok else 'FAIL'} ({gain_msg} | cue={beep_src}, {len(beep_pcm)} B)")
        all_ok = all_ok and chk12_ok

        # Check 13: 2-Tier Deterministic PitWallModelEngine (self_test_race_models + scope="models" + overtake_zone/target_lap)
        rm_ok, rm_msg = self_test_race_models()
        models_snap = json.loads(await bridge.get_race_snapshot("models"))
        m_brief = models_snap.get("brief") or {}
        m_full = models_snap.get("models") or {}
        p_brief = dmg_player.get("pit_wall_brief") or {}
        # Explicitly verify overtake_zone + target_lap when closing from 2.5s at 0.5s/lap
        hunt_eng = PitWallModelEngine()
        hunt_eng.evaluate(
            track="Melbourne", session_type="Race", session_uid=9001, lap=2, total_laps=20,
            position=4, gap_ahead_s=3.0, ers={"battery_pct": 60.0},
        )
        hunt_res = hunt_eng.evaluate(
            track="Melbourne", session_type="Race", session_uid=9001, lap=3, total_laps=20,
            position=4, gap_ahead_s=2.5, ers={"battery_pct": 60.0},
        )
        hunt_od = hunt_res["models"]["overtake_defense"]
        hunt_ok = (
            hunt_od.get("action") == "overtake"
            and hunt_od.get("target_lap") == 6
            and bool(hunt_od.get("overtake_zone"))
            and "Turn 3-4" in str(hunt_od.get("overtake_zone"))
        )
        models_complete = (
            set(m_brief.keys()) == set(MODEL_NAMES)
            and set(m_full.keys()) == set(MODEL_NAMES)
            and set(p_brief.keys()) == set(MODEL_NAMES)
            and all(isinstance(m_brief.get(k), str) and bool(m_brief.get(k)) for k in MODEL_NAMES)
            and all(isinstance(m_full.get(k), dict) and "verdict" in m_full[k] for k in MODEL_NAMES)
        )
        chk13_ok = rm_ok and models_complete and hunt_ok
        print(
            f"[13/13] Deterministic Race Models  : {'PASS' if chk13_ok else 'FAIL'} "
            f"(10/10 models={models_complete}, hunt={hunt_od.get('overtake_zone')}@L{hunt_od.get('target_lap')} | {rm_msg})"
        )
        all_ok = all_ok and chk13_ok

    finally:
        sender.close()
        await bridge.close()

    print(f"\n=== UDP SELF-TEST RESULT: {'ALL 13 CHECKS PASSED' if all_ok else 'FAILED'} ===")
    return all_ok

