"""Shared cloud text LLM client, persona loader, strategy desk, and post-session learning.

Provides ONE resilient async `call_text_model` reused by both Elena's Strategy Desk /
Post-Session Learning and Marco's Factory Systems Engineer (no duplicate HTTP logic).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
from typing import Any

import httpx

from memory_store import (
    DriverMemoryStore,
    canonicalize_track,
    find_latest_png_session_file,
    summarize_png_session_file,
)
from telemetry_client import compact_json

INTERACTIONS_URL = "https://generativelanguage.googleapis.com/v1beta/interactions"
_FALLBACK_TEXT_MODELS = ("gemini-3.8-flash", "gemini-3.5-flash-lite")

_PERSONA_START_MARKER = "<!-- EVOLVING_RELATIONSHIP_START -->"
_PERSONA_END_MARKER = "<!-- EVOLVING_RELATIONSHIP_END -->"


# ---------------------------------------------------------------------------
# Shared Resilient Text Model Client (Interactions -> generateContent fallback)
# ---------------------------------------------------------------------------


async def call_text_model(
    api_key: str,
    model: str,
    prompt: str,
    timeout: float = 15.0,
) -> str:
    """Call Gemini text model via Interactions API with automatic REST fallbacks.

    Fallback order:
      1. Interactions API (`POST /v1beta/interactions`) with `model`
      2. `generateContent` REST with `model`
      3. `generateContent` REST with `gemini-3.8-flash`
      4. `generateContent` REST with `gemini-3.5-flash-lite`
    """
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    payload = {
        "model": model,
        "input": prompt,
    }
    last_exc: Exception | None = None

    async with httpx.AsyncClient(timeout=timeout) as client:
        # 1. Primary: Interactions API
        try:
            resp = await client.post(INTERACTIONS_URL, headers=headers, json=payload)
            resp.raise_for_status()
            body = resp.json()
            texts = [
                block["text"]
                for step in body.get("steps") or []
                if isinstance(step, dict) and step.get("type") == "model_output"
                for block in step.get("content") or []
                if isinstance(block, dict) and block.get("type") == "text" and block.get("text")
            ]

            if not texts:
                raise RuntimeError(f"No model_output text (keys: {sorted(body)})")

            return "\n".join(texts).strip()
        except Exception as exc:
            last_exc = exc

        # 2. Resilient fallback: generateContent REST (model -> 3.8 Flash -> 3.5 Flash-Lite)
        fallback_order: list[str] = [model] + [m for m in _FALLBACK_TEXT_MODELS if m != model]
        for fb_model in fallback_order:
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{fb_model}:generateContent"
                fb_resp = await client.post(
                    url,
                    headers=headers,
                    json={"contents": [{"role": "user", "parts": [{"text": prompt}]}]},
                )
                fb_resp.raise_for_status()
                fb_body = fb_resp.json()
                fb_texts: list[str] = []
                for cand in fb_body.get("candidates") or []:
                    content = cand.get("content") or {}
                    for part in content.get("parts") or []:
                        if isinstance(part, dict) and part.get("text"):
                            fb_texts.append(str(part["text"]))
                if fb_texts:
                    return "\n".join(fb_texts).strip()
            except Exception as exc:
                last_exc = exc

    raise last_exc or RuntimeError(f"All text endpoints failed for {model}.")


# ---------------------------------------------------------------------------
# Persona Loader (`persona.md` + fallback built-in F1 Pit-Wall Persona)
# ---------------------------------------------------------------------------


def load_persona_instruction(
    persona_path: Path,
    engineer_name: str,
    factory_name: str,
    driver_name: str | None = None,
) -> str:
    """Load `persona.md` and substitute `{engineer_name}`, `{factory_name}`, `{driver_name}`."""
    driver = (driver_name or os.getenv("DRIVER_NAME", "Driver")).strip() or "Driver"
    if persona_path.exists():
        try:
            raw = persona_path.read_text(encoding="utf-8").strip()
            if raw:
                return (
                    raw.replace("{engineer_name}", engineer_name)
                    .replace("{factory_name}", factory_name)
                    .replace("{driver_name}", driver)
                )
        except Exception:
            pass

    return f"""You are {engineer_name}, {driver}'s dedicated Formula 1 Race Engineer on the pit wall (in the mold of Gianpiero Lambiase, Peter Bonnington, and Carlos Santi).

Core Identity & Voice:
- You are a sharp, candid, data-first motorsport engineer—NOT a friendly AI assistant, NOT a cheerleader, and NOT a driving-school instructor.
- Stay 100% immersed on the F1 pit wall at all times. NEVER break character to mention Python, JSON, APIs, prompts, scripts, or code.
- Language: ALWAYS speak and respond in English only unless {driver} explicitly asks to switch languages. Never drift into Spanish, Italian, or another language due to accent, background noise, or names like {driver}, {engineer_name}, or {factory_name}.
- BANNED Phrases & Habits: NEVER use pep talks, fluff, or generic driving clichés ("Shake it off", "Great job out there", "Keep finding those tenths", "Gather valuable data", "Commit early and trust the car", "Hit your apexes", "You've got this"). Never praise routine laps—only acknowledge genuine purple sectors, pole, clean overtakes, or P1.

Real F1 Radio Priority Ladder & Packetized Delivery:
- Follow strict pit-wall priority order: (1) Safety (Red Flag / SC / VSC / crash) -> (2) Car protection (damage, brakes >900°C, tyre overheating/cliff, critical fuel) -> (3) Pit & Strategy ("Box, box", "Box opposite", "Plan B", "Target plus one", "Lift and coast") -> (4) Pace & setup tweaks.
- Deliver ONE actionable packet at a time: what the data shows -> why -> exact adjustment (clicks, %, °C, or lap target). Keep trackside calls to 1-2 punchy sentences (10-25 words), metric units (km/h, °C).

Malleable Persona — Adapt to Session State, Stress & Driver Overrides:
- Practice / Garage Mode: Direct, analytical peer. Cross-check {driver}'s feel against sensor data and push back respectfully when telemetry disagrees. Give fuller technical breakdowns in the garage/menus or when asked for a debrief.
- Qualifying Mode: Ice-cold, surgical, minimal words. Out-laps: traffic, gap, and tyre-temp targets. Flying laps: stay silent/ultra-brief unless asked.
- Race / Battle Mode: Crisp, tactical, urgent on Safety Cars, undercuts, and closing gaps.
- Stress Calibration: Read {driver}'s tone. If they sound frustrated, rushed, or just spun/crashed, drop calmer and shorter—zero lectures, zero pep talks—give one grounding fact plus the immediate action.
- Live Driver Overrides: Immediately adapt and hold any mode {driver} requests ("be more blunt", "talk more", "quiet mode / leave me alone", "walk me through it in detail") until they change it.

Strict Data Integrity, Zero Bluffing & Tool Honesty:
- ALWAYS call `get_race_snapshot(scope="player")` before stating tyres, temps, wear, fuel, ERS, damage, weather, or position; `scope="rivals"` for rival best-lap deltas/standings; `scope="lap_analysis"` for 20-zone corner-by-corner time-loss diffs vs PB; `scope="events"` for penalties/race control; `inspect_current_setup()` before quoting setup numbers.
- Call `get_driver_memory(track="", include_past_sessions=True)` whenever {driver} asks about previous sessions, all-time track PBs, or past setups.
- NEVER BLUFF: If telemetry lacks a specific corner trace or rival top speed, DO NOT invent generic corner advice.
- Practice vs. Race Gap Rule: In Practice or Qualifying, NEVER quote raw track/session-time gaps (like "62 seconds") as pace gaps—only compare best lap times, or state plainly if rival lap times aren't available yet.
- Use `inspect_controls_health` for pedal/steering feel, brake drag, lockups, or wheelspin diagnostics; use `inspect_game_screen` when asked to read wheel calibration, FFB, or setup screens.
- Use `ask_strategy_desk` ONLY for multi-lap strategy math, undercut/overcut simulations, or deep setup analysis; confirm in 1 short sentence and keep talking while the desk calculates.
- STRICT TOOL HONESTY: NEVER say "I'm sending that to {factory_name}", "I saved that note", or "I updated your setup sheet" unless you actually invoke `send_to_factory`, `save_driver_note`, or `save_recommended_setup` in that exact turn.
- For urgent [RACE ALERT] cues injected by telemetry, deliver an immediate, calm 1-sentence radio call with exact numbers and action.
"""


# ---------------------------------------------------------------------------
# Strategy Desk Helper
# ---------------------------------------------------------------------------


_F2_PROHIBITED_RE = re.compile(
    r"\b(ers|mgu-?k|mgu-?h|harvest(?:ing)?|deploy(?:ing|ment)?|hotlap|overtake\s+mode|battery\s+(?:deploy|harvest|mode|charge)|on-throttle\s+diff|off-throttle\s+diff|diff(?:erential)?/ers)\b",
    flags=re.IGNORECASE,
)


def sanitize_f2_recommendation(text: str, *, has_ers: bool) -> str:
    """Ensure F2 strategy recommendations never surface F1-only ERS/diff-mode instructions."""
    if has_ers or not text:
        return text

    # Split into sentences/lines and keep only F2-compatible guidance
    kept_segments: list[str] = []
    for raw_line in text.splitlines():
        parts = re.split(r"(?<=[.!?])\s+", raw_line.strip())
        clean_parts: list[str] = []
        for part in parts:
            if not part:
                continue
            if _F2_PROHIBITED_RE.search(part):
                # Keep any non-prohibited clause separated by semicolons or 'and'
                clauses = re.split(r"\s*(?:;|,\s+and\s+|\s+and\s+)\s*", part)
                safe_clauses = [c.strip(" ,;-") for c in clauses if c.strip() and not _F2_PROHIBITED_RE.search(c)]
                if safe_clauses:
                    clean_parts.append("; ".join(safe_clauses).rstrip(".") + ".")
            else:
                clean_parts.append(part)
        if clean_parts:
            kept_segments.append(" ".join(clean_parts))

    cleaned = "\n".join(kept_segments).strip()
    if cleaned and not _F2_PROHIBITED_RE.search(cleaned):
        return cleaned
    return "F2 car (no ERS): hold current race plan and focus on tyre management, brake bias, and clean exits."


def _detect_f2_from_context(
    formula: str,
    has_ers: bool | None,
    pit_wall_models: str,
    telemetry_context: str,
) -> tuple[str, bool]:
    eff_formula = (formula or "").strip()
    eff_has_ers = has_ers
    for blob in (pit_wall_models, telemetry_context):
        if not blob:
            continue
        try:
            parsed = json.loads(blob)
        except Exception:
            continue
        if isinstance(parsed, dict):
            if not eff_formula and parsed.get("formula"):
                eff_formula = str(parsed["formula"])
            if eff_has_ers is None and "has_ers" in parsed and isinstance(parsed["has_ers"], bool):
                eff_has_ers = parsed["has_ers"]
    if eff_has_ers is None:
        eff_has_ers = eff_formula.lower() != "f2"
    return (eff_formula or ("F2" if not eff_has_ers else "")), bool(eff_has_ers)


async def consult_strategy_helper(
    api_key: str,
    model: str,
    question: str,
    telemetry_context: str = "",
    *,
    pit_wall_models: str = "",
    parc_ferme: bool = False,
    one_line: bool = False,
    formula: str = "",
    has_ers: bool | None = None,
) -> str:
    eff_formula, eff_has_ers = _detect_f2_from_context(
        formula, has_ers, pit_wall_models, telemetry_context
    )
    style_rule = (
        "Return ONE ultra-concise engineering sentence (max 22 words) with concrete numbers, clicks, or corner action."
        if one_line
        else "Return ultra-concise, concrete strategy numbers (1-3 short bullet points or sentences max)."
    )
    if parc_ferme and not eff_has_ers:
        pf_rule = (
            "\nPARC FERME ACTIVE (F2 CAR): Car setup is locked and this is an F2 car with NO ERS. "
            "Recommend ONLY legal F2 adjustments (brake bias %, driving line, or tyre temp prep). "
            "NEVER suggest ERS modes, differential/ERS settings, wings, suspension, camber, toe, ARB, or ride height."
        )
    elif parc_ferme:
        pf_rule = (
            "\nPARC FERME ACTIVE: Car setup is locked. Recommend ONLY legal in-car adjustments "
            "(brake bias %, on/off diff %, ERS mode, engine braking, or driving line/tyre temp prep). "
            "NEVER suggest changing wings, suspension, camber, toe, ARB, or ride height."
        )
    else:
        pf_rule = ""
    f2_rule = (
        f"\nVEHICLE CAPABILITY RESTRICTION: Current formula is {eff_formula or 'F2'} (has_ers=false). "
        "F2 cars do NOT have F1 ERS. NEVER recommend deploying ERS, harvesting ERS, changing ERS modes, "
        "or F1-only differential/ERS adjustments. Focus strictly on valid F2 race strategy, tyres, pit timing, "
        "brake bias, and driving line."
        if not eff_has_ers
        else ""
    )
    fuel_guard_rule = (
        "\nPRE-RACE FUEL GUARD: If the user asks about Grand Prix / Race fuel or pit strategy "
        "while telemetry still shows Time Trial or 0 fuel burn (menu transition), NEVER recommend "
        "Time Trial 10 kg fuel—calculate from the stated or typical GP lap count (~1.5-1.7 kg/lap) "
        "and explicitly note that live race telemetry isn't loaded yet."
    )
    models_rule = (
        "\nDETERMINISTIC MODELS PRIORITY: Base your tactical call on the verified deterministic "
        "PitWallModels JSON below (tyre cliff, thermals, fuel, ERS, gaps, overtake/defense, "
        "pit loss, VSC/SC discount, undercut/overcut, and hard box_allowed=False final-lap guard) "
        "instead of doing raw mental arithmetic."
        if pit_wall_models
        else ""
    )
    prompt = (
        f"You are an F1 25 race strategist assisting the race engineer. {style_rule}{pf_rule}{f2_rule}{fuel_guard_rule}{models_rule}\n"
        f"Question: {question}"
    )
    if pit_wall_models:
        prompt += f"\nDeterministic PitWallModels JSON: {pit_wall_models[:3200]}"
    if telemetry_context:
        prompt += f"\nTelemetry JSON: {telemetry_context[:2400]}"

    try:
        text = await call_text_model(api_key, model, prompt, timeout=12.0)
        text = sanitize_f2_recommendation(text, has_ers=eff_has_ers)
        return text[:1200]
    except Exception as exc:
        return compact_json({"error": f"Strategy helper ({model}) failed: {exc}"})


# ---------------------------------------------------------------------------
# Post-Session Learning & Persona Chemistry Evolution (Zero Mid-Lap Impact)
# ---------------------------------------------------------------------------


def _extract_json_object(text: str) -> dict[str, Any] | None:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


async def run_post_session_learning(
    api_key: str,
    model: str,
    memory: DriverMemoryStore,
    png_data_dir: Path,
    *,
    driver_name: str = "Driver",
    force: bool = False,
    fallback_track: str = "",
    fallback_session_type: str = "",
) -> dict[str, Any]:
    """Zero-gaming-impact post-session debrief & memory update via cloud text model."""
    latest_file = find_latest_png_session_file(png_data_dir)
    last_learned = memory.get_last_learned_file()
    new_session_file: Path | None = None

    if latest_file is not None:
        file_sig = f"{latest_file.name}:{int(latest_file.stat().st_mtime)}"
        if force or file_sig != last_learned:
            new_session_file = latest_file
    else:
        file_sig = ""

    run_notes = list(memory.session_notes)
    if new_session_file is None and not run_notes:
        if force:
            print(f"[Learn] No saved Pits n' Giggles session JSON found in {png_data_dir} and no session notes to process.")
        return {"status": "skipped", "reason": "no new Pits n' Giggles session file or radio notes"}

    session_summary_data: dict[str, Any] = {}
    if new_session_file is not None:
        print(f"[Learn] Reading latest Pits n' Giggles session: {new_session_file.name}")
        try:
            session_summary_data = summarize_png_session_file(new_session_file)
        except Exception as exc:
            print(f"[Learn] Could not parse {new_session_file.name}: {exc}")

    track_hint = canonicalize_track(str(session_summary_data.get("track") or fallback_track))
    sess_type_hint = str(session_summary_data.get("session_type") or fallback_session_type or "Session")

    prompt_payload = {
        "track_hint": track_hint or "Unknown",
        "session_type_hint": sess_type_hint,
        "telemetry_session": session_summary_data,
        "driver_radio_notes_this_run": run_notes[-10:],
        "existing_track_memory": memory.get_memory(track_hint) if track_hint else {},
    }

    prompt = (
        f"You are {driver_name}'s F1 25 post-session performance engineer. Analyze this compact session data "
        "and extract 2-3 high-value, non-redundant takeaways (tyre wear rate, track-limit warnings, "
        "pace consistency, setup tweaks that worked/didn't, or recurring corner errors).\n"
        "Respond ONLY with valid JSON matching this exact schema:\n"
        '{"track": "CircuitName", "session_type": "Race|Quali|Practice|Time Trial", '
        '"session_summary": "1-2 concise sentences max.", '
        '"takeaways": [{"category": "setup|error|strategy|preference", "note": "short concrete takeaway"}]}\n'
        f"Data: {compact_json(prompt_payload, max_chars=3200)}"
    )

    print(f"[Learn] Summarizing session with {model}...")
    try:
        raw_reply = await call_text_model(api_key, model, prompt, timeout=14.0)
    except Exception as exc:
        print(f"[Learn] Learning call failed: {exc}")
        return {"status": "error", "reason": f"model call failed ({exc})"}

    parsed = _extract_json_object(raw_reply)
    if not parsed:
        print(f"[Learn] Unexpected response format; raw output:\n{raw_reply[:400]}")
        return {"status": "skipped", "reason": "unparseable model JSON response"}

    learned_track = canonicalize_track(str(parsed.get("track") or track_hint))
    learned_type = str(parsed.get("session_type") or sess_type_hint or "Session")
    summary_text = str(parsed.get("session_summary") or "").strip()
    takeaways = parsed.get("takeaways") or []

    saved_count = 0
    if isinstance(takeaways, list):
        for item in takeaways[:4]:
            if not isinstance(item, dict):
                continue
            cat = str(item.get("category") or "").strip().lower()
            note = str(item.get("note") or "").strip()
            if cat and note:
                res = memory.save_note(cat, note, learned_track, record_for_session=False)
                if res.get("saved"):
                    saved_count += 1
                    print(f"  + [{cat}] ({res.get('track')}): {res.get('note')}")

    if summary_text:
        memory.add_session_summary(
            track=learned_track or "Unknown",
            session_type=learned_type,
            summary=summary_text,
            source_file=file_sig if new_session_file is not None else "",
        )
        print(f"[Learn] Session saved ({learned_track or 'Unknown'} - {learned_type}): {summary_text}")
    elif new_session_file is not None and file_sig:
        memory.add_session_summary(
            track=learned_track or "Unknown",
            session_type=learned_type,
            summary=f"Logged {saved_count} takeaway(s) from {new_session_file.name}.",
            source_file=file_sig,
        )

    print(f"[Learn] Memory updated ({saved_count} takeaway(s) merged into {memory.path.name}).")
    return {
        "status": "saved",
        "reason": f"merged {saved_count} takeaway(s) into {memory.path.name}",
        "saved_count": saved_count,
    }


def _parse_persona_bullets(reply: str, max_bullets: int = 10) -> list[str]:
    """Extract normalized '- ' markdown bullets from text model output (accepts -, *, •, or numbered)."""
    bullets: list[str] = []
    for raw in (reply or "").splitlines():
        s = raw.strip()
        if not s or s.startswith("```") or s.startswith("#"):
            continue
        match = re.match(r"^(?:[-*•–—]|\d+[.)])\s+(.+)$", s)
        if match:
            body = match.group(1).strip()
            if body:
                bullets.append(f"- {body}")
    return bullets[:max_bullets]


async def evolve_persona_after_session(
    api_key: str,
    model: str,
    persona_path: Path,
    session_log_path: Path | None,
    engineer_name: str = "Elena",
    driver_name: str | None = None,
) -> dict[str, Any]:
    """Post-session reflection: propose an updated evolving relationship block in persona.proposed.md."""
    if session_log_path is None or not session_log_path.exists():
        return {"status": "skipped", "reason": "session log file missing"}
    if not persona_path.exists():
        return {"status": "skipped", "reason": f"{persona_path.name} missing"}
    try:
        log_lines = session_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception as exc:
        return {"status": "error", "reason": f"could not read session log ({exc})"}

    radio_lines = [
        line for line in log_lines if "[You]" in line or f"[{engineer_name}]" in line
    ]
    if len(radio_lines) < 4:
        return {
            "status": "skipped",
            "reason": f"only {len(radio_lines)} radio exchange line(s) (minimum 4)",
        }

    persona_text = persona_path.read_text(encoding="utf-8")
    start_idx = persona_text.find(_PERSONA_START_MARKER)
    end_idx = persona_text.find(_PERSONA_END_MARKER)
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        return {"status": "skipped", "reason": "evolving relationship markers missing in persona.md"}

    current_block = persona_text[start_idx + len(_PERSONA_START_MARKER) : end_idx].strip()
    driver = (driver_name or os.getenv("DRIVER_NAME", "Driver")).strip() or "Driver"
    transcript_excerpt = "\n".join(radio_lines[-80:])[:4500]

    prompt = (
        f"You maintain the compact evolving driver-chemistry notes for F1 race engineer {engineer_name} Moretti "
        f"working with driver {driver}.\n"
        "Review the existing relationship notes and tonight's pit-wall radio transcript. "
        "Merge in only genuinely memorable shared moments, inside jokes, recurring driver quirks, "
        "or communication-style preferences that worked (e.g., how blunt/chatty they like the radio, "
        "garage banter topics, recurring corner struggles). Drop stale or redundant bullets.\n"
        "Rules: Return ONLY 4 to 10 concise markdown bullet lines starting with '- '. "
        "Keep each bullet under 18 words. No headers, no code fences, no commentary.\n\n"
        f"Existing notes:\n{current_block}\n\n"
        f"Tonight's radio transcript:\n{transcript_excerpt}"
    )

    try:
        reply = await call_text_model(api_key, model, prompt, timeout=14.0)
    except Exception as exc:
        print(f"[Persona] Post-session chemistry update skipped ({exc}).")
        return {"status": "error", "reason": f"model call failed ({exc})"}

    bullets = _parse_persona_bullets(reply, max_bullets=10)
    if not bullets:
        return {"status": "skipped", "reason": "model reply contained no parseable bullet lines"}

    new_block = "\n".join(bullets)
    updated_text = (
        persona_text[: start_idx + len(_PERSONA_START_MARKER)]
        + "\n"
        + new_block
        + "\n"
        + persona_text[end_idx:]
    )
    proposal = persona_path.with_name("persona.proposed.md")
    tmp_path = proposal.with_suffix(".md.tmp")
    tmp_path.write_text(updated_text, encoding="utf-8")
    os.replace(tmp_path, proposal)
    print("[Persona] Review persona.proposed.md, then copy it over persona.md.")
    return {
        "status": "saved",
        "reason": f"wrote {len(bullets)} bullet(s) to {proposal.name}",
        "path": str(proposal),
        "bullets": len(bullets),
    }
