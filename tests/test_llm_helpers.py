"""Offline tests for llm_helpers.py (steps parser & proposal-only persona evolution)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

import llm_helpers


class _DummyResponse:
    def __init__(self, body: dict[str, Any], status_code: int = 200) -> None:
        self._body = body
        self.status_code = status_code

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict[str, Any]:
        return self._body


class _DummyAsyncClient:
    def __init__(self, responses: list[_DummyResponse]) -> None:
        self._responses = list(responses)
        self.urls: list[str] = []

    async def __aenter__(self) -> "_DummyAsyncClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None

    async def post(self, url: str, headers: dict[str, str], json: dict[str, Any]) -> _DummyResponse:
        self.urls.append(url)
        if not self._responses:
            raise RuntimeError("No mocked HTTP response remaining")
        return self._responses.pop(0)


def test_call_text_model_parses_steps_model_output_only(monkeypatch) -> None:
    body = {
        "steps": [
            {
                "type": "thought",
                "content": [{"type": "text", "text": "Internal chain of thought"}],
            },
            {
                "type": "model_output",
                "content": [
                    {"type": "image", "data": "ignored"},
                    {"type": "text", "text": ""},
                    {"type": "text", "text": "First line."},
                    {"type": "tool_call", "name": "ignored"},
                    {"type": "text", "text": "Second line."},
                ],
            },
            {
                "type": "model_output",
                "content": [
                    {"type": "text", "text": "Third line."},
                ],
            },
        ]
    }
    dummy = _DummyAsyncClient([_DummyResponse(body)])
    monkeypatch.setattr(llm_helpers.httpx, "AsyncClient", lambda timeout=15.0: dummy)

    result = asyncio.run(llm_helpers.call_text_model("test-key", "gemini-4-hydrogen", "Prompt"))
    assert result == "First line.\nSecond line.\nThird line."
    assert len(dummy.urls) == 1
    assert dummy.urls[0] == llm_helpers.INTERACTIONS_URL


def test_call_text_model_rejects_retired_outputs_and_never_returns_raw_json(monkeypatch) -> None:
    retired_body = {"outputs": [{"text": "legacy text"}]}
    empty_fb = {"candidates": []}
    # Primary fails with RuntimeError (no model_output); all 3 generateContent fallbacks return empty candidates
    dummy = _DummyAsyncClient(
        [
            _DummyResponse(retired_body),
            _DummyResponse(empty_fb),
            _DummyResponse(empty_fb),
            _DummyResponse(empty_fb),
        ]
    )
    monkeypatch.setattr(llm_helpers.httpx, "AsyncClient", lambda timeout=15.0: dummy)

    with pytest.raises(RuntimeError, match="No model_output text"):
        asyncio.run(llm_helpers.call_text_model("test-key", "gemini-4-hydrogen", "Prompt"))


def test_call_text_model_falls_back_when_steps_has_no_model_output_text(monkeypatch) -> None:
    no_text_steps = {
        "steps": [
            {"type": "thought", "content": [{"type": "text", "text": "Thinking only"}]},
            {"type": "model_output", "content": [{"type": "image", "url": "x"}]},
        ]
    }
    fb_body = {"candidates": [{"content": {"parts": [{"text": "Fallback answer"}]}}]}
    dummy = _DummyAsyncClient([_DummyResponse(no_text_steps), _DummyResponse(fb_body)])
    monkeypatch.setattr(llm_helpers.httpx, "AsyncClient", lambda timeout=15.0: dummy)

    result = asyncio.run(llm_helpers.call_text_model("test-key", "gemini-4-hydrogen", "Prompt"))
    assert result == "Fallback answer"
    assert len(dummy.urls) == 2
    assert ":generateContent" in dummy.urls[1]


def test_evolve_persona_writes_proposal_and_preserves_original(tmp_path: Path, monkeypatch, capsys) -> None:
    original_content = (
        "# Elena Moretti\n\n"
        "## Evolving Relationship\n"
        "<!-- EVOLVING_RELATIONSHIP_START -->\n"
        "- Original protected chemistry note.\n"
        "<!-- EVOLVING_RELATIONSHIP_END -->\n"
    )
    persona_path = tmp_path / "persona.md"
    persona_path.write_text(original_content, encoding="utf-8")
    original_bytes = persona_path.read_bytes()

    session_log = tmp_path / "session.log"
    session_log.write_text(
        "\n".join(
            [
                "[19:00:01] [You] Box this lap?",
                "[19:00:03] [Elena] Stay out, clear air ahead.",
                "[19:01:10] [You] Rear snapped in Turn 9.",
                "[19:01:12] [Elena] Copy, front wing intact.",
            ]
        ),
        encoding="utf-8",
    )

    async def _fake_call_text_model(api_key: str, model: str, prompt: str, timeout: float = 18.0) -> str:
        return "- Prefers clipped race-pace calls.\n- Watch rear snap in fast chicanes."

    monkeypatch.setattr(llm_helpers, "call_text_model", _fake_call_text_model)

    asyncio.run(
        llm_helpers.evolve_persona_after_session(
            api_key="test-key",
            model="gemini-4-hydrogen",
            persona_path=persona_path,
            session_log_path=session_log,
            engineer_name="Elena",
            driver_name="Driver",
        )
    )

    proposal_path = tmp_path / "persona.proposed.md"
    assert proposal_path.exists()
    # Original persona.md must remain byte-for-byte identical
    assert persona_path.read_bytes() == original_bytes

    proposed_text = proposal_path.read_text(encoding="utf-8")
    assert "- Prefers clipped race-pace calls." in proposed_text
    assert "- Watch rear snap in fast chicanes." in proposed_text

    captured = capsys.readouterr()
    assert "[Persona] Review persona.proposed.md, then copy it over persona.md." in captured.out
