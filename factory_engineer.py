"""Engineer #2 — Marco (Factory Systems Engineer) for F1 25 AI Race Engineer.

Runs ONLY after a session ends (AUTO_FACTORY_ON_EXIT=true) or explicitly via
`run_engineer.bat --factory` — never mid-lap so F1 25 keeps full FPS.

Provides:
- Quiet rotating error logging (`engineer_errors.log`, ~200 KB max)
- Atomic ticket queue (`factory_queue.json`) written by Elena on track
- Automatic `.backups/<timestamp>/` snapshots + one-command `--rollback`
- `gemini-4-hydrogen` (Interactions API) surgical patch spec generator -> `pending_patch_prompt.md` + clipboard
- Visible CMD patcher window launching AGY_CMD (`agy` / `antigravity` / `gemini`), validating, and restarting Elena
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
from datetime import datetime
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from llm_helpers import call_text_model

SNAPSHOT_FILES = (
    "main.py",
    "config.py",
    "audio_engine.py",
    "llm_helpers.py",
    "alerts.py",
    "preflight.py",
    "telemetry_client.py",
    "race_models.py",
    "track_knowledge.py",
    "micro_sectors.py",
    "memory_store.py",
    "factory_engineer.py",
    "ui_panel.py",
    "wheel_input.py",
    "requirements.txt",
)

MAX_BACKUPS_KEPT = 10
ERROR_LOG_MAX_BYTES = 200_000


# ---------------------------------------------------------------------------
# Quiet Rotating Error Logger (`engineer_errors.log`, max ~200 KB)
# ---------------------------------------------------------------------------


def setup_error_logger(project_dir: Path) -> logging.Logger:
    """Configure a lightweight rotating file logger that stays silent on stdout."""
    logger = logging.getLogger("f125_race_engineer.errors")
    logger.setLevel(logging.ERROR)
    logger.propagate = False

    log_path = project_dir / "engineer_errors.log"
    for h in list(logger.handlers):
        if isinstance(h, RotatingFileHandler) and Path(h.baseFilename).resolve() == log_path.resolve():
            return logger

    handler = RotatingFileHandler(
        log_path,
        maxBytes=ERROR_LOG_MAX_BYTES,
        backupCount=2,
        encoding="utf-8",
    )
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(handler)
    return logger


def log_runtime_error(logger: logging.Logger | None, context: str, exc: BaseException | str) -> None:
    """Log an exception or failed tool call quietly to engineer_errors.log."""
    if logger is None:
        return
    try:
        if isinstance(exc, BaseException):
            tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            logger.error("%s: %s\n%s", context, exc, tb.strip())
        else:
            logger.error("%s: %s", context, exc)
    except Exception:
        pass


def read_recent_errors(project_dir: Path, max_chars: int = 2500) -> str:
    log_path = project_dir / "engineer_errors.log"
    if not log_path.exists():
        return ""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace").strip()
        return text[-max_chars:] if len(text) > max_chars else text
    except Exception:
        return ""


# ---------------------------------------------------------------------------
# Atomic Factory Ticket Queue (`factory_queue.json`)
# ---------------------------------------------------------------------------


class FactoryTicketQueue:
    """Thread-safe, atomic JSON ticket queue shared between Elena (trackside) and Marco (factory)."""

    def __init__(self, path: str | Path):
        self.path = Path(path).resolve()
        self._lock = threading.Lock()
        self._data: dict[str, Any] = {"version": 1, "tickets": []}
        self.load()

    def load(self) -> dict[str, Any]:
        with self._lock:
            if not self.path.exists():
                self._data = {"version": 1, "tickets": []}
                self._write_atomic_unlocked()
                return self._data
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("tickets"), list):
                    self._data = raw
                else:
                    raise ValueError("Invalid factory queue JSON structure")
            except Exception as exc:
                backup_path = self.path.with_name(
                    f"{self.path.stem}.corrupt-{int(time.time())}.json"
                )
                try:
                    shutil.copy2(self.path, backup_path)
                except Exception as backup_exc:
                    print(
                        f"[Factory] Could not read {self.path.name} ({exc}) and backup failed "
                        f"({backup_exc}); refusing to overwrite."
                    )
                    raise
                print(
                    f"[Factory] Could not read {self.path.name} ({exc}); "
                    f"backed up corrupt file to {backup_path.name} and starting fresh."
                )
                self._data = {"version": 1, "tickets": []}
                self._write_atomic_unlocked()
            return self._data

    def _write_atomic_unlocked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self._data, indent=2, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.path.stem}_",
            suffix=".tmp",
            dir=str(self.path.parent),
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(payload)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def enqueue(
        self,
        kind: str,
        summary: str,
        details: str,
        priority: str = "normal",
        track: str = "",
        reported_by: str = "Elena",
    ) -> dict[str, Any]:
        norm_kind = "bug" if (kind or "").strip().lower() == "bug" else "feature"
        norm_prio = "high" if (priority or "").strip().lower() == "high" else "normal"
        clean_summary = " ".join((summary or "").split())[:160]
        clean_details = " ".join((details or "").split())[:600]
        if not clean_summary:
            return {"queued": False, "error": "Ticket summary cannot be empty."}

        now = datetime.now()
        with self._lock:
            tickets: list[dict[str, Any]] = self._data.setdefault("tickets", [])
            ticket_id = f"T-{now.strftime('%Y%m%d-%H%M%S')}-{len(tickets) + 1:02d}"
            ticket = {
                "id": ticket_id,
                "created_at": now.isoformat(timespec="seconds"),
                "status": "pending",
                "kind": norm_kind,
                "priority": norm_prio,
                "summary": clean_summary,
                "details": clean_details,
                "track": track or "",
                "reported_by": reported_by,
            }
            tickets.append(ticket)
            # Keep last 50 tickets total
            self._data["tickets"] = tickets[-50:]
            self._write_atomic_unlocked()

        return {
            "queued": True,
            "ticket_id": ticket_id,
            "kind": norm_kind,
            "priority": norm_prio,
            "summary": clean_summary,
        }

    def pending_tickets(self) -> list[dict[str, Any]]:
        self.load()
        with self._lock:
            pending = [t for t in self._data.get("tickets", []) if t.get("status") == "pending"]
        # High priority first, then chronological
        pending.sort(key=lambda t: (0 if t.get("priority") == "high" else 1, str(t.get("created_at", ""))))
        return pending

    def mark_applied(self, ticket_ids: list[str] | None = None) -> int:
        self.load()
        now_iso = datetime.now().isoformat(timespec="seconds")
        count = 0
        with self._lock:
            for t in self._data.get("tickets", []):
                if t.get("status") != "pending":
                    continue
                if ticket_ids is None or t.get("id") in ticket_ids:
                    t["status"] = "applied"
                    t["applied_at"] = now_iso
                    count += 1
            if count:
                self._write_atomic_unlocked()
        return count

    def verify_round_trip(self) -> tuple[bool, str]:
        """Non-destructive read/write self-test for `--test`."""
        probe_id = "__selftest_ticket__"
        try:
            with self._lock:
                original = json.loads(json.dumps(self._data))
                self._data.setdefault("tickets", []).append(
                    {"id": probe_id, "status": "test", "summary": "probe"}
                )
                self._write_atomic_unlocked()
            reloaded = json.loads(self.path.read_text(encoding="utf-8"))
            ok = any(t.get("id") == probe_id for t in reloaded.get("tickets", []))
            with self._lock:
                self._data = original
                self._write_atomic_unlocked()
            if not ok:
                return False, "Probe ticket missing after reload."
            return True, f"Read/write OK ({self.path.name})"
        except Exception as exc:
            return False, f"factory_queue.json self-test failed: {exc}"


# ---------------------------------------------------------------------------
# Backup & One-Command Rollback Manager (`.backups/<timestamp>/`)
# ---------------------------------------------------------------------------


class BackupManager:
    """Snapshots core project files before Marco patches and supports instant rollback."""

    def __init__(self, project_dir: Path):
        self.project_dir = project_dir.resolve()
        self.backups_dir = self.project_dir / ".backups"

    def create_backup(self, tag: str = "") -> Path:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        folder_name = f"{ts}_{tag}" if tag else ts
        dest = self.backups_dir / folder_name
        dest.mkdir(parents=True, exist_ok=True)

        for rel in SNAPSHOT_FILES:
            src = self.project_dir / rel
            if src.exists() and src.is_file():
                shutil.copy2(src, dest / rel)

        self._prune_old_backups()
        return dest

    def _prune_old_backups(self) -> None:
        if not self.backups_dir.exists():
            return
        dirs = sorted(
            [p for p in self.backups_dir.iterdir() if p.is_dir() and not p.name.startswith("_selftest")],
            key=lambda p: p.name,
            reverse=True,
        )
        for old in dirs[MAX_BACKUPS_KEPT:]:
            shutil.rmtree(old, ignore_errors=True)

    def latest_backup(self) -> Path | None:
        if not self.backups_dir.exists():
            return None
        dirs = sorted(
            [p for p in self.backups_dir.iterdir() if p.is_dir() and not p.name.startswith("_selftest")],
            key=lambda p: p.name,
            reverse=True,
        )
        return dirs[0] if dirs else None

    def rollback_latest(self) -> tuple[bool, str]:
        latest = self.latest_backup()
        if latest is None:
            return False, f"No backups found in {self.backups_dir}."
        restored: list[str] = []
        for rel in SNAPSHOT_FILES:
            src = latest / rel
            if src.exists() and src.is_file():
                shutil.copy2(src, self.project_dir / rel)
                restored.append(rel)
        if not restored:
            return False, f"Latest backup folder {latest.name} contained no snapshot files."
        return True, f"Restored {len(restored)} file(s) from .backups/{latest.name}: {', '.join(restored)}"

    def verify_round_trip(self) -> tuple[bool, str]:
        """Non-destructive snapshot verification for `--test`."""
        test_dir = self.backups_dir / f"_selftest_{datetime.now().strftime('%H%M%S')}"
        try:
            test_dir.mkdir(parents=True, exist_ok=True)
            copied = 0
            for rel in SNAPSHOT_FILES:
                src = self.project_dir / rel
                if src.exists() and src.is_file():
                    shutil.copy2(src, test_dir / rel)
                    copied += 1
            if copied == 0:
                return False, "No project files found to snapshot."
            return True, f"Snapshot OK ({copied} files verified in .backups/)"
        except Exception as exc:
            return False, f"Backup self-test failed: {exc}"
        finally:
            shutil.rmtree(test_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Codebase Summary Builder (compact context for Marco)
# ---------------------------------------------------------------------------


def _build_codebase_summary(project_dir: Path, tickets: list[dict[str, Any]]) -> str:
    """Create a compact structural overview + targeted excerpts for Marco's patch spec."""
    keywords: set[str] = set()
    for t in tickets:
        for word in f"{t.get('summary', '')} {t.get('details', '')}".lower().split():
            cleaned = "".join(ch for ch in word if ch.isalnum() or ch == "_")
            if len(cleaned) >= 4:
                keywords.add(cleaned)

    sections: list[str] = []
    for rel in SNAPSHOT_FILES:
        path = project_dir / rel
        if not path.exists():
            continue
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        defs = [
            f"L{i + 1}: {ln.strip()}"
            for i, ln in enumerate(lines)
            if ln.startswith(("def ", "async def ", "class "))
            or ln.startswith(("    def ", "    async def "))
        ]
        sections.append(f"### {rel} ({len(lines)} lines)\n" + "\n".join(defs[:30]))

        # Include small targeted snippets if ticket keywords match lines
        if keywords and rel.endswith(".py"):
            matched_ranges: list[tuple[int, int]] = []
            for idx, ln in enumerate(lines):
                low = ln.lower()
                if any(kw in low for kw in keywords):
                    start = max(0, idx - 2)
                    end = min(len(lines), idx + 5)
                    if not matched_ranges or start > matched_ranges[-1][1]:
                        matched_ranges.append((start, end))
                    else:
                        matched_ranges[-1] = (matched_ranges[-1][0], max(matched_ranges[-1][1], end))
                    if len(matched_ranges) >= 4:
                        break
            for s, e in matched_ranges[:3]:
                snippet = "\n".join(f"{n + 1}: {lines[n]}" for n in range(s, e))
                sections.append(f"Excerpt ({rel} L{s + 1}-L{e}):\n```python\n{snippet}\n```")

    return "\n\n".join(sections)[:9000]


# ---------------------------------------------------------------------------
# Marco's Cloud Text Model Health Check (shared resilient client in llm_helpers)
# ---------------------------------------------------------------------------


async def test_marco_endpoint(api_key: str, model: str = "gemini-4-hydrogen") -> tuple[bool, str]:
    """Quick connectivity check for Marco (shared resilient call_text_model)."""
    try:
        reply = await call_text_model(
            api_key,
            model,
            "Reply with exactly: MARCO_READY",
            timeout=15.0,
        )
        snippet = " ".join(reply.split())[:60]
        return True, f"{model} (with fallback) OK ({snippet})"
    except Exception as exc:
        return False, f"{model} check failed: {exc}"


def _copy_to_clipboard(text: str) -> bool:
    """Copy text to the Windows clipboard via `clip` (UTF-16 with BOM for Unicode safety)."""
    try:
        proc = subprocess.run(
            ["clip"],
            input=text.encode("utf-16"),
            check=True,
            capture_output=True,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _detect_coding_cli(preferred: str = "agy") -> str | None:
    """Find preferred coding CLI on PATH (checks AGY_CMD, agy, antigravity, gemini)."""
    candidates: list[str] = []
    for name in (preferred.strip(), "agy", "antigravity", "gemini"):
        if name and name not in candidates:
            candidates.append(name)
    for cmd in candidates:
        if shutil.which(cmd):
            return cmd
    return None


def _write_patcher_batch(
    project_dir: Path,
    prompt_file: Path,
    cli_cmd: str | None,
    factory_name: str,
    engineer_name: str,
) -> Path:
    """Generate the visible CMD patcher script that applies, validates, and restarts Elena."""
    runner_bat = project_dir / ".factory_apply.bat"

    if cli_cmd:
        cli_block = (
            f'echo Launching {cli_cmd} in "%CD%" with {prompt_file.name}...\r\n'
            f'echo (Patch specification is also copied to your clipboard.)\r\n'
            f'echo.\r\n'
            f'call {cli_cmd} "Read and apply every change specified in {prompt_file.name} inside this directory. Keep all changes minimal, async, EA-Anticheat-safe, and under 2%% CPU / 0%% GPU."\r\n'
            f'echo.\r\n'
            f'echo Press any key once patching is complete to run validation tests...\r\n'
            f'pause >nul\r\n'
        )
    else:
        cli_block = (
            f'echo No coding CLI (agy / antigravity / gemini) was found on PATH.\r\n'
            f'echo The surgical patch spec has been saved to:\r\n'
            f'echo   "%CD%\\{prompt_file.name}"\r\n'
            f'echo and copied to your Windows clipboard.\r\n'
            f'echo Paste it into Antigravity to apply, then press any key here to validate...\r\n'
            f'pause >nul\r\n'
        )

    py_files = " ".join(f for f in SNAPSHOT_FILES if f.endswith(".py"))
    script = (
        "@echo off\r\n"
        "setlocal\r\n"
        f"title {factory_name} - Factory Patcher\r\n"
        f'cd /d "{project_dir}"\r\n'
        "echo ============================================================\r\n"
        f"echo   {factory_name} (Factory Systems Engineer) - Patch Workflow\r\n"
        "echo ============================================================\r\n"
        "echo.\r\n"
        f"{cli_block}"
        "echo.\r\n"
        "echo [1/2] Syntax-checking all Python files...\r\n"
        f'".venv\\Scripts\\python.exe" -m py_compile {py_files}\r\n'
        "if errorlevel 1 goto :FAILED\r\n"
        "echo   Syntax check PASSED.\r\n"
        "echo.\r\n"
        "echo [2/2] Running self-test (run_engineer.bat --test)...\r\n"
        "set NO_PAUSE=1\r\n"
        "call run_engineer.bat --test\r\n"
        "if errorlevel 1 goto :FAILED\r\n"
        "echo.\r\n"
        "echo Validation PASSED! Marking factory tickets as applied...\r\n"
        '".venv\\Scripts\\python.exe" main.py --mark-factory-applied\r\n'
        "echo.\r\n"
        f"echo Relaunching {engineer_name} with the factory upgrade...\r\n"
        "set NO_PAUSE=\r\n"
        f'start "{engineer_name} - F1 25 Race Engineer" cmd /c run_engineer.bat\r\n'
        "echo Done. You may close this Factory window.\r\n"
        "exit /b 0\r\n"
        "\r\n"
        ":FAILED\r\n"
        "echo.\r\n"
        "echo ============================================================\r\n"
        "echo   VALIDATION FAILED! See the error output above.\r\n"
        "echo ============================================================\r\n"
        'choice /C YN /M "Rollback to the latest .backups snapshot now"\r\n'
        "if errorlevel 2 (\r\n"
        "    echo Keeping current files. You can rollback anytime with: run_engineer.bat --rollback\r\n"
        "    exit /b 1\r\n"
        ")\r\n"
        '".venv\\Scripts\\python.exe" main.py --rollback\r\n'
        "echo Rollback complete.\r\n"
        "exit /b 1\r\n"
    )
    runner_bat.write_text(script, encoding="utf-8", newline="")
    return runner_bat


async def run_factory_workflow(
    api_key: str,
    model: str,
    project_dir: Path,
    queue: FactoryTicketQueue,
    backups: BackupManager,
    *,
    agy_cmd: str = "agy",
    factory_name: str = "Marco",
    engineer_name: str = "Elena",
    launch_cmd: bool = True,
) -> bool:
    """Execute Marco's post-session factory pipeline when pending tickets exist."""
    pending = queue.pending_tickets()
    if not pending:
        print(f"[{factory_name}] No pending factory tickets in {queue.path.name}.")
        return False

    print(f"\n=== {factory_name} (Factory Systems Engineer) ===")
    print(f"[{factory_name}] Found {len(pending)} pending ticket(s) from {engineer_name}:")
    for t in pending:
        print(f"  - [{t.get('id')}] ({t.get('priority')}/{t.get('kind')}): {t.get('summary')}")

    # 1. Backup first
    backup_dir = backups.create_backup(tag="pre_factory")
    print(f"[{factory_name}] Snapshot saved -> .backups/{backup_dir.name}")

    # 2. Build Marco's surgical patch specification via gemini-4-hydrogen
    code_summary = _build_codebase_summary(project_dir, pending)
    recent_errors = read_recent_errors(project_dir)

    marco_prompt = f"""You are {factory_name}, the Factory Systems & Telemetry Software Engineer for the driver's F1 25 In-Ear AI Race Engineer (`F125_RaceEngineer`).
Trackside Race Engineer {engineer_name} escalated the following pending tickets from the pit wall.

STRICT ENGINEERING CONSTRAINTS:
- Keep every patch minimal, surgical, and async/non-blocking.
- 100% EA-Anticheat safe: read-only telemetry only (Pits n' Giggles MCP or UDP), ZERO memory writes, ZERO fake keypresses/macros.
- Preserve ultra-low gaming footprint (<2% CPU, <100 MB RAM, 0% GPU).
- Preserve Gemini 4 Live API rules (`v1beta`, `thinking_level="MINIMAL"`, NEVER pass `proactive_audio=False`).
- Preserve existing CLI flags (`--test`, `--learn`, `--factory`, `--rollback`, `--debrief`).

PENDING TICKETS (`factory_queue.json`):
{json.dumps(pending, indent=2, ensure_ascii=False)}

RECENT RUNTIME ERRORS (`engineer_errors.log`):
{recent_errors or "(none)"}

CURRENT PROJECT STRUCTURE & RELEVANT CODE:
{code_summary}

OUTPUT FORMAT (Markdown — implementation-ready patch specification for a coding agent):
1. Root-Cause / Requirement Analysis (bullet per ticket ID)
2. Exact File-by-File Changes (file path, function/class, exact edits to make)
3. Edge Cases & Verification Steps (what `py_compile` and `--test` must confirm)
"""

    print(f"[{factory_name}] Analyzing tickets with {model}...")
    try:
        patch_spec = await call_text_model(api_key, model, marco_prompt, timeout=45.0)
    except Exception as exc:
        print(f"[{factory_name}] Factory analysis failed ({exc}). Backup preserved at .backups/{backup_dir.name}")
        return False

    header = (
        f"# {factory_name} Factory Patch Specification\n"
        f"- Generated: {datetime.now().isoformat(timespec='seconds')}\n"
        f"- Backup snapshot: `.backups/{backup_dir.name}`\n"
        f"- Tickets: {', '.join(str(t.get('id')) for t in pending)}\n\n"
    )
    prompt_file = project_dir / "pending_patch_prompt.md"
    full_doc = header + patch_spec.strip() + "\n"
    prompt_file.write_text(full_doc, encoding="utf-8", newline="\n")
    copied = _copy_to_clipboard(full_doc)
    print(f"[{factory_name}] Patch spec written -> {prompt_file.name} (clipboard: {'copied' if copied else 'unavailable'})")

    # 3. Launch visible CMD patcher window with configured coding CLI
    if launch_cmd:
        detected_cli = _detect_coding_cli(agy_cmd)
        print(f"[{factory_name}] Coding CLI detected: {detected_cli or 'none (manual paste ready)'}")
        runner_bat = _write_patcher_batch(
            project_dir=project_dir,
            prompt_file=prompt_file,
            cli_cmd=detected_cli,
            factory_name=factory_name,
            engineer_name=engineer_name,
        )
        try:
            subprocess.Popen(
                ["cmd", "/c", "start", f"{factory_name} - Factory Patcher", "cmd", "/k", str(runner_bat)],
                cwd=str(project_dir),
            )
            print(f"[{factory_name}] Opened visible CMD patcher window.")
        except Exception as exc:
            print(f"[{factory_name}] Could not open CMD window automatically: {exc}")
            print(f"[{factory_name}] Run manually: {runner_bat}")

    return True
