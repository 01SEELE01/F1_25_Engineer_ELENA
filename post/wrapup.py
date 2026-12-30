"""Local-first, bounded-deadline (<25s) post-session wrap-up pipeline for ELENA.

Extracted from main.py during Audit Phase 5 (Step 6).
Architectural invariant: this module must NEVER import `main`.

Two-phase shutdown guarantee:
  - Phase A (Local Save First, zero network I/O): atomically persists local
    session records (transcript acknowledgement, standalone UDP summary in
    `driver_memory.json`) BEFORE any network/model call begins.
  - Phase B (Single Bounded Network Deadline <= 20s): runs post-session
    learning, `persona.proposed.md` generation, and optional factory workflow
    under ONE shared wall-clock deadline so `ui_panel.py`'s 25-second thread
    join never kills the worker thread mid-write.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
import sys
import time
from typing import Any, Awaitable, Callable

from config import AppConfig
from factory_engineer import (
    BackupManager,
    FactoryTicketQueue,
    log_runtime_error,
    run_factory_workflow,
)
from llm_helpers import (
    evolve_persona_after_session,
    run_post_session_learning,
)
from memory_store import DriverMemoryStore

DEFAULT_POST_SESSION_DEADLINE_S = 20.0


@dataclass
class WrapupResult:
    """Structured outcome of a two-phase post-session wrap-up."""

    phase_a_saved: bool = False
    standalone_summary_saved: bool = False
    learning_completed: bool = False
    persona_completed: bool = False
    factory_completed: bool = False
    timed_out: bool = False
    elapsed_s: float = 0.0


class PostSessionRunner:
    """Runs Phase A (local-first atomic saves) then Phase B (bounded network jobs)."""

    def __init__(
        self,
        *,
        cfg: AppConfig,
        controller: Any,
        memory: DriverMemoryStore,
        factory_queue: FactoryTicketQueue,
        backups: BackupManager,
        err_logger: Any,
        deadline_s: float = DEFAULT_POST_SESSION_DEADLINE_S,
        learning_fn: Callable[..., Awaitable[Any]] = run_post_session_learning,
        persona_fn: Callable[..., Awaitable[Any]] = evolve_persona_after_session,
        factory_fn: Callable[..., Awaitable[Any]] = run_factory_workflow,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.cfg = cfg
        self.controller = controller
        self.memory = memory
        self.factory_queue = factory_queue
        self.backups = backups
        self.err_logger = err_logger
        self.deadline_s = max(0.0, float(deadline_s))
        self.learning_fn = learning_fn
        self.persona_fn = persona_fn
        self.factory_fn = factory_fn
        self._clock = clock

    def _run_phase_a_local_save(
        self,
        *,
        session_log_path: Path | None,
        last_track: str,
        last_session_type: str,
        standalone_udp_summary: dict[str, Any] | None,
    ) -> bool:
        """Phase A: Zero-network local persistence. Always executes before Phase B."""
        controller = self.controller
        log_rel = f"logs/{session_log_path.name}" if session_log_path is not None else "logs/"
        controller.log(f"[End Session 1/4] Saved session transcript ({log_rel}) and track PBs.")

        if standalone_udp_summary is None:
            return False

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
            self.memory.add_session_summary(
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
            return True
        except Exception as exc:
            log_runtime_error(self.err_logger, "Standalone session summary save failed", exc)
            return False

    async def _run_bounded(
        self,
        *,
        step_tag: str,
        step_label: str,
        err_context: str,
        deadline_mono: float,
        coro_factory: Callable[[], Awaitable[Any]],
    ) -> tuple[bool, bool]:
        """Execute one Phase B network step within the shared deadline.

        Returns `(completed, timed_out)` and always logs a single-line outcome.
        """
        remaining = deadline_mono - self._clock()
        if remaining <= 0.0:
            self.controller.log(
                f"{step_tag} {step_label}: skipped — post-session {self.deadline_s:.1f}s shutdown deadline reached."
            )
            return False, True
        try:
            outcome = await asyncio.wait_for(coro_factory(), timeout=remaining)
            if isinstance(outcome, dict):
                status = str(outcome.get("status") or "completed").strip().lower()
                reason = str(outcome.get("reason") or "").strip()
                suffix = f" ({reason})" if reason else ""
                self.controller.log(f"{step_tag} {step_label}: {status}{suffix}.")
                return status != "error", False
            self.controller.log(f"{step_tag} {step_label}: completed.")
            return True, False
        except asyncio.TimeoutError:
            self.controller.log(
                f"{step_tag} {step_label}: timed out after {self.deadline_s:.1f}s shutdown budget — "
                "exiting cleanly with local files preserved."
            )
            return False, True
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log_runtime_error(self.err_logger, err_context, exc)
            self.controller.log(f"{step_tag} {step_label}: error ({exc}).")
            return False, False

    async def run(
        self,
        *,
        session_log_path: Path | None,
        last_track: str,
        last_session_type: str,
        standalone_udp_summary: dict[str, Any] | None,
    ) -> WrapupResult:
        """Execute Phase A (local save) followed by Phase B (bounded network jobs)."""
        cfg = self.cfg
        controller = self.controller
        engineer_name = cfg.engineer_name
        factory_name = cfg.factory_engineer_name
        driver_name = cfg.driver_name

        started_mono = self._clock()
        result = WrapupResult()

        try:
            # Phase A: Local Save First (always runs, zero network I/O)
            result.standalone_summary_saved = self._run_phase_a_local_save(
                session_log_path=session_log_path,
                last_track=last_track,
                last_session_type=last_session_type,
                standalone_udp_summary=standalone_udp_summary,
            )
            result.phase_a_saved = True

            # Phase B: Single shared wall-clock deadline for all network/model calls
            deadline_mono = self._clock() + self.deadline_s

            if cfg.auto_learn_on_exit:
                controller.log("[End Session 2/4] Updating driver_memory.json from saved telemetry...")
                ok, timed_out = await self._run_bounded(
                    step_tag="[End Session 2/4]",
                    step_label="Learning",
                    err_context="Auto post-session learning failed",
                    deadline_mono=deadline_mono,
                    coro_factory=lambda: self.learning_fn(
                        api_key=cfg.api_key,
                        model=cfg.strategy_model,
                        memory=self.memory,
                        png_data_dir=cfg.png_data_dir,
                        driver_name=driver_name,
                        force=False,
                        fallback_track=last_track,
                        fallback_session_type=last_session_type,
                    ),
                )
                result.learning_completed = ok
                if timed_out:
                    result.timed_out = True

                if result.timed_out:
                    controller.log(
                        "[End Session 3/4] Persona proposal: skipped (shutdown deadline reached)."
                    )
                else:
                    controller.log(
                        f"[End Session 3/4] Generating {engineer_name}'s persona proposal (persona.proposed.md)..."
                    )
                    ok, timed_out = await self._run_bounded(
                        step_tag="[End Session 3/4]",
                        step_label="Persona proposal",
                        err_context="Auto persona evolution failed",
                        deadline_mono=deadline_mono,
                        coro_factory=lambda: self.persona_fn(
                            api_key=cfg.api_key,
                            model=cfg.strategy_model,
                            persona_path=cfg.persona_path,
                            session_log_path=session_log_path,
                            engineer_name=engineer_name,
                            driver_name=driver_name,
                        ),
                    )
                    result.persona_completed = ok
                    if timed_out:
                        result.timed_out = True
            else:
                controller.log("[End Session 2/4] Learning: skipped (AUTO_LEARN_ON_EXIT=false).")
                controller.log("[End Session 3/4] Persona proposal: skipped (AUTO_LEARN_ON_EXIT=false).")

            pending_cnt = len(self.factory_queue.pending_tickets())
            if getattr(sys, "frozen", False):
                controller.log(
                    f"[End Session 4/4] {factory_name} factory auto-patching skipped in compiled .exe build."
                )
            else:
                controller.log(f"[End Session 4/4] Checking {factory_name} factory queue ({pending_cnt} pending)...")

            if (
                cfg.auto_factory_on_exit
                and pending_cnt > 0
                and not getattr(sys, "frozen", False)
            ):
                if result.timed_out:
                    controller.log(
                        f"[End Session 4/4] {factory_name} factory run skipped (shutdown deadline reached)."
                    )
                else:
                    ok, timed_out = await self._run_bounded(
                        step_tag="[End Session 4/4]",
                        step_label=f"{factory_name} factory",
                        err_context="Auto factory workflow failed",
                        deadline_mono=deadline_mono,
                        coro_factory=lambda: self.factory_fn(
                            api_key=cfg.api_key,
                            model=cfg.strategy_model,
                            project_dir=cfg.project_dir,
                            queue=self.factory_queue,
                            backups=self.backups,
                            agy_cmd=cfg.agy_cmd,
                            factory_name=factory_name,
                            engineer_name=engineer_name,
                            launch_cmd=True,
                        ),
                    )
                    result.factory_completed = ok
                    if ok:
                        controller.update_status(pending_tickets=len(self.factory_queue.pending_tickets()))
                    if timed_out:
                        result.timed_out = True
        finally:
            result.elapsed_s = max(0.0, self._clock() - started_mono)
            controller.mark_session_saved()
            controller.log("[End Session] All files saved cleanly. You may now close this window.")

        return result


async def run_post_session_wrapup(
    *,
    cfg: AppConfig,
    controller: Any,
    memory: DriverMemoryStore,
    factory_queue: FactoryTicketQueue,
    backups: BackupManager,
    err_logger: Any,
    session_log_path: Path | None,
    last_track: str,
    last_session_type: str,
    standalone_udp_summary: dict[str, Any] | None,
    deadline_s: float = DEFAULT_POST_SESSION_DEADLINE_S,
) -> WrapupResult:
    """Convenience entrypoint wrapping `PostSessionRunner`."""
    runner = PostSessionRunner(
        cfg=cfg,
        controller=controller,
        memory=memory,
        factory_queue=factory_queue,
        backups=backups,
        err_logger=err_logger,
        deadline_s=deadline_s,
    )
    return await runner.run(
        session_log_path=session_log_path,
        last_track=last_track,
        last_session_type=last_session_type,
        standalone_udp_summary=standalone_udp_summary,
    )
