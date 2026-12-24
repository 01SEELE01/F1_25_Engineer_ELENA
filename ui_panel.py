"""Lightweight Dark-Mode F1 Second-Screen Pit-Wall Control Panel & 3-Step Setup Wizard (tkinter).

Zero Electron/browser overhead (<25 MB RAM, 0% GPU, <2% CPU). Opens cleanly on the
second monitor (negative left-monitor coordinate safe via `ui_state.json`), provides
an interactive 3-step friends-ready Setup Wizard, inline Crew & Profile bar, live mic
VU meter + serialized hot-swap audio pickers, Wheel/Key PTT binder, quick action
buttons, visible graceful End Session wrap-up pipeline, and live activity log.
"""

from __future__ import annotations

import asyncio
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import re
import sys
import threading
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any
import webbrowser

import numpy as np
import sounddevice as sd

from audio_engine import (
    CHANNELS,
    CHUNK_SAMPLES,
    IN_RATE,
    PLAYBACK_GAIN_DEFAULT,
    check_virtual_mic_warning,
)
from config import (
    APP_VERSION_LABEL,
    PLACEHOLDER_KEYS,
    needs_first_run_setup,
    read_env_values,
    update_env_file,
)
from llm_helpers import call_text_model
from wheel_input import PTTBinding, UnifiedPTTListener

# ---------------------------------------------------------------------------
# Theme palette (F1 Pit-Wall High-Contrast Dark Mode)
# ---------------------------------------------------------------------------

BG_DARK = "#0E1117"
BG_CARD = "#161B22"
BG_INPUT = "#21262D"
BORDER = "#30363D"
FG_TEXT = "#F0F6FC"
FG_MUTED = "#9BA4AE"
FG_DISABLED = "#7D8590"
ACCENT_RED = "#E10600"  # Classic F1 red
ACCENT_GREEN = "#2EA043"
ACCENT_AMBER = "#D29922"
ACCENT_BLUE = "#388BFD"
ACCENT_CYAN = "#39C5CF"

TELEM_LABEL_STANDALONE = "Standalone 20777"
TELEM_LABEL_PNG = "Pits n' Giggles 20778"


def _configure_dark_ttk_styles(win: tk.Misc) -> ttk.Style:
    """Apply explicit high-contrast dark styling to ttk.Combobox & its dropdown Listbox."""
    style = ttk.Style(win)
    try:
        style.theme_use("clam")
    except Exception:
        pass
    style.configure(
        "TCombobox",
        fieldbackground=BG_INPUT,
        background=BG_INPUT,
        foreground=FG_TEXT,
        arrowcolor=FG_TEXT,
        bordercolor=BORDER,
        lightcolor=BORDER,
        darkcolor=BORDER,
        insertcolor=FG_TEXT,
    )
    style.map(
        "TCombobox",
        fieldbackground=[("readonly", BG_INPUT), ("disabled", BG_CARD)],
        foreground=[("readonly", FG_TEXT), ("disabled", FG_MUTED)],
        selectbackground=[("readonly", ACCENT_BLUE)],
        selectforeground=[("readonly", "#FFFFFF")],
        background=[("readonly", BG_INPUT), ("active", BORDER), ("disabled", BG_CARD)],
        arrowcolor=[("disabled", FG_MUTED), ("!disabled", FG_TEXT)],
    )
    win.option_add("*TCombobox*Listbox.background", BG_INPUT)
    win.option_add("*TCombobox*Listbox.foreground", FG_TEXT)
    win.option_add("*TCombobox*Listbox.selectBackground", ACCENT_BLUE)
    win.option_add("*TCombobox*Listbox.selectForeground", "#FFFFFF")
    return style


# ---------------------------------------------------------------------------
# Audio device enumeration helpers
# ---------------------------------------------------------------------------


def list_audio_devices(kind: str) -> list[tuple[int | None, str]]:
    """Return [(device_index_or_None, label), ...] for input or output."""
    items: list[tuple[int | None, str]] = [(None, "System Default")]
    try:
        devs = sd.query_devices()
        hostapis = sd.query_hostapis()
        seen_names: set[str] = set()
        for idx, dev in enumerate(devs):
            if kind == "input" and dev.get("max_input_channels", 0) <= 0:
                continue
            if kind == "output" and dev.get("max_output_channels", 0) <= 0:
                continue
            api_name = ""
            api_idx = dev.get("hostapi")
            if isinstance(api_idx, int) and 0 <= api_idx < len(hostapis):
                api_name = str(hostapis[api_idx].get("name", ""))
            name = str(dev.get("name", f"Device {idx}")).strip()
            label = f"[{idx}] {name}"
            if api_name and "MME" not in api_name:
                short_api = "WASAPI" if "WASAPI" in api_name else ("DS" if "DirectSound" in api_name else api_name[:8])
                label = f"[{idx}] {name} ({short_api})"
            key = f"{name.lower()}|{api_name.lower()}"
            if key in seen_names:
                continue
            seen_names.add(key)
            items.append((idx, label))
    except Exception:
        pass
    return items


def _find_label_for_device(items: list[tuple[int | None, str]], dev_idx: int | None) -> str:
    for idx, label in items:
        if idx == dev_idx:
            return label
    return items[0][1] if items else "System Default"


def _parse_device_from_label(items: list[tuple[int | None, str]], selected_label: str) -> int | None:
    for idx, label in items:
        if label == selected_label:
            return idx
    return None


def _parse_optional_int(raw: str) -> int | None:
    s = raw.strip()
    return int(s) if s.isdigit() else None


def _open_os_path(path: Path) -> tuple[bool, str]:
    try:
        if hasattr(os, "startfile"):
            os.startfile(str(path))  # type: ignore[attr-defined]
            return True, f"Opened {path.name}"
        return False, "os.startfile is unavailable on this platform."
    except Exception as exc:
        return False, f"Could not open {path.name}: {exc}"


# ---------------------------------------------------------------------------
# Multi-monitor geometry helper (Windows user32, negative left-monitor safe)
# ---------------------------------------------------------------------------


def _get_windows_monitors() -> list[tuple[int, int, int, int]]:
    """Return list of (left, top, right, bottom) rects for connected Windows monitors."""
    if sys.platform != "win32":
        return []
    rects: list[tuple[int, int, int, int]] = []
    try:
        user32 = ctypes.windll.user32

        class RECT(ctypes.Structure):
            _fields_ = [
                ("left", wintypes.LONG),
                ("top", wintypes.LONG),
                ("right", wintypes.LONG),
                ("bottom", wintypes.LONG),
            ]

        MONITORENUMPROC = ctypes.WINFUNCTYPE(
            wintypes.BOOL,
            wintypes.HMONITOR,
            wintypes.HDC,
            ctypes.POINTER(RECT),
            wintypes.LPARAM,
        )

        def _cb(hmon, hdc, lprect, lparam):
            r = lprect.contents
            rects.append((r.left, r.top, r.right, r.bottom))
            return True

        user32.EnumDisplayMonitors(0, 0, MONITORENUMPROC(_cb), 0)
    except Exception:
        return []
    return rects


def _load_ui_state(state_path: Path) -> dict[str, Any]:
    if not state_path.exists():
        return {}
    try:
        data = json.loads(state_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _save_ui_state(state_path: Path, updates: dict[str, Any]) -> None:
    try:
        state = _load_ui_state(state_path)
        state.update(updates)
        state_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    except Exception:
        pass


def _get_primary_monitor_rect() -> tuple[int, int, int, int] | None:
    """Return (left, top, right, bottom) of the primary racing monitor (contains 0,0)."""
    monitors = _get_windows_monitors()
    if not monitors:
        return None
    for m in monitors:
        l, t, r, b = m
        if l <= 0 < r and t <= 0 < b:
            return m
    return monitors[0]


def _choose_initial_geometry(state_path: Path, width: int = 620, height: int = 860) -> str:
    """Restore saved geometry from ui_state.json, else place cleanly on second monitor.

    Explicitly formats signed coordinates ({x:+d}{y:+d}) so negative left-monitor
    positions never produce invalid Tk geometry strings like '+-1200+100'.
    """
    saved = _load_ui_state(state_path)
    geom = str(saved.get("geometry") or "").strip()
    if re.match(r"^\d+x\d+[+-]\d+[+-]\d+$", geom):
        return geom

    monitors = _get_windows_monitors()
    secondary = [m for m in monitors if m[0] != 0 or m[1] != 0]
    target = secondary[0] if secondary else (monitors[0] if monitors else None)
    if target:
        l, t, r, b = target
        x = l + max(24, (r - l - width) // 2)
        y = t + max(24, (b - t - height) // 2)
        return f"{width}x{height}{x:+d}{y:+d}"
    return f"{width}x{height}+80+80"


def _save_window_geometry(state_path: Path, geometry: str) -> None:
    _save_ui_state(state_path, {"geometry": geometry})


# ---------------------------------------------------------------------------
# Minimal Click-Through Floating Elena HUD Overlay (Primary Racing Monitor)
# ---------------------------------------------------------------------------

_GWL_EXSTYLE = -20
_WS_EX_TOPMOST = 0x00000008
_WS_EX_TRANSPARENT = 0x00000020
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_LAYERED = 0x00080000
_WS_EX_NOACTIVATE = 0x08000000
_HWND_TOPMOST = -1
_SWP_NOSIZE = 0x0001
_SWP_NOMOVE = 0x0002
_SWP_NOACTIVATE = 0x0010
_SWP_FRAMECHANGED = 0x0020


def _apply_windows_clickthrough(win: tk.Toplevel) -> None:
    """Apply Windows WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOPMOST."""
    if sys.platform != "win32":
        return
    try:
        win.update_idletasks()
        user32 = ctypes.windll.user32
        raw_hwnd = int(win.winfo_id())
        parent_hwnd = int(user32.GetParent(raw_hwnd))
        hwnd = parent_hwnd if parent_hwnd else raw_hwnd

        get_long = getattr(user32, "GetWindowLongPtrW", user32.GetWindowLongW)
        set_long = getattr(user32, "SetWindowLongPtrW", user32.SetWindowLongW)
        get_long.argtypes = [wintypes.HWND, ctypes.c_int]
        get_long.restype = ctypes.c_ssize_t
        set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t]
        set_long.restype = ctypes.c_ssize_t

        ex_style = int(get_long(hwnd, _GWL_EXSTYLE))
        ex_style |= _WS_EX_LAYERED | _WS_EX_TRANSPARENT | _WS_EX_NOACTIVATE | _WS_EX_TOPMOST | _WS_EX_TOOLWINDOW
        set_long(hwnd, _GWL_EXSTYLE, ex_style)
        user32.SetWindowPos(
            hwnd,
            _HWND_TOPMOST,
            0,
            0,
            0,
            0,
            _SWP_NOMOVE | _SWP_NOSIZE | _SWP_NOACTIVATE | _SWP_FRAMECHANGED,
        )
    except Exception:
        pass


_HUD_TRANSPARENT_KEY = "#010101"


class ElenaHUDOverlay:
    """Minimal glowing circular right-edge radio indicator light on the primary monitor (0% GPU).

    Anchored to middle-right peripheral vision (x = right - 44, y = mid_y - 13) with
    100% Windows click-through + transparent chroma key (no box, no text clutter).
    Completely hidden when silent; glows bright F1 Cyan/Green (pulsing with voice level)
    when Elena speaks, and F1 Red when TX/PTT is active.
    """

    def __init__(self, parent: tk.Tk, engineer_name: str):
        self._parent = parent
        self._engineer_name = engineer_name.upper()
        self._win: tk.Toplevel | None = None
        self._canvas: tk.Canvas | None = None
        self._halo_id: int | None = None
        self._ring_id: int | None = None
        self._core_id: int | None = None
        self._spec_id: int | None = None
        self._size = 28
        self._last_alpha: float = -1.0

    @property
    def visible(self) -> bool:
        return self._win is not None

    def show(self) -> None:
        if self._win is not None:
            return
        win = tk.Toplevel(self._parent)
        win.overrideredirect(True)
        win.configure(bg=_HUD_TRANSPARENT_KEY)
        win.attributes("-topmost", True)
        if sys.platform == "win32":
            try:
                win.attributes("-transparentcolor", _HUD_TRANSPARENT_KEY)
            except Exception:
                pass
        try:
            win.attributes("-alpha", 0.0)
        except Exception:
            pass
        self._last_alpha = 0.0

        size = self._size
        primary = _get_primary_monitor_rect()
        if primary:
            _l, t, r, b = primary
            x = r - 44
            y = t + (b - t) // 2 - (size // 2)
        else:
            x, y = 1860, 520
        win.geometry(f"{size}x{size}{x:+d}{y:+d}")

        c = tk.Canvas(
            win,
            width=size,
            height=size,
            bg=_HUD_TRANSPARENT_KEY,
            highlightthickness=0,
            bd=0,
        )
        c.pack(fill="both", expand=True)
        # Subtle dark bezel ring + outer glow halo + bright LED core + specular highlight
        self._ring_id = c.create_oval(1, 1, size - 1, size - 1, fill="#0D1117", outline="#1F2937", width=1)
        self._halo_id = c.create_oval(3, 3, size - 3, size - 3, fill="#0E3A40", outline="")
        self._core_id = c.create_oval(6, 6, size - 6, size - 6, fill=ACCENT_CYAN, outline="")
        self._spec_id = c.create_oval(9, 8, 13, 12, fill="#E6FFFF", outline="")
        self._canvas = c

        self._win = win
        _apply_windows_clickthrough(win)

    def hide(self) -> None:
        if self._win is not None:
            try:
                self._win.destroy()
            except Exception:
                pass
        self._win = None
        self._canvas = None
        self._halo_id = None
        self._ring_id = None
        self._core_id = None
        self._spec_id = None
        self._last_alpha = -1.0

    def update_state(self, *, radio: str, output_level: float, last_corner_delta: str = "") -> None:
        if self._win is None or self._canvas is None:
            return
        lvl = max(0.0, min(1.0, float(output_level)))
        speaking = radio == "Speaking" or lvl > 0.04
        tx = radio == "TX"

        if not speaking and not tx:
            target_alpha = 0.0
            if self._last_alpha != 0.0:
                self._last_alpha = 0.0
                try:
                    self._win.attributes("-alpha", 0.0)
                except Exception:
                    pass
            return

        target_alpha = 0.95
        if abs(target_alpha - self._last_alpha) >= 0.02:
            self._last_alpha = target_alpha
            try:
                self._win.attributes("-alpha", target_alpha)
            except Exception:
                pass

        size = self._size
        if tx:
            halo_col = "#6E0B0B"
            core_col = "#FF2A2A"
            spec_col = "#FFD6D6"
            inset = 5
        else:
            # Bright F1 Cyan/Green pulsing smoothly with Elena's output_level
            if lvl > 0.55:
                halo_col = "#156B5E"
                core_col = "#39F0D8"
                spec_col = "#FFFFFF"
            elif lvl > 0.20:
                halo_col = "#13524A"
                core_col = "#2EE6A8"
                spec_col = "#D8FFF4"
            else:
                halo_col = "#0F3D3E"
                core_col = ACCENT_CYAN
                spec_col = "#C8F7FF"
            # Subtle pulse: expand core radius up to +2 px with voice energy
            inset = max(4, int(round(6.5 - lvl * 2.5)))

        if self._halo_id is not None:
            self._canvas.itemconfigure(self._halo_id, fill=halo_col)
        if self._core_id is not None:
            self._canvas.coords(self._core_id, inset, inset, size - inset, size - inset)
            self._canvas.itemconfigure(self._core_id, fill=core_col)
        if self._spec_id is not None:
            self._canvas.itemconfigure(self._spec_id, fill=spec_col)


# ---------------------------------------------------------------------------
# Interactive 3-Step Friends-Ready First-Run Setup Wizard
# ---------------------------------------------------------------------------


def run_first_run_wizard(
    env_path: Path,
    example_path: Path,
    *,
    parent: tk.Misc | None = None,
    controller: Any = None,
) -> bool:
    """Show the 3-step dark-mode Setup Wizard (first-run Tk root or modal Toplevel)."""
    saved = {"ok": False}
    existing = read_env_values(env_path)
    is_reopen = parent is not None

    existing_key = existing.get("GEMINI_API_KEY", "").strip()
    if existing_key.lower() in PLACEHOLDER_KEYS:
        existing_key = ""

    ptt_source = existing.get("PTT_SOURCE", "keyboard").strip().lower()
    if ptt_source not in ("wheel", "keyboard"):
        ptt_source = "keyboard"
    binding = PTTBinding(
        source=ptt_source,
        key_name=existing.get("PTT_KEY", "RIGHT_CTRL").strip() or "RIGHT_CTRL",
        wheel_id=_parse_optional_int(existing.get("PTT_WHEEL_ID", "0")) or 0,
        wheel_button=max(1, _parse_optional_int(existing.get("PTT_WHEEL_BUTTON", "1")) or 1),
    )

    win: tk.Tk | tk.Toplevel = tk.Toplevel(parent) if parent is not None else tk.Tk()
    win.title(f"F1 25 Pit-Wall {APP_VERSION_LABEL} — Guided Setup Wizard")
    win.configure(bg=BG_DARK)
    win.geometry("560x585")
    win.resizable(False, False)
    if parent is not None:
        win.transient(parent)
        win.grab_set()

    _configure_dark_ttk_styles(win)

    # Top accent & header
    tk.Frame(win, bg=ACCENT_RED, height=5).pack(fill="x")
    hdr = tk.Frame(win, bg=BG_DARK)
    hdr.pack(fill="x", padx=18, pady=(12, 4))
    tk.Label(
        hdr,
        text="F1 25 AI RACE ENGINEER — SETUP WIZARD",
        bg=BG_DARK,
        fg=FG_TEXT,
        font=("Segoe UI", 12, "bold"),
    ).pack(anchor="w")
    subtitle_var = tk.StringVar(value="Step 1 of 3 — Free Gemini API Key")
    tk.Label(
        hdr,
        textvariable=subtitle_var,
        bg=BG_DARK,
        fg=ACCENT_CYAN,
        font=("Segoe UI", 9, "bold"),
    ).pack(anchor="w", pady=(2, 0))

    # Step indicator pills
    step_bar = tk.Frame(win, bg=BG_DARK)
    step_bar.pack(fill="x", padx=18, pady=(4, 10))
    step_pills: list[tk.Label] = []
    for idx, lbl in enumerate(("1. API Key", "2. Crew, Mic & PTT", "3. F1 25 Telemetry")):
        p = tk.Label(
            step_bar,
            text=lbl,
            bg=BG_INPUT,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
            padx=10,
            pady=4,
        )
        p.pack(side="left", expand=True, fill="x", padx=(0 if idx == 0 else 4, 0))
        step_pills.append(p)

    # Central card container holding 3 step frames
    card = tk.Frame(win, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
    card.pack(fill="both", expand=True, padx=18, pady=(0, 10))

    step_frames = [tk.Frame(card, bg=BG_CARD) for _ in range(3)]
    current_step = {"idx": 0}
    wizard_closed = {"flag": False}

    # ------------------------------------------------------------------
    # STEP 1: Free Gemini API Key + Show/Hide + Async Verify Key
    # ------------------------------------------------------------------
    f1 = step_frames[0]
    tk.Label(
        f1,
        text="100% Cloud-Offloaded AI (Zero GPU / <2% CPU)",
        bg=BG_CARD,
        fg=FG_TEXT,
        font=("Segoe UI", 10, "bold"),
    ).pack(anchor="w", padx=16, pady=(16, 4))
    tk.Label(
        f1,
        text=(
            "Your race engineer runs in the cloud using your own free Google AI Studio key, "
            "keeping F1 25 at full FPS. Your key is saved locally in .env and never shared."
        ),
        bg=BG_CARD,
        fg=FG_MUTED,
        font=("Segoe UI", 8),
        wraplength=490,
        justify="left",
    ).pack(anchor="w", padx=16, pady=(0, 12))

    tk.Button(
        f1,
        text="Get Free API Key (Google AI Studio)",
        command=lambda: webbrowser.open("https://aistudio.google.com/apikey"),
        bg=ACCENT_BLUE,
        fg=FG_TEXT,
        activebackground="#1F6FEB",
        activeforeground=FG_TEXT,
        font=("Segoe UI", 9, "bold"),
        relief="flat",
        padx=14,
        pady=7,
    ).pack(anchor="w", padx=16, pady=(0, 14))

    tk.Label(
        f1,
        text="Paste your Gemini API Key:",
        bg=BG_CARD,
        fg=FG_TEXT,
        font=("Segoe UI", 9, "bold"),
    ).pack(anchor="w", padx=16, pady=(0, 4))

    key_row = tk.Frame(f1, bg=BG_CARD)
    key_row.pack(fill="x", padx=16, pady=(0, 10))
    key_var = tk.StringVar(value=existing_key)
    key_entry = tk.Entry(
        key_row,
        textvariable=key_var,
        show="*",
        bg=BG_INPUT,
        fg=FG_TEXT,
        insertbackground=FG_TEXT,
        relief="flat",
        font=("Consolas", 10),
    )
    key_entry.pack(side="left", fill="x", expand=True, ipady=6)

    key_visible = {"show": False}

    def _toggle_key_visibility() -> None:
        key_visible["show"] = not key_visible["show"]
        key_entry.configure(show="" if key_visible["show"] else "*")
        show_btn.configure(text="Hide" if key_visible["show"] else "Show")

    show_btn = tk.Button(
        key_row,
        text="Show",
        command=_toggle_key_visibility,
        bg=BG_INPUT,
        fg=FG_TEXT,
        activebackground=BORDER,
        activeforeground=FG_TEXT,
        font=("Segoe UI", 8, "bold"),
        relief="flat",
        width=6,
        pady=5,
    )
    show_btn.pack(side="right", padx=(6, 0))

    verify_row = tk.Frame(f1, bg=BG_CARD)
    verify_row.pack(fill="x", padx=16, pady=(4, 6))
    verifying = {"active": False}
    verify_status_var = tk.StringVar(
        value="Key already configured — click Verify Key to re-test." if existing_key else "Not verified yet."
    )
    verify_status_lbl = tk.Label(
        verify_row,
        textvariable=verify_status_var,
        bg=BG_CARD,
        fg=ACCENT_CYAN if existing_key else FG_MUTED,
        font=("Segoe UI", 9, "bold"),
        anchor="w",
        wraplength=360,
        justify="left",
    )

    def _on_verify_key() -> None:
        if verifying["active"]:
            return
        candidate = key_var.get().strip()
        if not candidate or candidate.lower() in PLACEHOLDER_KEYS:
            verify_status_var.set("Paste a valid Gemini API key first.")
            verify_status_lbl.configure(fg=ACCENT_AMBER)
            return
        verifying["active"] = True
        verify_btn.configure(state="disabled", text="Verifying...")
        verify_status_var.set("Contacting Gemini API...")
        verify_status_lbl.configure(fg=ACCENT_CYAN)

        def _worker() -> None:
            ok = False
            msg = ""
            try:
                reply = asyncio.run(
                    call_text_model(candidate, "gemini-4-hydrogen", "Reply with exactly: OK", timeout=12.0)
                )
                ok = bool(reply)
                msg = "Key Verified" if ok else "Empty response from Gemini API."
            except Exception as exc:
                raw_err = str(exc).replace(candidate, "[REDACTED]")
                if "400" in raw_err or "403" in raw_err or "401" in raw_err or "API_KEY_INVALID" in raw_err:
                    msg = "Invalid API key (check Google AI Studio and try again)."
                else:
                    msg = f"Verification failed: {raw_err[:95]}"

            def _done() -> None:
                if wizard_closed["flag"]:
                    return
                verifying["active"] = False
                verify_btn.configure(state="normal", text="Verify Key")
                if ok:
                    verify_status_var.set("✓ Key Verified")
                    verify_status_lbl.configure(fg=ACCENT_GREEN)
                else:
                    verify_status_var.set(f"✗ {msg}")
                    verify_status_lbl.configure(fg=ACCENT_RED)

            try:
                win.after(0, _done)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    verify_btn = tk.Button(
        verify_row,
        text="Verify Key",
        command=_on_verify_key,
        bg=ACCENT_GREEN,
        fg=FG_TEXT,
        activebackground="#238636",
        activeforeground=FG_TEXT,
        disabledforeground="#D0D7DE",
        font=("Segoe UI", 9, "bold"),
        relief="flat",
        padx=14,
        pady=5,
    )
    verify_btn.pack(side="left")
    verify_status_lbl.pack(side="left", padx=(10, 0), fill="x", expand=True)

    # ------------------------------------------------------------------
    # STEP 2: Crew Names, Mic/Headset + Live VU Meter + Wheel/Key PTT
    # ------------------------------------------------------------------
    f2 = step_frames[1]
    names_row = tk.Frame(f2, bg=BG_CARD)
    names_row.pack(fill="x", padx=16, pady=(12, 8))
    names_row.columnconfigure(0, weight=1)
    names_row.columnconfigure(1, weight=1)
    names_row.columnconfigure(2, weight=1)

    drv_var = tk.StringVar(value=existing.get("DRIVER_NAME", "Driver").strip() or "Driver")
    eng_var = tk.StringVar(value=existing.get("ENGINEER_NAME", "Elena").strip() or "Elena")
    fac_var = tk.StringVar(value=existing.get("FACTORY_ENGINEER_NAME", "Marco").strip() or "Marco")

    for col, (lbl, var) in enumerate((("Driver Name:", drv_var), ("Engineer Name:", eng_var), ("Factory Name:", fac_var))):
        box = tk.Frame(names_row, bg=BG_CARD)
        box.grid(row=0, column=col, sticky="ew", padx=(0 if col == 0 else 6, 0))
        tk.Label(box, text=lbl, bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 8, "bold")).pack(anchor="w", pady=(0, 2))
        tk.Entry(
            box,
            textvariable=var,
            bg=BG_INPUT,
            fg=FG_TEXT,
            insertbackground=FG_TEXT,
            relief="flat",
            font=("Segoe UI", 9),
        ).pack(fill="x", ipady=4)

    in_devs = list_audio_devices("input")
    out_devs = list_audio_devices("output")
    init_in_dev = controller.in_dev if controller is not None else _parse_optional_int(existing.get("AUDIO_INPUT_DEVICE", ""))
    init_out_dev = controller.out_dev if controller is not None else _parse_optional_int(existing.get("AUDIO_OUTPUT_DEVICE", ""))

    tk.Label(f2, text="Microphone (Input):", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=16, pady=(4, 2))
    in_var = tk.StringVar(value=_find_label_for_device(in_devs, init_in_dev))
    in_combo = ttk.Combobox(f2, textvariable=in_var, values=[x[1] for x in in_devs], state="readonly")
    in_combo.pack(fill="x", padx=16)

    wiz_mic_warn_lbl = tk.Label(
        f2,
        text="",
        bg="#3B2300",
        fg="#FFD166",
        font=("Segoe UI", 8, "bold"),
        anchor="w",
        justify="left",
        wraplength=490,
        padx=8,
        pady=3,
    )

    # Live Mic VU bar inside Wizard Step 2
    vu_row = tk.Frame(f2, bg=BG_CARD)
    vu_row.pack(fill="x", padx=16, pady=(8, 4))
    tk.Label(vu_row, text="Live Mic Test:", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 8)).pack(side="left")
    wiz_vu_canvas = tk.Canvas(vu_row, height=14, bg=BG_INPUT, highlightthickness=1, highlightbackground=BORDER)
    wiz_vu_canvas.pack(side="left", fill="x", expand=True, padx=8)
    wiz_vu_bar = wiz_vu_canvas.create_rectangle(0, 0, 0, 14, fill=ACCENT_GREEN, width=0)
    wiz_vu_pct = tk.Label(vu_row, text="0%", width=4, bg=BG_CARD, fg=FG_MUTED, font=("Consolas", 8))
    wiz_vu_pct.pack(side="right")

    tk.Label(f2, text="Headset (Output):", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 8, "bold")).pack(anchor="w", padx=16, pady=(6, 2))
    out_var = tk.StringVar(value=_find_label_for_device(out_devs, init_out_dev))
    ttk.Combobox(f2, textvariable=out_var, values=[x[1] for x in out_devs], state="readonly").pack(fill="x", padx=16)

    # Mic Mode & Wheel/Key PTT bind
    tk.Label(f2, text="Radio Mode & Push-to-Talk Binding:", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 8, "bold")).pack(
        anchor="w", padx=16, pady=(10, 4)
    )
    ptt_row = tk.Frame(f2, bg=BG_CARD)
    ptt_row.pack(fill="x", padx=16, pady=(0, 8))

    init_mode = existing.get("MIC_MODE", "ptt").strip().lower()
    if init_mode not in ("ptt", "vad"):
        init_mode = "ptt"
    mode_var = tk.StringVar(value=init_mode)
    tk.Radiobutton(
        ptt_row,
        text="Push-to-Talk (PTT)",
        variable=mode_var,
        value="ptt",
        bg=BG_CARD,
        fg=FG_TEXT,
        selectcolor=BG_INPUT,
        activebackground=BG_CARD,
        activeforeground=FG_TEXT,
        font=("Segoe UI", 8, "bold"),
    ).pack(side="left")
    tk.Radiobutton(
        ptt_row,
        text="Open Mic (VAD)",
        variable=mode_var,
        value="vad",
        bg=BG_CARD,
        fg=FG_TEXT,
        selectcolor=BG_INPUT,
        activebackground=BG_CARD,
        activeforeground=FG_TEXT,
        font=("Segoe UI", 8),
    ).pack(side="left", padx=(8, 10))

    capturing = {"active": False}
    bind_label_var = tk.StringVar(value=binding.label())
    bind_btn = tk.Button(
        ptt_row,
        text="Bind Wheel / Key",
        bg=ACCENT_BLUE,
        fg=FG_TEXT,
        activebackground="#1F6FEB",
        activeforeground=FG_TEXT,
        font=("Segoe UI", 8, "bold"),
        relief="flat",
        padx=10,
        pady=4,
    )
    bind_btn.pack(side="right")
    tk.Label(ptt_row, textvariable=bind_label_var, bg=BG_CARD, fg=ACCENT_CYAN, font=("Consolas", 8, "bold")).pack(
        side="right", padx=6
    )

    def _on_bind_click() -> None:
        if capturing["active"]:
            return
        capturing["active"] = True
        bind_btn.configure(text="Press Wheel / Key...", bg=ACCENT_AMBER)

        def _worker() -> None:
            captured: PTTBinding | None = None
            try:
                if controller is not None:
                    captured = controller.capture_ptt_bind(timeout_sec=10.0)
                else:
                    temp_listener = UnifiedPTTListener(binding, lambda: None, lambda: None)
                    temp_listener.start()
                    try:
                        captured = temp_listener.capture_next_bind(timeout_sec=10.0)
                    finally:
                        temp_listener.stop()
            except Exception:
                captured = None

            def _done() -> None:
                if wizard_closed["flag"]:
                    return
                capturing["active"] = False
                bind_btn.configure(text="Bind Wheel / Key", bg=ACCENT_BLUE)
                if captured is not None:
                    binding.source = captured.source
                    binding.key_name = captured.key_name
                    binding.wheel_id = captured.wheel_id
                    binding.wheel_button = captured.wheel_button
                    bind_label_var.set(binding.label())

            try:
                win.after(0, _done)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    bind_btn.configure(command=_on_bind_click)

    # Wizard live mic monitor (only opens its own InputStream when no active controller exists)
    wiz_vu_state = {"level": 0.0, "stream": None}
    wiz_vu_lock = threading.Lock()

    def _stop_wiz_mic_stream() -> None:
        with wiz_vu_lock:
            stream = wiz_vu_state["stream"]
            wiz_vu_state["stream"] = None
            wiz_vu_state["level"] = 0.0
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def _update_wiz_mic_warning() -> None:
        sel_idx = _parse_device_from_label(in_devs, in_var.get())
        is_warn, active_name, phys_name = check_virtual_mic_warning(sel_idx)
        if is_warn and phys_name:
            wiz_mic_warn_lbl.configure(
                text=f"WARN: Virtual mic '{active_name}' selected — switch to '{phys_name}' for best voice accuracy."
            )
            wiz_mic_warn_lbl.pack(fill="x", padx=16, pady=(4, 0), before=vu_row)
        else:
            wiz_mic_warn_lbl.pack_forget()

    def _start_wiz_mic_stream() -> None:
        _update_wiz_mic_warning()
        if controller is not None:
            return
        _stop_wiz_mic_stream()
        sel_idx = _parse_device_from_label(in_devs, in_var.get())

        def _cb(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            rms = float(np.sqrt(np.mean(indata.astype(np.float32) ** 2))) / 32768.0
            boosted = min(1.0, rms * 4.2)
            with wiz_vu_lock:
                wiz_vu_state["level"] = max(boosted, wiz_vu_state["level"] * 0.72)

        try:
            stream = sd.InputStream(
                samplerate=IN_RATE,
                channels=CHANNELS,
                dtype="int16",
                blocksize=CHUNK_SAMPLES,
                device=sel_idx,
                callback=_cb,
            )
            stream.start()
            with wiz_vu_lock:
                wiz_vu_state["stream"] = stream
        except Exception:
            pass

    in_combo.bind("<<ComboboxSelected>>", lambda _e: _start_wiz_mic_stream())

    def _tick_wiz_vu() -> None:
        if wizard_closed["flag"]:
            return
        if current_step["idx"] == 1:
            if controller is not None:
                lvl = float(controller.get_ui_snapshot().get("mic_level", 0.0))
            else:
                with wiz_vu_lock:
                    lvl = float(wiz_vu_state["level"])
                    wiz_vu_state["level"] *= 0.85
            lvl = max(0.0, min(1.0, lvl))
            w = max(1, wiz_vu_canvas.winfo_width())
            bar_w = int(w * lvl)
            vu_color = ACCENT_RED if lvl > 0.85 else (ACCENT_AMBER if lvl > 0.55 else ACCENT_GREEN)
            wiz_vu_canvas.coords(wiz_vu_bar, 0, 0, bar_w, 14)
            wiz_vu_canvas.itemconfigure(wiz_vu_bar, fill=vu_color)
            wiz_vu_pct.configure(text=f"{int(lvl * 100):d}%")
        win.after(80, _tick_wiz_vu)

    # ------------------------------------------------------------------
    # STEP 3: F1 25 Telemetry Mode + 4-Line In-Game Settings Card
    # ------------------------------------------------------------------
    f3 = step_frames[2]
    tk.Label(
        f3,
        text="Choose How F1 25 Sends Telemetry",
        bg=BG_CARD,
        fg=FG_TEXT,
        font=("Segoe UI", 10, "bold"),
    ).pack(anchor="w", padx=16, pady=(16, 8))

    default_port = existing.get("UDP_FALLBACK_PORT", "").strip()
    init_telem_mode = "png" if default_port == "20778" else "standalone"
    telem_mode_var = tk.StringVar(value=init_telem_mode)

    opt1 = tk.Frame(f3, bg=BG_INPUT, highlightbackground=BORDER, highlightthickness=1)
    opt1.pack(fill="x", padx=16, pady=(0, 8))
    tk.Radiobutton(
        opt1,
        text="Standalone Direct UDP (Port 20777 — Recommended for friends)",
        variable=telem_mode_var,
        value="standalone",
        bg=BG_INPUT,
        fg=FG_TEXT,
        selectcolor=BG_DARK,
        activebackground=BG_INPUT,
        activeforeground=FG_TEXT,
        font=("Segoe UI", 9, "bold"),
    ).pack(anchor="w", padx=10, pady=(6, 0))
    tk.Label(
        opt1,
        text="No extra apps needed. Reads F1 25 UDP directly on 127.0.0.1:20777 (0% GPU).",
        bg=BG_INPUT,
        fg=FG_MUTED,
        font=("Segoe UI", 8),
    ).pack(anchor="w", padx=28, pady=(0, 6))

    opt2 = tk.Frame(f3, bg=BG_INPUT, highlightbackground=BORDER, highlightthickness=1)
    opt2.pack(fill="x", padx=16, pady=(0, 12))
    tk.Radiobutton(
        opt2,
        text="With Pits n' Giggles (Port 20778 + MCP 4770)",
        variable=telem_mode_var,
        value="png",
        bg=BG_INPUT,
        fg=FG_TEXT,
        selectcolor=BG_DARK,
        activebackground=BG_INPUT,
        activeforeground=FG_TEXT,
        font=("Segoe UI", 9, "bold"),
    ).pack(anchor="w", padx=10, pady=(6, 0))
    tk.Label(
        opt2,
        text="For Pits n' Giggles users: connects to MCP http://localhost:4770 + UDP forward 20778.",
        bg=BG_INPUT,
        fg=FG_MUTED,
        font=("Segoe UI", 8),
    ).pack(anchor="w", padx=28, pady=(0, 6))

    # Clean 4-line F1 25 In-Game Settings Card
    guide_card = tk.Frame(f3, bg=BG_DARK, highlightbackground=ACCENT_CYAN, highlightthickness=1)
    guide_card.pack(fill="x", padx=16, pady=(2, 8))
    tk.Label(
        guide_card,
        text="F1 25 IN-GAME TELEMETRY SETTINGS",
        bg=BG_DARK,
        fg=ACCENT_CYAN,
        font=("Segoe UI", 8, "bold"),
    ).pack(anchor="w", padx=12, pady=(8, 4))
    guide_var = tk.StringVar()
    tk.Label(
        guide_card,
        textvariable=guide_var,
        bg=BG_DARK,
        fg=FG_TEXT,
        font=("Consolas", 8),
        justify="left",
        anchor="w",
    ).pack(anchor="w", padx=12, pady=(0, 10))

    def _refresh_guide_card(*_args: Any) -> None:
        if telem_mode_var.get() == "png":
            guide_var.set(
                "1. F1 25 -> Settings -> Telemetry Settings: UDP Telemetry: On | Broadcast: Off\n"
                "2. IP Address: 127.0.0.1 | Port: 20777 (received by Pits n' Giggles)\n"
                "3. Send Rate: 60Hz | Your Telemetry: Public\n"
                "4. In Pits n' Giggles: enable MCP Server (4770) + UDP Forward -> 127.0.0.1:20778"
            )
        else:
            guide_var.set(
                "1. Open F1 25 -> Settings -> Telemetry Settings\n"
                "2. UDP Telemetry: On   |   UDP Broadcast Mode: Off\n"
                "3. UDP IP Address: 127.0.0.1   |   UDP Port: 20777\n"
                "4. UDP Send Rate: 60Hz   |   Your Telemetry: Public"
            )

    telem_mode_var.trace_add("write", _refresh_guide_card)
    _refresh_guide_card()

    # ------------------------------------------------------------------
    # Navigation Row (Back / Next / Save & Launch Pit-Wall)
    # ------------------------------------------------------------------
    nav_row = tk.Frame(win, bg=BG_DARK)
    nav_row.pack(fill="x", padx=18, pady=(0, 14))

    back_btn = tk.Button(
        nav_row,
        text="← Back",
        bg=BG_INPUT,
        fg=FG_TEXT,
        activebackground=BORDER,
        activeforeground=FG_TEXT,
        disabledforeground=FG_DISABLED,
        font=("Segoe UI", 9, "bold"),
        relief="flat",
        padx=14,
        pady=7,
    )
    back_btn.pack(side="left")

    next_btn = tk.Button(
        nav_row,
        text="Next →",
        bg=ACCENT_RED,
        fg=FG_TEXT,
        activebackground="#B80500",
        activeforeground=FG_TEXT,
        font=("Segoe UI", 9, "bold"),
        relief="flat",
        padx=18,
        pady=7,
    )
    next_btn.pack(side="right")

    step_titles = (
        "Step 1 of 3 — Free Gemini API Key",
        "Step 2 of 3 — Crew, Mic & Wheel PTT",
        "Step 3 of 3 — F1 25 Telemetry Mode",
    )

    def _show_step(idx: int) -> None:
        prev = current_step["idx"]
        if prev == 1 and idx != 1:
            _stop_wiz_mic_stream()
        current_step["idx"] = idx
        subtitle_var.set(step_titles[idx])
        for i, frm in enumerate(step_frames):
            frm.pack_forget()
            step_pills[i].configure(
                bg=ACCENT_RED if i == idx else (ACCENT_GREEN if i < idx else BG_INPUT),
                fg=FG_TEXT if i <= idx else FG_MUTED,
            )
        step_frames[idx].pack(fill="both", expand=True)
        back_btn.configure(state="normal" if idx > 0 else "disabled")
        if idx == 2:
            next_btn.configure(text="Save Settings" if is_reopen else "Save & Launch Pit-Wall")
        else:
            next_btn.configure(text="Next →")
        if idx == 1:
            _start_wiz_mic_stream()

    def _on_save() -> None:
        api_key = key_var.get().strip()
        if not api_key or api_key.lower() in PLACEHOLDER_KEYS:
            messagebox.showerror("API Key Required", "Please paste your Gemini API key on Step 1 before saving.", parent=win)
            _show_step(0)
            return

        in_idx = _parse_device_from_label(in_devs, in_var.get())
        out_idx = _parse_device_from_label(out_devs, out_var.get())
        is_png = telem_mode_var.get() == "png"

        updates: dict[str, str] = {
            "GEMINI_API_KEY": api_key,
            "DRIVER_NAME": drv_var.get().strip() or "Driver",
            "ENGINEER_NAME": eng_var.get().strip() or "Elena",
            "FACTORY_ENGINEER_NAME": fac_var.get().strip() or "Marco",
            "MIC_MODE": mode_var.get(),
            "PTT_SOURCE": binding.source,
            "PTT_KEY": binding.key_name,
            "PTT_WHEEL_ID": str(binding.wheel_id),
            "PTT_WHEEL_BUTTON": str(binding.wheel_button),
            "AUDIO_INPUT_DEVICE": "" if in_idx is None else str(in_idx),
            "AUDIO_OUTPUT_DEVICE": "" if out_idx is None else str(out_idx),
            "UDP_FALLBACK_ENABLE": "true",
            "UDP_FALLBACK_PORT": "20778" if is_png else "20777",
        }
        if is_png:
            updates["PNG_MCP_URL"] = "http://localhost:4770"

        update_env_file(env_path, updates, example_path=example_path)
        saved["ok"] = True
        _close_wizard()

    def _on_back() -> None:
        if current_step["idx"] > 0:
            _show_step(current_step["idx"] - 1)

    def _on_next() -> None:
        idx = current_step["idx"]
        if idx == 0:
            api_key = key_var.get().strip()
            if not api_key or api_key.lower() in PLACEHOLDER_KEYS:
                messagebox.showerror(
                    "API Key Required",
                    "Please paste your Gemini API key before moving to Step 2.",
                    parent=win,
                )
                return
            _show_step(1)
        elif idx == 1:
            _show_step(2)
        else:
            _on_save()

    def _close_wizard() -> None:
        wizard_closed["flag"] = True
        _stop_wiz_mic_stream()
        try:
            win.destroy()
        except Exception:
            pass

    back_btn.configure(command=_on_back)
    next_btn.configure(command=_on_next)
    win.protocol("WM_DELETE_WINDOW", _close_wizard)

    _show_step(0)
    win.after(100, _tick_wiz_vu)

    if parent is not None:
        parent.wait_window(win)
    else:
        win.mainloop()
    return saved["ok"]


# ---------------------------------------------------------------------------
# Second-Screen Pit-Wall Control Window
# ---------------------------------------------------------------------------


class PitWallControlPanel:
    """Super-lightweight dark-mode F1 Pit-Wall control window (tkinter, 0% GPU)."""

    def __init__(self, controller: Any, project_dir: Path):
        self.controller = controller
        self.project_dir = project_dir
        self.state_path = project_dir / "ui_state.json"
        self.env_path = project_dir / ".env"
        self.example_path = project_dir / ".env.example"
        self.persona_path = project_dir / "persona.md"
        self.logs_dir = project_dir / "logs"

        self.root = tk.Tk()
        self.root.title(f"F1 25 Pit-Wall {APP_VERSION_LABEL} — {controller.engineer_name} & {controller.factory_name}")
        self.root.configure(bg=BG_DARK)
        self.root.geometry(_choose_initial_geometry(self.state_path))
        self.root.minsize(560, 700)

        self._style = _configure_dark_ttk_styles(self.root)

        self._in_devs = list_audio_devices("input")
        self._out_devs = list_audio_devices("output")
        self._binding_in_progress = False
        self._swap_lock = threading.Lock()
        self._last_log_seq = 0
        self._last_mic_warning = ""
        self._end_session_clicked = False
        self._session_saved_shown = False
        self._vol_save_after_id: str | None = None

        ui_state = _load_ui_state(self.state_path)
        self._hud_enabled_var = tk.BooleanVar(value=bool(ui_state.get("hud_overlay_enabled", False)))
        self._hud_overlay = ElenaHUDOverlay(self.root, controller.engineer_name)

        self._build_ui()
        if self._hud_enabled_var.get():
            self._hud_overlay.show()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _make_card(self, title: str) -> tk.Frame:
        outer = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        outer.pack(fill="x", padx=12, pady=(0, 7))
        tk.Label(
            outer,
            text=title.upper(),
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", padx=10, pady=(5, 3))
        return outer

    def _make_pill(self, parent: tk.Frame, title: str, initial: str, color: str) -> tk.Label:
        box = tk.Frame(parent, bg=BG_INPUT, highlightbackground=BORDER, highlightthickness=1)
        box.pack(side="left", fill="x", expand=True, padx=3)
        tk.Label(box, text=title, bg=BG_INPUT, fg=FG_MUTED, font=("Segoe UI", 7, "bold")).pack(anchor="w", padx=7, pady=(4, 0))
        val = tk.Label(box, text=initial, bg=BG_INPUT, fg=color, font=("Segoe UI", 9, "bold"))
        val.pack(anchor="w", padx=7, pady=(0, 5))
        return val

    def _build_ui(self) -> None:
        # F1 Top Accent Bar
        tk.Frame(self.root, bg=ACCENT_RED, height=4).pack(fill="x")

        # Title Header + HUD Overlay Toggle + Setup Wizard + Mute Mic
        hdr = tk.Frame(self.root, bg=BG_DARK)
        hdr.pack(fill="x", padx=12, pady=(8, 6))
        self._title_lbl = tk.Label(
            hdr,
            text=f"PIT-WALL — {self.controller.engineer_name.upper()} ({APP_VERSION_LABEL})",
            bg=BG_DARK,
            fg=FG_TEXT,
            font=("Segoe UI", 11, "bold"),
        )
        self._title_lbl.pack(side="left")

        self._mute_btn = tk.Button(
            hdr,
            text="MUTE MIC",
            command=self._toggle_mute,
            bg=BG_INPUT,
            fg=FG_TEXT,
            activebackground=ACCENT_RED,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 8, "bold"),
            relief="flat",
            padx=10,
            pady=3,
        )
        self._mute_btn.pack(side="right")

        tk.Button(
            hdr,
            text="Setup Wizard",
            command=self._on_open_setup_wizard,
            bg=ACCENT_BLUE,
            fg=FG_TEXT,
            activebackground="#1F6FEB",
            activeforeground=FG_TEXT,
            font=("Segoe UI", 8, "bold"),
            relief="flat",
            padx=10,
            pady=3,
        ).pack(side="right", padx=(0, 6))

        tk.Checkbutton(
            hdr,
            text="HUD Overlay",
            variable=self._hud_enabled_var,
            command=self._on_toggle_hud,
            bg=BG_DARK,
            fg=FG_TEXT,
            selectcolor=BG_INPUT,
            activebackground=BG_DARK,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 8, "bold"),
        ).pack(side="right", padx=(0, 8))

        # 1. Live Status Pills
        pills_row = tk.Frame(self.root, bg=BG_DARK)
        pills_row.pack(fill="x", padx=9, pady=(0, 7))
        self._pill_ready = self._make_pill(pills_row, "STATUS", "Pre-Flight...", ACCENT_CYAN)

        telem_box = tk.Frame(pills_row, bg=BG_INPUT, highlightbackground=BORDER, highlightthickness=1)
        telem_box.pack(side="left", fill="x", expand=True, padx=3)
        tk.Label(telem_box, text="F1 25 TELEMETRY", bg=BG_INPUT, fg=FG_MUTED, font=("Segoe UI", 7, "bold")).pack(
            anchor="w", padx=7, pady=(4, 0)
        )
        self._pill_telem = tk.Label(telem_box, text="Waiting", bg=BG_INPUT, fg=ACCENT_AMBER, font=("Segoe UI", 9, "bold"))
        self._pill_telem.pack(anchor="w", padx=7, pady=(0, 0))
        self._pill_telem_sub = tk.Label(
            telem_box, text="Micro-Sectors: Waiting", bg=BG_INPUT, fg=FG_MUTED, font=("Segoe UI", 7)
        )
        self._pill_telem_sub.pack(anchor="w", padx=7, pady=(0, 3))

        self._pill_radio = self._make_pill(pills_row, f"{self.controller.engineer_name.upper()} RADIO", "Connecting", ACCENT_AMBER)
        self._pill_track = self._make_pill(pills_row, "TRACK", "—", FG_TEXT)
        self._pill_marco = self._make_pill(pills_row, f"{self.controller.factory_name.upper()}", "0 pending", ACCENT_GREEN)

        # 2. Compact Crew & Profile Bar
        profile_card = self._make_card("Crew & Profile")
        prof_row = tk.Frame(profile_card, bg=BG_CARD)
        prof_row.pack(fill="x", padx=10, pady=(0, 7))

        tk.Label(prof_row, text="Driver:", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 8)).pack(side="left")
        self._driver_var = tk.StringVar(value=getattr(self.controller, "driver_name", "Driver"))
        tk.Entry(
            prof_row,
            textvariable=self._driver_var,
            width=11,
            bg=BG_INPUT,
            fg=FG_TEXT,
            insertbackground=FG_TEXT,
            relief="flat",
            font=("Segoe UI", 8),
        ).pack(side="left", padx=(4, 8), ipady=3)

        tk.Label(prof_row, text="Engineer:", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 8)).pack(side="left")
        self._engineer_var = tk.StringVar(value=self.controller.engineer_name)
        tk.Entry(
            prof_row,
            textvariable=self._engineer_var,
            width=10,
            bg=BG_INPUT,
            fg=FG_TEXT,
            insertbackground=FG_TEXT,
            relief="flat",
            font=("Segoe UI", 8),
        ).pack(side="left", padx=(4, 8), ipady=3)

        tk.Label(prof_row, text="Telemetry:", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 8)).pack(side="left")
        init_udp_port = int(getattr(self.controller, "udp_port", 20777))
        self._telem_var = tk.StringVar(
            value=TELEM_LABEL_STANDALONE if init_udp_port == 20777 else TELEM_LABEL_PNG
        )
        ttk.Combobox(
            prof_row,
            textvariable=self._telem_var,
            values=[TELEM_LABEL_PNG, TELEM_LABEL_STANDALONE],
            state="readonly",
            width=18,
        ).pack(side="left", padx=(4, 8))

        tk.Button(
            prof_row,
            text="Save",
            command=self._on_save_profile,
            bg=ACCENT_GREEN,
            fg=FG_TEXT,
            activebackground="#238636",
            activeforeground=FG_TEXT,
            font=("Segoe UI", 8, "bold"),
            relief="flat",
            padx=10,
            pady=3,
        ).pack(side="right")

        # 3. Audio Panel (Mic VU Meter + Elena Volume Boost + Elena Voice Meter + Hot-Swap Pickers)
        audio_card = self._make_card("Audio, Volume Boost & Live Levels")

        vu_row = tk.Frame(audio_card, bg=BG_CARD)
        vu_row.pack(fill="x", padx=10, pady=(0, 4))
        tk.Label(vu_row, text="Mic Level:", width=11, anchor="w", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 8)).pack(side="left")
        self._vu_canvas = tk.Canvas(vu_row, height=13, bg=BG_INPUT, highlightthickness=1, highlightbackground=BORDER)
        self._vu_canvas.pack(side="left", fill="x", expand=True, padx=6)
        self._vu_bar = self._vu_canvas.create_rectangle(0, 0, 0, 13, fill=ACCENT_GREEN, width=0)
        self._vu_pct_lbl = tk.Label(vu_row, text="0%", width=5, anchor="e", bg=BG_CARD, fg=FG_MUTED, font=("Consolas", 8))
        self._vu_pct_lbl.pack(side="right")

        # Elena Playback Volume Boost Slider (50% - 250%)
        init_gain_pct = int(round(float(getattr(self.controller, "playback_gain", PLAYBACK_GAIN_DEFAULT)) * 100.0))
        init_gain_pct = max(50, min(250, init_gain_pct))
        vol_row = tk.Frame(audio_card, bg=BG_CARD)
        vol_row.pack(fill="x", padx=10, pady=(0, 4))
        tk.Label(
            vol_row,
            text=f"{self.controller.engineer_name} Vol:",
            width=11,
            anchor="w",
            bg=BG_CARD,
            fg=FG_TEXT,
            font=("Segoe UI", 8, "bold"),
        ).pack(side="left")
        self._vol_var = tk.IntVar(value=init_gain_pct)
        self._vol_scale = tk.Scale(
            vol_row,
            from_=50,
            to=250,
            resolution=5,
            orient="horizontal",
            variable=self._vol_var,
            command=self._on_volume_changed,
            showvalue=False,
            bg=BG_CARD,
            fg=FG_TEXT,
            troughcolor=BG_INPUT,
            activebackground=ACCENT_CYAN,
            highlightthickness=0,
            bd=0,
            sliderlength=16,
            width=10,
        )
        self._vol_scale.pack(side="left", fill="x", expand=True, padx=6)
        self._vol_pct_lbl = tk.Label(
            vol_row,
            text=f"{init_gain_pct}%",
            width=5,
            anchor="e",
            bg=BG_CARD,
            fg=ACCENT_CYAN,
            font=("Consolas", 8, "bold"),
        )
        self._vol_pct_lbl.pack(side="right")

        # Live Elena Voice Output Meter
        out_vu_row = tk.Frame(audio_card, bg=BG_CARD)
        out_vu_row.pack(fill="x", padx=10, pady=(0, 5))
        tk.Label(
            out_vu_row,
            text=f"{self.controller.engineer_name} Voice:",
            width=11,
            anchor="w",
            bg=BG_CARD,
            fg=FG_TEXT,
            font=("Segoe UI", 8),
        ).pack(side="left")
        self._out_vu_canvas = tk.Canvas(out_vu_row, height=13, bg=BG_INPUT, highlightthickness=1, highlightbackground=BORDER)
        self._out_vu_canvas.pack(side="left", fill="x", expand=True, padx=6)
        self._out_vu_bar = self._out_vu_canvas.create_rectangle(0, 0, 0, 13, fill=ACCENT_CYAN, width=0)
        self._out_vu_pct_lbl = tk.Label(out_vu_row, text="0%", width=5, anchor="e", bg=BG_CARD, fg=FG_MUTED, font=("Consolas", 8))
        self._out_vu_pct_lbl.pack(side="right")

        in_row = tk.Frame(audio_card, bg=BG_CARD)
        in_row.pack(fill="x", padx=10, pady=(0, 4))
        tk.Label(in_row, text="Input Mic:", width=11, anchor="w", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 8)).pack(side="left")
        self._in_var = tk.StringVar(value=_find_label_for_device(self._in_devs, self.controller.in_dev))
        self._in_combo = ttk.Combobox(in_row, textvariable=self._in_var, values=[x[1] for x in self._in_devs], state="readonly")
        self._in_combo.pack(side="left", fill="x", expand=True)
        self._in_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_audio_changed())

        out_row = tk.Frame(audio_card, bg=BG_CARD)
        out_row.pack(fill="x", padx=10, pady=(0, 6))
        tk.Label(out_row, text="Headset Out:", width=11, anchor="w", bg=BG_CARD, fg=FG_TEXT, font=("Segoe UI", 8)).pack(side="left")
        self._out_var = tk.StringVar(value=_find_label_for_device(self._out_devs, self.controller.out_dev))
        self._out_combo = ttk.Combobox(out_row, textvariable=self._out_var, values=[x[1] for x in self._out_devs], state="readonly")
        self._out_combo.pack(side="left", fill="x", expand=True)
        self._out_combo.bind("<<ComboboxSelected>>", lambda _e: self._on_audio_changed())

        self._mic_warn_lbl = tk.Label(
            audio_card,
            text="",
            bg="#3B2300",
            fg="#FFD166",
            font=("Segoe UI", 8, "bold"),
            anchor="w",
            justify="left",
            wraplength=540,
            padx=8,
            pady=4,
        )

        # 4. Push-to-Talk Panel
        ptt_card = self._make_card("Push-to-Talk & Racing Wheel Binding")
        ptt_row = tk.Frame(ptt_card, bg=BG_CARD)
        ptt_row.pack(fill="x", padx=10, pady=(0, 7))

        self._mode_var = tk.StringVar(value=self.controller.mic_mode)
        tk.Radiobutton(
            ptt_row,
            text="PTT",
            variable=self._mode_var,
            value="ptt",
            command=self._on_mode_changed,
            bg=BG_CARD,
            fg=FG_TEXT,
            selectcolor=BG_INPUT,
            activebackground=BG_CARD,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 9, "bold"),
        ).pack(side="left")
        tk.Radiobutton(
            ptt_row,
            text="Open Mic (VAD)",
            variable=self._mode_var,
            value="vad",
            command=self._on_mode_changed,
            bg=BG_CARD,
            fg=FG_TEXT,
            selectcolor=BG_INPUT,
            activebackground=BG_CARD,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 9),
        ).pack(side="left", padx=(8, 12))

        self._bind_btn = tk.Button(
            ptt_row,
            text="Bind Wheel / Key PTT",
            command=self._on_bind_ptt,
            bg=ACCENT_BLUE,
            fg=FG_TEXT,
            activebackground="#1F6FEB",
            activeforeground=FG_TEXT,
            font=("Segoe UI", 8, "bold"),
            relief="flat",
            padx=10,
            pady=4,
        )
        self._bind_btn.pack(side="right")

        self._binding_lbl = tk.Label(
            ptt_row,
            text=self.controller.get_ptt_label(),
            bg=BG_CARD,
            fg=ACCENT_CYAN,
            font=("Consolas", 9, "bold"),
        )
        self._binding_lbl.pack(side="right", padx=8)

        # 5. Quick Action Buttons
        actions_card = self._make_card("Quick Actions")
        btn_grid = tk.Frame(actions_card, bg=BG_CARD)
        btn_grid.pack(fill="x", padx=8, pady=(0, 7))

        def _qbtn(col: int, text: str, bg: str, cmd: Any) -> tk.Button:
            b = tk.Button(
                btn_grid,
                text=text,
                command=cmd,
                bg=bg,
                fg=FG_TEXT,
                activebackground=BORDER,
                activeforeground=FG_TEXT,
                font=("Segoe UI", 8, "bold"),
                relief="flat",
                pady=5,
            )
            b.grid(row=col // 2, column=col % 2, sticky="ew", padx=3, pady=2)
            return b

        btn_grid.columnconfigure(0, weight=1)
        btn_grid.columnconfigure(1, weight=1)
        _qbtn(0, "Pre-Flight Test", ACCENT_GREEN, self.controller.trigger_preflight_test)
        _qbtn(1, "Check Wheel & Setup", BG_INPUT, self.controller.trigger_wheel_setup_check)
        _qbtn(2, "Look at My Screen", BG_INPUT, self.controller.trigger_screen_look)
        _qbtn(3, "Radio Test", BG_INPUT, self.controller.trigger_radio_test)
        is_frozen = bool(getattr(sys, "frozen", False))
        marco_btn = tk.Button(
            btn_grid,
            text=(
                f"{self.controller.factory_name} Patching (Source Install Only)"
                if is_frozen
                else f"Run {self.controller.factory_name} (Patch Queue)"
            ),
            command=self.controller.trigger_run_factory,
            state="disabled" if is_frozen else "normal",
            bg=BG_INPUT,
            fg=FG_DISABLED if is_frozen else FG_TEXT,
            disabledforeground=FG_DISABLED,
            activebackground=BORDER,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 8, "bold"),
            relief="flat",
            pady=5,
        )
        marco_btn.grid(row=2, column=0, columnspan=2, sticky="ew", padx=3, pady=2)

        # 6. Session Wrap-Up & Quick Files Row (End Session + Open Persona + Open Logs)
        session_row = tk.Frame(self.root, bg=BG_DARK)
        session_row.pack(fill="x", padx=12, pady=(0, 7))

        self._end_session_btn = tk.Button(
            session_row,
            text="End Session (Save Memory, Persona & Logs)",
            command=self._on_end_session,
            bg=ACCENT_RED,
            fg=FG_TEXT,
            activebackground="#B80500",
            activeforeground=FG_TEXT,
            disabledforeground="#F0F6FC",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padx=14,
            pady=6,
        )
        self._end_session_btn.pack(side="left", fill="x", expand=True, padx=(0, 6))

        tk.Button(
            session_row,
            text="Open Persona",
            command=self._on_open_persona,
            bg=BG_INPUT,
            fg=FG_TEXT,
            activebackground=BORDER,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 8, "bold"),
            relief="flat",
            padx=10,
            pady=6,
        ).pack(side="left", padx=(0, 6))

        tk.Button(
            session_row,
            text="Open Logs",
            command=self._on_open_logs,
            bg=BG_INPUT,
            fg=FG_TEXT,
            activebackground=BORDER,
            activeforeground=FG_TEXT,
            font=("Segoe UI", 8, "bold"),
            relief="flat",
            padx=10,
            pady=6,
        ).pack(side="left")

        # 7. Live Activity Log
        log_card = tk.Frame(self.root, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1)
        log_card.pack(fill="both", expand=True, padx=12, pady=(0, 12))
        tk.Label(
            log_card,
            text="LIVE PIT-WALL ACTIVITY LOG",
            bg=BG_CARD,
            fg=FG_MUTED,
            font=("Segoe UI", 8, "bold"),
        ).pack(anchor="w", padx=10, pady=(5, 3))

        log_frame = tk.Frame(log_card, bg=BG_DARK)
        log_frame.pack(fill="both", expand=True, padx=8, pady=(0, 8))
        self._log_text = tk.Text(
            log_frame,
            bg=BG_DARK,
            fg="#C9D1D9",
            font=("Consolas", 8),
            relief="flat",
            wrap="word",
            state="disabled",
            height=9,
        )
        sb = tk.Scrollbar(log_frame, command=self._log_text.yview, bg=BG_INPUT)
        self._log_text.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self._log_text.pack(side="left", fill="both", expand=True)

    # ---- UI Event Handlers ----

    def _on_open_setup_wizard(self) -> None:
        if run_first_run_wizard(self.env_path, self.example_path, parent=self.root, controller=self.controller):
            vals = read_env_values(self.env_path)
            drv = vals.get("DRIVER_NAME", "Driver").strip() or "Driver"
            eng = vals.get("ENGINEER_NAME", "Elena").strip() or "Elena"
            port = _parse_optional_int(vals.get("UDP_FALLBACK_PORT", "20777")) or 20777
            mode = vals.get("MIC_MODE", self.controller.mic_mode).strip().lower()
            in_idx = _parse_optional_int(vals.get("AUDIO_INPUT_DEVICE", ""))
            out_idx = _parse_optional_int(vals.get("AUDIO_OUTPUT_DEVICE", ""))

            self._driver_var.set(drv)
            self._engineer_var.set(eng)
            self._telem_var.set(TELEM_LABEL_STANDALONE if port == 20777 else TELEM_LABEL_PNG)
            self._in_var.set(_find_label_for_device(self._in_devs, in_idx))
            self._out_var.set(_find_label_for_device(self._out_devs, out_idx))
            if mode in ("ptt", "vad"):
                self._mode_var.set(mode)
                self.controller.set_mic_mode(mode)
            self._binding_lbl.configure(text=self.controller.get_ptt_label())
            if in_idx != self.controller.in_dev or out_idx != self.controller.out_dev:
                self._on_audio_changed()
            self.controller.log(
                f"[Config] Setup Wizard saved (.env updated: Driver={drv}, Engineer={eng}, UDP={port})."
            )

    def _on_save_profile(self) -> None:
        drv = self._driver_var.get().strip() or "Driver"
        eng = self._engineer_var.get().strip() or "Elena"
        is_standalone = self._telem_var.get() == TELEM_LABEL_STANDALONE
        udp_port = "20777" if is_standalone else "20778"
        updates = {
            "DRIVER_NAME": drv,
            "ENGINEER_NAME": eng,
            "UDP_FALLBACK_ENABLE": "true",
            "UDP_FALLBACK_PORT": udp_port,
        }
        if not is_standalone:
            updates["PNG_MCP_URL"] = "http://localhost:4770"
        try:
            update_env_file(self.env_path, updates, example_path=self.example_path)
            self.controller.log(
                f"[Config] Saved Crew & Profile to .env (Driver={drv}, Engineer={eng}, Telemetry={self._telem_var.get()}). "
                "Relaunch app to apply name/telemetry port changes."
            )
        except Exception as exc:
            self.controller.log(f"[Config] Failed to save profile: {exc}")

    def _on_end_session(self) -> None:
        if self._session_saved_shown:
            self._on_close()
            return
        if self._end_session_clicked:
            return
        self._end_session_clicked = True
        self._end_session_btn.configure(
            text="Ending Session (Saving Transcript, Memory & Persona)...",
            bg=ACCENT_AMBER,
            state="disabled",
        )
        self.controller.request_end_session()

    def _on_open_persona(self) -> None:
        if not self.persona_path.exists():
            self.controller.log(f"[Files] {self.persona_path.name} not found yet.")
            return
        ok, msg = _open_os_path(self.persona_path)
        self.controller.log(f"[Files] {msg}" if ok else f"[Files] {msg}")

    def _on_open_logs(self) -> None:
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        ok, msg = _open_os_path(self.logs_dir)
        self.controller.log(f"[Files] Opened logs/ folder." if ok else f"[Files] {msg}")

    def _on_toggle_hud(self) -> None:
        enabled = bool(self._hud_enabled_var.get())
        if enabled:
            self._hud_overlay.show()
        else:
            self._hud_overlay.hide()
        _save_ui_state(self.state_path, {"hud_overlay_enabled": enabled})
        self.controller.log(f"[HUD] Click-through floating overlay {'ON' if enabled else 'OFF'}.")

    def _on_volume_changed(self, raw_val: str) -> None:
        try:
            pct = max(50, min(250, int(round(float(raw_val)))))
        except ValueError:
            return
        gain = round(pct / 100.0, 2)
        self._vol_pct_lbl.configure(text=f"{pct}%")
        self.controller.set_playback_gain(gain)
        if self._vol_save_after_id is not None:
            try:
                self.root.after_cancel(self._vol_save_after_id)
            except Exception:
                pass
        self._vol_save_after_id = self.root.after(400, lambda g=gain: self._persist_playback_gain(g))

    def _persist_playback_gain(self, gain: float) -> None:
        self._vol_save_after_id = None
        try:
            update_env_file(self.env_path, {"PLAYBACK_GAIN": f"{gain:.2f}"}, example_path=self.example_path)
        except Exception:
            pass

    def _toggle_mute(self) -> None:
        muted = self.controller.toggle_mute()
        if muted:
            self._mute_btn.configure(text="UNMUTE MIC", bg=ACCENT_RED)
        else:
            self._mute_btn.configure(text="MUTE MIC", bg=BG_INPUT)

    def _on_audio_changed(self) -> None:
        in_idx = _parse_device_from_label(self._in_devs, self._in_var.get())
        out_idx = _parse_device_from_label(self._out_devs, self._out_var.get())

        def _swap_worker() -> None:
            with self._swap_lock:
                self.controller.hot_swap_audio(in_idx, out_idx)
                try:
                    update_env_file(
                        self.env_path,
                        {
                            "AUDIO_INPUT_DEVICE": "" if in_idx is None else str(in_idx),
                            "AUDIO_OUTPUT_DEVICE": "" if out_idx is None else str(out_idx),
                        },
                        example_path=self.example_path,
                    )
                except Exception:
                    pass

        threading.Thread(target=_swap_worker, daemon=True).start()

    def _on_mode_changed(self) -> None:
        mode = self._mode_var.get()
        self.controller.set_mic_mode(mode)
        try:
            update_env_file(self.env_path, {"MIC_MODE": mode}, example_path=self.example_path)
        except Exception:
            pass

    def _on_bind_ptt(self) -> None:
        if self._binding_in_progress:
            return
        self._binding_in_progress = True
        self._bind_btn.configure(text="Press Wheel / Key...", bg=ACCENT_AMBER)

        def _worker() -> None:
            new_binding = self.controller.capture_ptt_bind(timeout_sec=10.0)

            def _finish() -> None:
                self._binding_in_progress = False
                self._bind_btn.configure(text="Bind Wheel / Key PTT", bg=ACCENT_BLUE)
                if new_binding is not None:
                    self._binding_lbl.configure(text=new_binding.label())
                    try:
                        update_env_file(
                            self.env_path,
                            {
                                "PTT_SOURCE": new_binding.source,
                                "PTT_KEY": new_binding.key_name,
                                "PTT_WHEEL_ID": str(new_binding.wheel_id),
                                "PTT_WHEEL_BUTTON": str(new_binding.wheel_button),
                            },
                            example_path=self.example_path,
                        )
                    except Exception:
                        pass

            try:
                self.root.after(0, _finish)
            except Exception:
                pass

        threading.Thread(target=_worker, daemon=True).start()

    def _refresh_loop(self) -> None:
        snap = self.controller.get_ui_snapshot()
        ending_session = bool(snap.get("ending_session"))
        session_saved = bool(snap.get("session_saved"))

        # Keep window open during explicit End Session wrap-up & once Session Saved
        if not self.controller.running and not ending_session and not session_saved:
            self._on_close()
            return

        # Status pills
        readiness = snap.get("readiness", "Pre-Flight...")
        rd_color = (
            ACCENT_GREEN
            if readiness in ("Ready to Race", "Session Saved")
            else (ACCENT_AMBER if readiness in ("Check Mic", "Reconnecting", "Ending Session...") else ACCENT_CYAN)
        )
        self._pill_ready.configure(text=readiness, fg=rd_color)

        telem = snap["telemetry"]
        t_color = (
            ACCENT_GREEN
            if telem == "MCP+UDP"
            else (ACCENT_CYAN if telem == "UDP" else ACCENT_AMBER)
        )
        self._pill_telem.configure(text=telem, fg=t_color)
        telem_detail = str(snap.get("telemetry_detail") or "")
        if telem_detail:
            sub_color = (
                ACCENT_GREEN
                if "Ready" in telem_detail
                else (ACCENT_AMBER if "Conflict" in telem_detail else FG_MUTED)
            )
            self._pill_telem_sub.configure(text=telem_detail, fg=sub_color)

        radio = snap["radio"]
        r_color = (
            ACCENT_RED
            if radio == "TX"
            else (
                ACCENT_BLUE
                if radio == "Speaking"
                else (ACCENT_GREEN if radio == "Online" else (FG_MUTED if radio in ("Muted", "Offline") else ACCENT_AMBER))
            )
        )
        self._pill_radio.configure(text=radio, fg=r_color)

        self._pill_track.configure(text=snap["track"] or "—")

        pending = int(snap["pending_tickets"])
        self._pill_marco.configure(
            text=f"{pending} pending",
            fg=ACCENT_AMBER if pending > 0 else ACCENT_GREEN,
        )

        # Flip End Session button to Close Window once wrap-up finishes cleanly
        if session_saved and not self._session_saved_shown:
            self._session_saved_shown = True
            self._end_session_btn.configure(
                text="Close Window (Session Saved ✓)",
                bg=ACCENT_GREEN,
                activebackground="#238636",
                state="normal",
            )

        # Virtual Mic Warning Badge
        mic_warn = str(snap.get("mic_warning") or "")
        if mic_warn != self._last_mic_warning:
            self._last_mic_warning = mic_warn
            if mic_warn:
                self._mic_warn_lbl.configure(text=f"WARN: {mic_warn}")
                self._mic_warn_lbl.pack(fill="x", padx=10, pady=(0, 8))
            else:
                self._mic_warn_lbl.pack_forget()

        # Live Mic VU Meter
        level = max(0.0, min(1.0, float(snap["mic_level"])))
        w = max(1, self._vu_canvas.winfo_width())
        bar_w = int(w * level)
        vu_color = ACCENT_RED if level > 0.85 else (ACCENT_AMBER if level > 0.55 else ACCENT_GREEN)
        self._vu_canvas.coords(self._vu_bar, 0, 0, bar_w, 13)
        self._vu_canvas.itemconfigure(self._vu_bar, fill=vu_color)
        self._vu_pct_lbl.configure(text=f"{int(level * 100):d}%")

        # Live Elena Voice Output Meter
        out_lvl = max(0.0, min(1.0, float(snap.get("output_level", 0.0))))
        ow = max(1, self._out_vu_canvas.winfo_width())
        obar_w = int(ow * out_lvl)
        out_color = ACCENT_AMBER if out_lvl > 0.85 else (ACCENT_CYAN if out_lvl > 0.40 else ACCENT_BLUE)
        self._out_vu_canvas.coords(self._out_vu_bar, 0, 0, obar_w, 13)
        self._out_vu_canvas.itemconfigure(self._out_vu_bar, fill=out_color)
        self._out_vu_pct_lbl.configure(text=f"{int(out_lvl * 100):d}%")

        # Floating Click-Through Elena HUD Overlay
        if self._hud_overlay.visible:
            self._hud_overlay.update_state(
                radio=radio,
                output_level=out_lvl,
                last_corner_delta=str(snap.get("last_corner_delta") or ""),
            )

        # Activity Log
        new_seq, new_lines = self.controller.pop_logs_since(self._last_log_seq)
        if new_lines:
            self._last_log_seq = new_seq
            self._log_text.configure(state="normal")
            for ln in new_lines:
                self._log_text.insert("end", ln + "\n")
            line_count = int(self._log_text.index("end-1c").split(".")[0])
            if line_count > 200:
                self._log_text.delete("1.0", f"{line_count - 200}.0")
            self._log_text.see("end")
            self._log_text.configure(state="disabled")

        self.root.after(100, self._refresh_loop)

    def _on_close(self) -> None:
        try:
            self._hud_overlay.hide()
        except Exception:
            pass
        try:
            _save_ui_state(
                self.state_path,
                {
                    "geometry": self.root.geometry(),
                    "hud_overlay_enabled": bool(self._hud_enabled_var.get()),
                },
            )
        except Exception:
            pass
        if not self._session_saved_shown:
            self.controller.request_shutdown()
        try:
            self.root.destroy()
        except Exception:
            pass

    def run(self) -> None:
        self.root.after(100, self._refresh_loop)
        self.root.mainloop()
