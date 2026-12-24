"""Native Windows Racing Wheel & Keyboard Push-to-Talk input listener.

Uses Windows' built-in `winmm.dll` (`joyGetPosEx` via ctypes) polled at ~50 Hz
in a tiny daemon thread (~0% CPU, zero extra dependencies) to read button presses
from ANY Windows racing wheel (Logitech, Thrustmaster, Moza, Fanatec, etc.),
alongside global keyboard fallback via `pynput`.
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import dataclass
import sys
import threading
import time
from typing import Any, Callable

from pynput import keyboard

# ---------------------------------------------------------------------------
# Windows winmm.dll joystick structs & constants
# ---------------------------------------------------------------------------

JOYERR_NOERROR = 0
JOY_RETURNBUTTONS = 0x00000080
JOY_RETURNALL = 0x000000FF
MAXPNAMELEN = 32


class JOYINFOEX(ctypes.Structure):
    _fields_ = [
        ("dwSize", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("dwXpos", wintypes.DWORD),
        ("dwYpos", wintypes.DWORD),
        ("dwZpos", wintypes.DWORD),
        ("dwRpos", wintypes.DWORD),
        ("dwUpos", wintypes.DWORD),
        ("dwVpos", wintypes.DWORD),
        ("dwButtons", wintypes.DWORD),
        ("dwButtonNumber", wintypes.DWORD),
        ("dwPOV", wintypes.DWORD),
        ("dwReserved1", wintypes.DWORD),
        ("dwReserved2", wintypes.DWORD),
    ]


class JOYCAPSW(ctypes.Structure):
    _fields_ = [
        ("wMid", wintypes.WORD),
        ("wPid", wintypes.WORD),
        ("szPname", wintypes.WCHAR * MAXPNAMELEN),
        ("wXmin", wintypes.UINT),
        ("wXmax", wintypes.UINT),
        ("wYmin", wintypes.UINT),
        ("wYmax", wintypes.UINT),
        ("wZmin", wintypes.UINT),
        ("wZmax", wintypes.UINT),
        ("wNumButtons", wintypes.UINT),
        ("wPeriodMin", wintypes.UINT),
        ("wPeriodMax", wintypes.UINT),
        ("wRmin", wintypes.UINT),
        ("wRmax", wintypes.UINT),
        ("wUmin", wintypes.UINT),
        ("wUmax", wintypes.UINT),
        ("wVmin", wintypes.UINT),
        ("wVmax", wintypes.UINT),
        ("wCaps", wintypes.UINT),
        ("wMaxAxes", wintypes.UINT),
        ("wNumAxes", wintypes.UINT),
        ("wMaxButtons", wintypes.UINT),
        ("szRegKey", wintypes.WCHAR * MAXPNAMELEN),
        ("szOEMVxD", wintypes.WCHAR * 260),
    ]


_winmm: Any = None
if sys.platform == "win32":
    try:
        _winmm = ctypes.windll.winmm
    except Exception:
        _winmm = None


# ---------------------------------------------------------------------------
# Key normalization helpers
# ---------------------------------------------------------------------------

_KEY_ALIASES: dict[str, str] = {
    "right_ctrl": "ctrl_r",
    "rctrl": "ctrl_r",
    "left_ctrl": "ctrl_l",
    "lctrl": "ctrl_l",
    "right_alt": "alt_r",
    "ralt": "alt_r",
    "left_alt": "alt_l",
    "lalt": "alt_l",
    "right_shift": "shift_r",
    "rshift": "shift_r",
    "left_shift": "shift_l",
    "lshift": "shift_l",
    "capslock": "caps_lock",
}


def parse_keyboard_key(name: str) -> Any:
    key_name = (name or "").strip().lower().replace("-", "_").replace(" ", "_")
    key_name = _KEY_ALIASES.get(key_name, key_name)
    if hasattr(keyboard.Key, key_name):
        return getattr(keyboard.Key, key_name)
    return keyboard.KeyCode.from_char(key_name[0]) if key_name else keyboard.Key.ctrl_r


def format_keyboard_key(key: Any) -> str:
    """Convert a pynput key object into a stable .env string."""
    if isinstance(key, keyboard.Key):
        name = key.name or "ctrl_r"
        if name == "ctrl_r":
            return "RIGHT_CTRL"
        if name == "ctrl_l":
            return "LEFT_CTRL"
        if name == "alt_r":
            return "RIGHT_ALT"
        if name == "alt_l":
            return "LEFT_ALT"
        if name == "shift_r":
            return "RIGHT_SHIFT"
        if name == "shift_l":
            return "LEFT_SHIFT"
        return name.upper()
    char = getattr(key, "char", None)
    if isinstance(char, str) and char.strip():
        return char.strip().upper()
    return "RIGHT_CTRL"


# ---------------------------------------------------------------------------
# Connected Windows Racing Wheel / Controller Enumeration
# ---------------------------------------------------------------------------


@dataclass
class WheelDevice:
    joy_id: int
    name: str
    num_buttons: int


def list_connected_wheels() -> list[WheelDevice]:
    """List currently attached Windows game controllers / racing wheels via winmm.dll."""
    if _winmm is None:
        return []
    devices: list[WheelDevice] = []
    try:
        max_devs = min(int(_winmm.joyGetNumDevs()), 16)
    except Exception:
        return []

    info = JOYINFOEX()
    info.dwSize = ctypes.sizeof(JOYINFOEX)
    info.dwFlags = JOY_RETURNBUTTONS

    caps = JOYCAPSW()
    caps_size = ctypes.sizeof(JOYCAPSW)

    for joy_id in range(max_devs):
        try:
            if _winmm.joyGetPosEx(joy_id, ctypes.byref(info)) != JOYERR_NOERROR:
                continue
            name = f"Wheel #{joy_id}"
            n_buttons = 32
            if _winmm.joyGetDevCapsW(joy_id, ctypes.byref(caps), caps_size) == JOYERR_NOERROR:
                if caps.szPname:
                    name = str(caps.szPname).strip()
                n_buttons = int(caps.wNumButtons) or 32
            devices.append(WheelDevice(joy_id=joy_id, name=name, num_buttons=n_buttons))
        except Exception:
            continue
    return devices


def _read_wheel_buttons(joy_id: int) -> int | None:
    if _winmm is None:
        return None
    info = JOYINFOEX()
    info.dwSize = ctypes.sizeof(JOYINFOEX)
    info.dwFlags = JOY_RETURNBUTTONS
    if _winmm.joyGetPosEx(joy_id, ctypes.byref(info)) != JOYERR_NOERROR:
        return None
    return int(info.dwButtons)


def _norm_axis(raw: int, lo: int, hi: int) -> float:
    span = hi - lo
    if span <= 0:
        return max(0.0, min(1.0, float(raw) / 65535.0))
    return max(0.0, min(1.0, (float(raw) - float(lo)) / float(span)))


def read_physical_wheel_axes(joy_id: int | None = None) -> dict[str, Any] | None:
    """Strictly read-only Windows winmm.dll joystick axis snapshot for calibration diagnostics.

    Reads normalized [0.0..1.0] physical axes (x, y, z, r, u, v) via `joyGetPosEx` without
    writing or injecting anything (100% EA-Anticheat safe). Returns None if no wheel attached.
    """
    if _winmm is None:
        return None

    target_id = joy_id
    if target_id is None:
        wheels = list_connected_wheels()
        if not wheels:
            return None
        target_id = wheels[0].joy_id

    info = JOYINFOEX()
    info.dwSize = ctypes.sizeof(JOYINFOEX)
    info.dwFlags = JOY_RETURNALL
    try:
        if _winmm.joyGetPosEx(target_id, ctypes.byref(info)) != JOYERR_NOERROR:
            return None
        caps = JOYCAPSW()
        caps_size = ctypes.sizeof(JOYCAPSW)
        has_caps = _winmm.joyGetDevCapsW(target_id, ctypes.byref(caps), caps_size) == JOYERR_NOERROR
        name = str(caps.szPname).strip() if (has_caps and caps.szPname) else f"Wheel #{target_id}"
        num_axes = int(caps.wNumAxes) if has_caps else 6

        if has_caps:
            axes = {
                "x": round(_norm_axis(int(info.dwXpos), int(caps.wXmin), int(caps.wXmax)), 4),
                "y": round(_norm_axis(int(info.dwYpos), int(caps.wYmin), int(caps.wYmax)), 4),
                "z": round(_norm_axis(int(info.dwZpos), int(caps.wZmin), int(caps.wZmax)), 4),
                "r": round(_norm_axis(int(info.dwRpos), int(caps.wRmin), int(caps.wRmax)), 4),
                "u": round(_norm_axis(int(info.dwUpos), int(caps.wUmin), int(caps.wUmax)), 4),
                "v": round(_norm_axis(int(info.dwVpos), int(caps.wVmin), int(caps.wVmax)), 4),
            }
        else:
            axes = {
                "x": round(max(0.0, min(1.0, int(info.dwXpos) / 65535.0)), 4),
                "y": round(max(0.0, min(1.0, int(info.dwYpos) / 65535.0)), 4),
                "z": round(max(0.0, min(1.0, int(info.dwZpos) / 65535.0)), 4),
                "r": round(max(0.0, min(1.0, int(info.dwRpos) / 65535.0)), 4),
                "u": round(max(0.0, min(1.0, int(info.dwUpos) / 65535.0)), 4),
                "v": round(max(0.0, min(1.0, int(info.dwVpos) / 65535.0)), 4),
            }

        return {
            "joy_id": int(target_id),
            "device": name,
            "num_axes": num_axes,
            "axes_norm": axes,
        }
    except Exception:
        return None


def _first_pressed_button_index(mask: int) -> int | None:
    """Return 1-based button number for the lowest set bit in dwButtons."""
    if mask <= 0:
        return None
    for bit in range(32):
        if mask & (1 << bit):
            return bit + 1
    return None


# ---------------------------------------------------------------------------
# Unified PTT Binding Config & Listener (Wheel + Keyboard)
# ---------------------------------------------------------------------------


@dataclass
class PTTBinding:
    source: str = "keyboard"  # "wheel" | "keyboard"
    key_name: str = "RIGHT_CTRL"
    wheel_id: int = 0
    wheel_button: int = 1  # 1-based button index (bitmask = 1 << (wheel_button - 1))

    def label(self) -> str:
        if self.source == "wheel":
            return f"Wheel #{self.wheel_id} Btn {self.wheel_button}"
        return f"Key [{self.key_name}]"


class UnifiedPTTListener:
    """Listens for either a bound Racing Wheel button (50 Hz winmm.dll) or Keyboard hotkey.

    Supports live hot-rebinding without restarting the app or interrupting audio.
    """

    def __init__(
        self,
        binding: PTTBinding,
        on_press: Callable[[], None],
        on_release: Callable[[], None],
        poll_hz: float = 50.0,
    ):
        self._lock = threading.Lock()
        self._binding = binding
        self._target_key = parse_keyboard_key(binding.key_name)
        self._on_press = on_press
        self._on_release = on_release
        self._poll_interval = 1.0 / max(10.0, poll_hz)

        self._running = False
        self._enabled = True
        self._pressed = False
        self._wheel_thread: threading.Thread | None = None
        self._kb_listener: keyboard.Listener | None = None

        # Interactive one-click bind capture state
        self._capture_event = threading.Event()
        self._capture_active = False
        self._captured_binding: PTTBinding | None = None

    @property
    def binding(self) -> PTTBinding:
        with self._lock:
            return PTTBinding(
                source=self._binding.source,
                key_name=self._binding.key_name,
                wheel_id=self._binding.wheel_id,
                wheel_button=self._binding.wheel_button,
            )

    def set_enabled(self, enabled: bool) -> None:
        with self._lock:
            was_pressed = self._pressed
            self._enabled = enabled
            if not enabled and was_pressed:
                self._pressed = False
        if not enabled and was_pressed:
            self._on_release()

    def update_binding(self, binding: PTTBinding) -> None:
        with self._lock:
            was_pressed = self._pressed
            self._binding = binding
            self._target_key = parse_keyboard_key(binding.key_name)
            self._pressed = False
        if was_pressed:
            self._on_release()

    def start(self) -> None:
        if self._running:
            return
        self._running = True

        self._kb_listener = keyboard.Listener(
            on_press=self._handle_kb_press,
            on_release=self._handle_kb_release,
        )
        self._kb_listener.daemon = True
        self._kb_listener.start()

        if _winmm is not None:
            self._wheel_thread = threading.Thread(
                target=self._wheel_poll_loop,
                name="wheel-ptt-poll",
                daemon=True,
            )
            self._wheel_thread.start()

    def stop(self) -> None:
        self._running = False
        if self._kb_listener is not None:
            try:
                self._kb_listener.stop()
            except Exception:
                pass
            self._kb_listener = None
        if self._wheel_thread is not None and self._wheel_thread.is_alive():
            self._wheel_thread.join(timeout=0.5)
        self._wheel_thread = None

    def capture_next_bind(self, timeout_sec: float = 10.0) -> PTTBinding | None:
        """Wait for the next racing wheel button OR keyboard press to bind as PTT."""
        baseline: dict[int, int] = {}
        for dev in list_connected_wheels():
            mask = _read_wheel_buttons(dev.joy_id)
            baseline[dev.joy_id] = mask if mask is not None else 0

        with self._lock:
            self._captured_binding = None
            self._capture_event.clear()
            self._capture_active = True

        deadline = time.monotonic() + timeout_sec
        try:
            while time.monotonic() < deadline:
                if self._capture_event.is_set():
                    with self._lock:
                        return self._captured_binding

                # Poll all attached wheels for any newly pressed button
                for dev_id in list(baseline.keys()) or list(range(4)):
                    mask = _read_wheel_buttons(dev_id)
                    if mask is None:
                        continue
                    prev = baseline.get(dev_id, 0)
                    newly_pressed = mask & ~prev
                    baseline[dev_id] = mask
                    if newly_pressed:
                        btn = _first_pressed_button_index(newly_pressed)
                        if btn is not None:
                            return PTTBinding(
                                source="wheel",
                                key_name=self._binding.key_name,
                                wheel_id=dev_id,
                                wheel_button=btn,
                            )
                time.sleep(0.02)
            return None
        finally:
            with self._lock:
                self._capture_active = False

    def _handle_kb_press(self, key: Any) -> None:
        with self._lock:
            if self._capture_active:
                self._captured_binding = PTTBinding(
                    source="keyboard",
                    key_name=format_keyboard_key(key),
                    wheel_id=self._binding.wheel_id,
                    wheel_button=self._binding.wheel_button,
                )
                self._capture_active = False
                self._capture_event.set()
                return
            if not self._enabled or self._binding.source != "keyboard":
                return
            if key == self._target_key and not self._pressed:
                self._pressed = True
                fire = True
            else:
                fire = False
        if fire:
            self._on_press()

    def _handle_kb_release(self, key: Any) -> None:
        with self._lock:
            if self._binding.source != "keyboard":
                return
            if key == self._target_key and self._pressed:
                self._pressed = False
                fire = True
            else:
                fire = False
        if fire:
            self._on_release()

    def _wheel_poll_loop(self) -> None:
        """~50 Hz daemon poll via winmm.dll joyGetPosEx (~0% CPU)."""
        while self._running:
            with self._lock:
                capture = self._capture_active
                enabled = self._enabled
                binding = self._binding
                was_pressed = self._pressed

            if not capture and enabled and binding.source == "wheel":
                mask = _read_wheel_buttons(binding.wheel_id)
                bit = 1 << max(0, binding.wheel_button - 1)
                is_down = bool(mask is not None and (mask & bit))
                if is_down and not was_pressed:
                    with self._lock:
                        self._pressed = True
                    self._on_press()
                elif not is_down and was_pressed:
                    with self._lock:
                        self._pressed = False
                    self._on_release()

            time.sleep(self._poll_interval)
