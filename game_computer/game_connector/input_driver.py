"""Safe keyboard and smooth relative-mouse input driver for GTA 5 on Windows."""

from __future__ import annotations

import ctypes
import threading
import time
from typing import Optional

from shared.protocol import ALLOWED_KEYS, ControlCommand

try:
    import pydirectinput

    pydirectinput.PAUSE = 0.0
    pydirectinput.FAILSAFE = False
except ImportError:  # pragma: no cover - allows importing in tests/non-Windows
    pydirectinput = None  # type: ignore[assignment]

KEY_ALIASES: dict[str, str] = {
    "caps": "capslock",
}

MOUSEEVENTF_MOVE = 0x0001
INPUT_MOUSE = 0


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT)]


class _INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.c_ulong), ("union", _INPUT_UNION)]


def _send_relative_mouse(dx: int, dy: int) -> None:
    """Emit a native Win32 relative mouse delta so DirectInput/RawInput cameras pan reliably."""
    if dx == 0 and dy == 0:
        return
    if hasattr(ctypes, "windll"):
        inp = _INPUT(
            type=INPUT_MOUSE,
            union=_INPUT_UNION(
                mi=_MOUSEINPUT(
                    dx=int(dx),
                    dy=int(dy),
                    mouseData=0,
                    dwFlags=MOUSEEVENTF_MOVE,
                    time=0,
                    dwExtraInfo=None,
                )
            ),
        )
        ctypes.windll.user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(inp))
    elif pydirectinput is not None:
        pydirectinput.moveRel(int(dx), int(dy), relative=True)


def _map_key(key: str) -> str:
    return KEY_ALIASES.get(key, key)


class InputDriver:
    """Applies ControlCommands safely with diffed key holds and a deadman watchdog."""

    def __init__(self, watchdog_sec: float = 3.0) -> None:
        self.watchdog_sec = watchdog_sec
        self._lock = threading.Lock()
        self._held_keys: set[str] = set()
        self._hold_until: float = 0.0
        self._last_cmd_at: float = time.monotonic()
        self._stop_event = threading.Event()
        self._mouse_thread: Optional[threading.Thread] = None
        self._watchdog_thread = threading.Thread(target=self._watchdog_loop, daemon=True)
        self._watchdog_thread.start()

    @property
    def held_keys(self) -> set[str]:
        with self._lock:
            return set(self._held_keys)

    def _watchdog_loop(self) -> None:
        while not self._stop_event.wait(0.1):
            now = time.monotonic()
            should_release = False
            with self._lock:
                if self._held_keys and (now > self._hold_until or (now - self._last_cmd_at) > self.watchdog_sec):
                    should_release = True
            if should_release:
                self.release_all()

    def release_all(self) -> None:
        """Immediately release every key currently held by the AI."""
        with self._lock:
            keys_to_release = list(self._held_keys)
            self._held_keys.clear()
            self._hold_until = 0.0

        if pydirectinput is None:
            return
        for key in keys_to_release:
            try:
                pydirectinput.keyUp(_map_key(key))
            except Exception:
                pass

    def _smooth_mouse_worker(self, dx: int, dy: int, steps: Optional[int] = None, total_sec: float = 0.25) -> None:
        if dx == 0 and dy == 0:
            return
        if steps is None:
            steps = max(12, min(32, max(abs(dx), abs(dy)) // 45))
        step_sleep = total_sec / steps
        rem_x = 0.0
        rem_y = 0.0
        for _ in range(steps):
            if self._stop_event.is_set():
                return
            rem_x += dx / steps
            rem_y += dy / steps
            ix = int(round(rem_x))
            iy = int(round(rem_y))
            rem_x -= ix
            rem_y -= iy
            _send_relative_mouse(ix, iy)
            time.sleep(step_sleep)

    def apply(self, cmd: ControlCommand) -> None:
        """Execute a validated ControlCommand on the Game Laptop."""
        if cmd.release_all:
            self.release_all()
            return

        now = time.monotonic()
        target_hold = {k for k in cmd.keys_hold if k in ALLOWED_KEYS}

        with self._lock:
            self._last_cmd_at = now
            self._hold_until = now + cmd.duration_sec
            to_release = self._held_keys - target_hold
            to_press = target_hold - self._held_keys
            self._held_keys = set(target_hold)

        if pydirectinput is not None:
            for key in to_release:
                pydirectinput.keyUp(_map_key(key))
            for key in to_press:
                pydirectinput.keyDown(_map_key(key))
            for key in cmd.keys_tap:
                if key in ALLOWED_KEYS:
                    mapped = _map_key(key)
                    pydirectinput.keyDown(mapped)
                    time.sleep(0.05)
                    pydirectinput.keyUp(mapped)

            if cmd.mouse_click in ("left", "right"):
                pydirectinput.mouseDown(button=cmd.mouse_click)
                time.sleep(0.06)
                pydirectinput.mouseUp(button=cmd.mouse_click)

        if cmd.mouse_dx != 0 or cmd.mouse_dy != 0:
            self._mouse_thread = threading.Thread(
                target=self._smooth_mouse_worker,
                args=(cmd.mouse_dx, cmd.mouse_dy),
                daemon=True,
            )
            self._mouse_thread.start()

    def close(self) -> None:
        self._stop_event.set()
        self.release_all()
