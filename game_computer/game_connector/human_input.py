"""Human demonstration mode for the Game PC server.

Press the toggle key (default F11; GTA V binds nothing to it) in the game: the server stops sending the agent's inputs, you play with the real
keyboard and mouse, and every step the server reports what you did as an action vector in the same format the agent
uses ([steer, throttle, handbrake-or-pitch, fire, exit]). The trainer stores those steps in the replay buffer (and
runs a behaviour-cloning loss on them), so the agent learns which inputs earned points. Press the key again to give
control back to the agent.

Inputs are read without hooks into the game: GetAsyncKeyState for keys / mouse buttons and the Windows Raw Input
API (a hidden message-only window) for the relative mouse movement. Everything is optional: if anything fails the
mode simply reports 'unavailable' and the server runs as before.
"""

from __future__ import annotations

import ctypes
import logging
import threading
import time
from typing import Any, Optional

logger = logging.getLogger("rl_server.human")

VK = {
    "w": 0x57, "a": 0x41, "s": 0x53, "d": 0x44, "f": 0x46, "h": 0x48, "space": 0x20,
    "shift": 0x10, "up": 0x26, "down": 0x28, "left": 0x25, "right": 0x27, "lmb": 0x01, "rmb": 0x02,
}
# Extra names accepted for the takeover key (never added to the recorded game keys): f1..f12, numpad, navigation keys.
EXTRA_VK = {
    **{f"f{i}": 0x70 + i - 1 for i in range(1, 13)},
    **{f"num{i}": 0x60 + i for i in range(10)},
    "scrolllock": 0x91, "pause": 0x13, "home": 0x24, "end": 0x23, "delete": 0x2E, "insert": 0x2D,
    "pageup": 0x21, "pagedown": 0x22, "numadd": 0x6B, "numsub": 0x6D, "nummul": 0x6A, "numdiv": 0x6F,
}


def _vk_for(name: str) -> int:
    name = (name or "f11").strip().lower()
    if name in EXTRA_VK:
        return EXTRA_VK[name]
    if name in VK:
        return VK[name]
    if len(name) == 1:
        return ord(name.upper())
    raise ValueError(f"unsupported demo key {name!r}")


class _RawMouse:
    """Accumulates relative mouse movement from WM_INPUT (works while the game has focus and hides the cursor)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._dx = 0
        self._dy = 0
        self.ok = False
        self._thread: Optional[threading.Thread] = None
        if hasattr(ctypes, "windll"):
            ready = threading.Event()
            self._thread = threading.Thread(target=self._run, args=(ready,), daemon=True, name="raw-mouse")
            self._thread.start()
            ready.wait(2.0)

    def peek(self) -> tuple[int, int]:
        with self._lock:
            return self._dx, self._dy

    def take(self) -> tuple[int, int]:
        with self._lock:
            dx, dy, self._dx, self._dy = self._dx, self._dy, 0, 0
        return dx, dy

    def _run(self, ready: threading.Event) -> None:
        try:
            from ctypes import wintypes as wt

            user32 = ctypes.windll.user32
            kernel32 = ctypes.windll.kernel32
            LRESULT = ctypes.c_ssize_t
            WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)

            class WNDCLASSW(ctypes.Structure):
                _fields_ = [
                    ("style", wt.UINT), ("lpfnWndProc", WNDPROC), ("cbClsExtra", ctypes.c_int),
                    ("cbWndExtra", ctypes.c_int), ("hInstance", wt.HINSTANCE), ("hIcon", wt.HANDLE),
                    ("hCursor", wt.HANDLE), ("hbrBackground", wt.HANDLE), ("lpszMenuName", wt.LPCWSTR),
                    ("lpszClassName", wt.LPCWSTR),
                ]

            class RAWINPUTDEVICE(ctypes.Structure):
                _fields_ = [("usUsagePage", wt.USHORT), ("usUsage", wt.USHORT), ("dwFlags", wt.DWORD), ("hwndTarget", wt.HWND)]

            class RAWINPUTHEADER(ctypes.Structure):
                _fields_ = [("dwType", wt.DWORD), ("dwSize", wt.DWORD), ("hDevice", wt.HANDLE), ("wParam", wt.WPARAM)]

            class RAWMOUSE(ctypes.Structure):
                _fields_ = [
                    ("usFlags", wt.USHORT), ("ulButtons", wt.ULONG), ("ulRawButtons", wt.ULONG),
                    ("lLastX", wt.LONG), ("lLastY", wt.LONG), ("ulExtraInformation", wt.ULONG),
                ]

            user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
            user32.DefWindowProcW.restype = LRESULT
            user32.GetRawInputData.argtypes = [wt.HANDLE, wt.UINT, ctypes.c_void_p, ctypes.POINTER(wt.UINT), wt.UINT]
            user32.GetRawInputData.restype = wt.UINT
            user32.CreateWindowExW.restype = wt.HWND
            user32.CreateWindowExW.argtypes = [wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, ctypes.c_int, ctypes.c_int,
                                               ctypes.c_int, ctypes.c_int, wt.HWND, wt.HANDLE, wt.HINSTANCE, wt.LPVOID]
            hdr_size = ctypes.sizeof(RAWINPUTHEADER)

            def wndproc(hwnd, msg, wparam, lparam):  # noqa: ANN001
                if msg == 0x00FF:  # WM_INPUT
                    try:
                        size = wt.UINT(0)
                        user32.GetRawInputData(lparam, 0x10000003, None, ctypes.byref(size), hdr_size)
                        if 0 < size.value <= 512:
                            buf = ctypes.create_string_buffer(size.value)
                            if user32.GetRawInputData(lparam, 0x10000003, buf, ctypes.byref(size), hdr_size) == size.value:
                                head = RAWINPUTHEADER.from_buffer_copy(buf, 0)
                                if head.dwType == 0:  # RIM_TYPEMOUSE
                                    m = RAWMOUSE.from_buffer_copy(buf, hdr_size)
                                    if not (m.usFlags & 0x01):  # relative movement only
                                        with self._lock:
                                            self._dx += int(m.lLastX)
                                            self._dy += int(m.lLastY)
                    except Exception:
                        pass
                    return 0
                return user32.DefWindowProcW(hwnd, msg, wparam, lparam)

            self._wndproc = WNDPROC(wndproc)  # keep a reference
            hinst = kernel32.GetModuleHandleW(None)
            wc = WNDCLASSW()
            wc.lpfnWndProc = self._wndproc
            wc.hInstance = hinst
            wc.lpszClassName = "RLRawMouseSink"
            user32.RegisterClassW(ctypes.byref(wc))
            hwnd = user32.CreateWindowExW(0, "RLRawMouseSink", "rl", 0, 0, 0, 0, 0, wt.HWND(-3), None, hinst, None)
            if not hwnd:
                ready.set()
                return
            dev = RAWINPUTDEVICE(0x01, 0x02, 0x00000100, hwnd)  # generic desktop / mouse, RIDEV_INPUTSINK
            if not user32.RegisterRawInputDevices(ctypes.byref(dev), 1, ctypes.sizeof(dev)):
                ready.set()
                return
            self.ok = True
            ready.set()
            msg = wt.MSG()
            while user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        except Exception as exc:  # pragma: no cover - platform specific
            logger.warning("Raw mouse input unavailable (%s): mouse movement will not be recorded", exc)
            ready.set()


class HumanRecorder:
    """Toggle with a key; while active, read the player's own inputs and describe them as an RL action vector."""

    def __init__(self, toggle_key: str = "f11", poll_hz: float = 100.0, yaw_counts_full: float = 98.0, menu: Any = None) -> None:
        self.menu = menu  # ActivityMenu (optional)
        self.available = hasattr(ctypes, "windll")
        self.toggle_vk = _vk_for(toggle_key)
        self.toggle_name = toggle_key.upper()
        self.active = False
        self.yaw_counts_full = max(10.0, float(yaw_counts_full))  # mouse counts per step that mean 'steer = 1'
        self._latched: set[str] = set()
        self._lock = threading.Lock()
        self._last_toggle = 0.0
        self._poll_dt = 1.0 / max(10.0, poll_hz)
        self._mouse: Optional[_RawMouse] = None
        self.steps = 0
        self._win_dx = 0
        self._last_peek = 0
        self._attack_edges = 0
        self._prev_lmb = False
        if self.available:
            self._mouse = _RawMouse()
            threading.Thread(target=self._poll, daemon=True, name="human-poll").start()

    @staticmethod
    def _down(vk: int) -> bool:
        return bool(ctypes.windll.user32.GetAsyncKeyState(vk) & 0x8000)

    def _poll(self) -> None:
        prev_toggle = False
        while True:
            try:
                t = self._down(self.toggle_vk)
                if t and not prev_toggle and (time.monotonic() - self._last_toggle) > 0.4:
                    self._last_toggle = time.monotonic()
                    self.set_active(not self.active)
                prev_toggle = t
                if self.menu is not None:
                    self.menu.poll(self._down)
                    self.menu.refresh()
                if self.active:
                    lmb = self._down(VK["lmb"])
                    if lmb and not self._prev_lmb:
                        self._attack_edges += 1  # one press of the attack button = one swing / shot attempt
                    self._prev_lmb = lmb
                    with self._lock:
                        for name, vk in VK.items():
                            if vk != self.toggle_vk and self._down(vk):
                                self._latched.add(name)
            except Exception:
                pass
            time.sleep(self._poll_dt)

    def set_active(self, on: bool) -> None:
        self.active = bool(on)
        with self._lock:
            self._latched.clear()
        if self._mouse is not None:
            self._mouse.take()
        print(f"[DEMO] human control {'ON  - you play now, the agent watches and learns' if on else 'OFF - the agent plays again'}",
              flush=True)
        if self.menu is not None:
            self.menu.status = "human" if on else "agent"
            if on:
                self.menu.open()
            else:
                self.menu.close()

    def _take_keys(self) -> tuple[set[str], set[str]]:
        """(keys seen during this step, keys still held right now)."""
        with self._lock:
            seen = set(self._latched)
            self._latched.clear()
        held = {n for n, vk in VK.items() if vk != self.toggle_vk and self._down(vk)}
        return seen | held, held

    # --- decision windows: one agent-style decision = until the human changes what they are doing ---
    def start_window(self) -> None:
        with self._lock:
            self._latched.clear()
        self._win_dx = 0
        if self._mouse is not None:
            self._mouse.take()
        self._last_peek = 0

    def take_attacks(self) -> int:
        """Attack-button presses since the last call (a punch / swing for bare hands and melee weapons)."""
        n, self._attack_edges = self._attack_edges, 0
        return n

    def window_signature(self) -> tuple:
        """What the human is doing right now (held keys + coarse mouse direction); a change ends the decision."""
        held = tuple(sorted(n for n, vk in VK.items() if vk != self.toggle_vk and self._down(vk)))
        dx = 0
        if self._mouse is not None:
            dx, _ = self._mouse.take()
            self._win_dx += dx
        bucket = 0 if abs(dx) < 6 else (1 if dx > 0 else -1)
        return held + (("mouse", bucket),)

    def read_action(self, in_vehicle: bool, cam_pitch: float = -8.0, elapsed: float = 0.1, tick_sec: float = 0.035) -> list[float]:
        """What the human did during the window as [steer, throttle, handbrake/pitch, fire, exit/jump, hold]."""
        from shared.rl_protocol import output_from_hold

        keys, held = self._take_keys()
        if self._mouse is not None:
            dx, _ = self._mouse.take()
            self._win_dx += dx
        ticks = max(1.0, float(elapsed) / max(tick_sec, 0.01))
        hold_out = output_from_hold(elapsed)
        self.steps += 1
        if in_vehicle:
            steer = (1.0 if ("d" in keys or "right" in keys) else 0.0) - (1.0 if ("a" in keys or "left" in keys) else 0.0)
            throttle = (1.0 if ("w" in keys or "up" in keys) else 0.0) - (1.0 if ("s" in keys or "down" in keys) else 0.0)
            return [steer, throttle, 1.0 if "space" in keys else -1.0, -1.0, 1.0 if "f" in keys else -1.0, hold_out]
        steer = max(-1.0, min(1.0, self._win_dx / (self.yaw_counts_full * ticks)))  # mouse right = turn right, like the agent's steer
        if "w" in keys:
            throttle = 1.0 if "shift" in keys else 0.25  # Shift+W sprints (> 0.35), plain W walks
        elif "s" in keys:
            throttle = -0.6
        else:
            throttle = 0.0
        pitch = max(-1.0, min(1.0, (float(cam_pitch) + 8.0) / 30.0))  # the camera pitch the human chose, as the agent's pitch output
        return [steer, throttle, pitch, 1.0 if "lmb" in keys else -1.0, 1.0 if "space" in keys else -1.0, hold_out]

    def status(self) -> dict[str, Any]:
        return {"available": self.available, "active": self.active, "mouse": bool(self._mouse and self._mouse.ok)}
