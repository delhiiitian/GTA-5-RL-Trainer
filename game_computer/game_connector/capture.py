"""Low-latency screen capture tailored for GTA 5 (windowed/borderless or fullscreen)."""

from __future__ import annotations

import io
import time
from typing import Optional

import mss
from PIL import Image

try:
    import pygetwindow as gw
except ImportError:  # pragma: no cover - optional on non-Windows
    gw = None  # type: ignore[assignment]


class ScreenCapturer:
    """Captures the GTA 5 window (or primary monitor) as resized JPEG bytes."""

    def __init__(
        self,
        window_title: str = "Grand Theft Auto V",
        target_width: int = 1280,
        target_height: int = 720,
        jpeg_quality: int = 75,
        monitor_index: int = 1,
    ) -> None:
        self.window_title = window_title
        self.target_width = target_width
        self.target_height = target_height
        self.jpeg_quality = jpeg_quality
        self.monitor_index = monitor_index
        self._sct: Optional[mss.mss] = None
        self._last_window_check = 0.0
        self._cached_region: Optional[dict[str, int]] = None

    def _ensure_sct(self) -> mss.mss:
        if self._sct is None:
            self._sct = mss.mss()
        return self._sct

    def _find_region(self) -> dict[str, int]:
        """Locate the GTA 5 window bounds periodically, falling back to full monitor."""
        now = time.monotonic()
        if self._cached_region is not None and (now - self._last_window_check) < 2.0:
            return self._cached_region

        self._last_window_check = now
        sct = self._ensure_sct()
        monitors = sct.monitors
        fallback = monitors[self.monitor_index] if self.monitor_index < len(monitors) else monitors[1]

        if gw is not None and self.window_title:
            try:
                matches = gw.getWindowsWithTitle(self.window_title)
                for win in matches:
                    if win.width >= 320 and win.height >= 240 and not win.isMinimized:
                        # Clamp region within virtual desktop bounds to keep mss happy.
                        desktop = monitors[0]
                        left = max(desktop["left"], int(win.left))
                        top = max(desktop["top"], int(win.top))
                        right = min(desktop["left"] + desktop["width"], int(win.left + win.width))
                        bottom = min(desktop["top"] + desktop["height"], int(win.top + win.height))
                        if right - left >= 320 and bottom - top >= 240:
                            self._cached_region = {
                                "left": left,
                                "top": top,
                                "width": right - left,
                                "height": bottom - top,
                            }
                            return self._cached_region
            except Exception:
                pass

        self._cached_region = dict(fallback)
        return self._cached_region

    def grab_jpeg(self) -> tuple[float, int, int, bytes]:
        """Grab one frame and return (unix_timestamp, width, height, jpeg_bytes)."""
        sct = self._ensure_sct()
        region = self._find_region()
        raw = sct.grab(region)
        img = Image.frombytes("RGB", raw.size, raw.bgra, "raw", "BGRX")

        if img.size != (self.target_width, self.target_height):
            img = img.resize((self.target_width, self.target_height), Image.Resampling.BILINEAR)

        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=self.jpeg_quality, optimize=False)
        return time.time(), self.target_width, self.target_height, buf.getvalue()

    def close(self) -> None:
        if self._sct is not None:
            self._sct.close()
            self._sct = None
