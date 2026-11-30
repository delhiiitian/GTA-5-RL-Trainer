"""Optional WASAPI loopback audio capture so OBS on the Compute Laptop gets GTA 5 sound."""

from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    import pyaudiowpatch as pyaudio
except ImportError:  # pragma: no cover - optional dependency
    pyaudio = None  # type: ignore[assignment]


class LoopbackAudioCapturer:
    """Captures Windows playback loopback audio as 48kHz stereo int16 PCM chunks."""

    def __init__(self, chunk_ms: int = 40) -> None:
        self.chunk_ms = chunk_ms
        self.sample_rate: int = 48000
        self.channels: int = 2
        self._queue: queue.Queue[tuple[float, int, int, bytes]] = queue.Queue(maxsize=25)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.available: bool = False

    def start(self) -> bool:
        """Start capturing default loopback audio; returns False if unavailable."""
        if pyaudio is None:
            logger.info("PyAudioWPatch not installed; game audio streaming disabled.")
            return False

        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        # Give the capture thread a brief moment to open the loopback device.
        time.sleep(0.25)
        return self.available

    def _run(self) -> None:
        pa = None
        stream = None
        try:
            pa = pyaudio.PyAudio()
            wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_speakers = pa.get_device_info_by_index(wasapi_info["defaultOutputDevice"])
            if not default_speakers["isLoopbackDevice"]:
                loopback = None
                for dev in pa.get_loopback_device_info_generator():
                    if default_speakers["name"] in dev["name"]:
                        loopback = dev
                        break
                if loopback is None:
                    logger.warning("No WASAPI loopback device found; audio stream disabled.")
                    return
                default_speakers = loopback

            self.sample_rate = int(default_speakers["defaultSampleRate"])
            self.channels = min(2, int(default_speakers["maxInputChannels"]))
            frames_per_buffer = max(256, int(self.sample_rate * (self.chunk_ms / 1000.0)))

            def callback(in_data: bytes, _frame_count: int, _time_info: dict, _status: int):
                pcm = np.frombuffer(in_data, dtype=np.int16)
                if int(default_speakers["maxInputChannels"]) > self.channels:
                    pcm = pcm.reshape(-1, int(default_speakers["maxInputChannels"]))[:, : self.channels].reshape(-1)
                raw = pcm.tobytes()
                if self._queue.full():
                    try:
                        self._queue.get_nowait()
                    except queue.Empty:
                        pass
                self._queue.put_nowait((time.time(), self.sample_rate, self.channels, raw))
                return (None, pyaudio.paContinue)

            stream = pa.open(
                format=pyaudio.paInt16,
                channels=int(default_speakers["maxInputChannels"]),
                rate=self.sample_rate,
                frames_per_buffer=frames_per_buffer,
                input=True,
                input_device_index=default_speakers["index"],
                stream_callback=callback,
            )
            self.available = True
            stream.start_stream()
            logger.info(
                "WASAPI loopback audio active: %s (%d Hz, %d ch)",
                default_speakers["name"],
                self.sample_rate,
                self.channels,
            )
            while not self._stop_event.is_set() and stream.is_active():
                time.sleep(0.1)
        except Exception as exc:
            logger.warning("Loopback audio capture failed: %s", exc)
        finally:
            self.available = False
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            if pa is not None:
                try:
                    pa.terminate()
                except Exception:
                    pass

    def get_chunk(self, timeout: float = 0.2) -> Optional[tuple[float, int, int, bytes]]:
        try:
            return self._queue.get(timeout=timeout)
        except queue.Empty:
            return None

    def close(self) -> None:
        self._stop_event.set()
