"""Natural offline neural TTS speaker using Kokoro-82M ONNX + sounddevice."""

from __future__ import annotations

import logging
import queue
import re
import threading
from collections import deque
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def _clean_for_speech(text: str) -> str:
    """Strip markdown, brackets, and emojis so neural TTS reads naturally."""
    text = re.sub(r"\[[^\]]*\]|\*+", "", text)
    text = re.sub(r"[^\w\s.,!?'\-:;\"()]", " ", text)
    return " ".join(text.split()).strip()


def is_similar_speech(candidate: str, recent_lines: list[str] | deque[str], threshold: float = 0.58) -> bool:
    """Return True if candidate is identical or shares high word overlap with recent lines."""
    norm = " ".join(re.findall(r"[a-z0-9']+", candidate.lower()))
    if not norm:
        return False
    cand_words = set(norm.split())
    for old in recent_lines:
        old_norm = " ".join(re.findall(r"[a-z0-9']+", old.lower()))
        if not old_norm:
            continue
        if norm == old_norm or (len(norm) > 12 and (norm in old_norm or old_norm in norm)):
            return True
        old_words = set(old_norm.split())
        if cand_words and old_words:
            jaccard = len(cand_words & old_words) / len(cand_words | old_words)
            if jaccard >= threshold:
                return True
    return False


def resolve_output_device(device_hint: Optional[str]) -> Optional[int]:
    """Find a sounddevice output index matching a substring (e.g., 'CABLE Input')."""
    if not device_hint:
        return None
    import sounddevice as sd

    hint = device_hint.lower()
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_output_channels"] > 0 and hint in dev["name"].lower():
            return idx
    logger.warning("Audio output device matching %r not found; using default device.", device_hint)
    return None


class NaturalSpeaker:
    """Non-blocking TTS queue that drops stale lines so commentary stays synced with gameplay."""

    def __init__(
        self,
        backend: str = "kokoro_onnx",
        model_path: str = "models/kokoro-v1.0.onnx",
        voices_path: str = "models/voices-v1.0.bin",
        voice: str = "am_michael",
        speed: float = 1.06,
        output_device: Optional[str] = None,
    ) -> None:
        self.backend = backend
        self.model_path = model_path
        self.voices_path = voices_path
        self.voice = voice
        self.speed = speed
        self.output_device_hint = output_device
        self.muted = False
        self._queue: queue.Queue[str] = queue.Queue(maxsize=2)
        self._recent_lines: deque[str] = deque(maxlen=12)
        self._stop_event = threading.Event()
        self._kokoro = None
        self._device_idx: Optional[int] = None
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _init_backend(self) -> None:
        if self.backend == "none":
            return
        if self.backend == "kokoro_onnx":
            model_file = Path(self.model_path)
            voices_file = Path(self.voices_path)
            if not model_file.exists() or not voices_file.exists():
                logger.warning(
                    "Kokoro model files not found (%s, %s). Run `python scripts/download_kokoro.py` for natural voice!",
                    model_file,
                    voices_file,
                )
                return
            try:
                from kokoro_onnx import Kokoro

                self._kokoro = Kokoro(str(model_file), str(voices_file))
                self._device_idx = resolve_output_device(self.output_device_hint)
                logger.info("Natural Kokoro-82M TTS ready (voice=%s, device=%s)", self.voice, self._device_idx or "default")
            except Exception as exc:
                logger.warning("Failed to initialize Kokoro TTS: %s", exc)

    def speak(self, text: str) -> bool:
        """Queue a non-repetitive line for playback, dropping older unplayed lines."""
        if self.muted or self.backend == "none":
            return False
        cleaned = _clean_for_speech(text)
        if not cleaned or is_similar_speech(cleaned, self._recent_lines, threshold=0.60):
            return False
        self._recent_lines.append(cleaned)
        while self._queue.full():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put_nowait(cleaned)
        return True

    def _worker(self) -> None:
        self._init_backend()
        while not self._stop_event.is_set():
            try:
                line = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            if self.muted:
                continue
            try:
                if self._kokoro is not None:
                    import sounddevice as sd

                    samples, sr = self._kokoro.create(line, voice=self.voice, speed=self.speed, lang="en-us")
                    sd.play(samples, sr, device=self._device_idx, blocking=True)
                elif self.backend == "pyttsx3":
                    import pyttsx3

                    engine = pyttsx3.init()
                    engine.say(line)
                    engine.runAndWait()
            except Exception as exc:
                logger.warning("TTS playback error: %s", exc)

    def close(self) -> None:
        self._stop_event.set()
