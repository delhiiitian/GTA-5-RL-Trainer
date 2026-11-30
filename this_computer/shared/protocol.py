"""Binary frame/audio framing and sanitized control schemas."""

from __future__ import annotations

import struct
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

# Strict gameplay-only whitelist so an AI hallucination can never press Alt+F4, Win, etc.
ALLOWED_KEYS: frozenset[str] = frozenset(
    {
        "w",
        "a",
        "s",
        "d",
        "shift",
        "ctrl",
        "space",
        "e",
        "f",
        "r",
        "q",
        "c",
        "v",
        "g",
        "x",
        "z",
        "tab",
        "caps",
        "1",
        "2",
        "3",
        "4",
        "5",
        "up",
        "down",
        "left",
        "right",
    }
)

FRAME_HEADER_FMT = "!dII"
FRAME_HEADER_SIZE = struct.calcsize(FRAME_HEADER_FMT)

AUDIO_HEADER_FMT = "!dII"
AUDIO_HEADER_SIZE = struct.calcsize(AUDIO_HEADER_FMT)


def pack_frame(timestamp: float, width: int, height: int, jpeg_bytes: bytes) -> bytes:
    """Pack a timestamped JPEG frame into a single binary WebSocket payload."""
    return struct.pack(FRAME_HEADER_FMT, timestamp, width, height) + jpeg_bytes


def unpack_frame(payload: bytes) -> tuple[float, int, int, bytes]:
    """Unpack a binary WebSocket frame into (timestamp, width, height, jpeg_bytes)."""
    if len(payload) < FRAME_HEADER_SIZE:
        raise ValueError(f"Frame payload too short: {len(payload)} bytes")
    ts, width, height = struct.unpack(FRAME_HEADER_FMT, payload[:FRAME_HEADER_SIZE])
    return ts, width, height, payload[FRAME_HEADER_SIZE:]


def pack_audio(timestamp: float, sample_rate: int, channels: int, pcm_bytes: bytes) -> bytes:
    """Pack a timestamped int16 PCM audio chunk."""
    return struct.pack(AUDIO_HEADER_FMT, timestamp, sample_rate, channels) + pcm_bytes


def unpack_audio(payload: bytes) -> tuple[float, int, int, bytes]:
    """Unpack a binary PCM audio chunk into (timestamp, sample_rate, channels, pcm_bytes)."""
    if len(payload) < AUDIO_HEADER_SIZE:
        raise ValueError(f"Audio payload too short: {len(payload)} bytes")
    ts, sample_rate, channels = struct.unpack(AUDIO_HEADER_FMT, payload[:AUDIO_HEADER_SIZE])
    return ts, sample_rate, channels, payload[AUDIO_HEADER_SIZE:]


def sanitize_keys(keys: list[str]) -> list[str]:
    """Normalize and filter key names against ALLOWED_KEYS, preserving order."""
    seen: set[str] = set()
    cleaned: list[str] = []
    for raw in keys:
        key = raw.strip().lower()
        if key in ALLOWED_KEYS and key not in seen:
            seen.add(key)
            cleaned.append(key)
    return cleaned


class ControlCommand(BaseModel):
    """Action packet sent from Compute Laptop to Game Laptop."""

    seq: int = 0
    keys_hold: list[str] = Field(default_factory=list)
    keys_tap: list[str] = Field(default_factory=list)
    mouse_dx: int = Field(default=0, ge=-1500, le=1500)
    mouse_dy: int = Field(default=0, ge=-500, le=500)
    mouse_click: Optional[Literal["left", "right"]] = None
    duration_sec: float = Field(default=1.0, ge=0.1, le=3.5)
    release_all: bool = False

    @field_validator("keys_hold", "keys_tap", mode="before")
    @classmethod
    def _filter_keys(cls, value: object) -> list[str]:
        if not isinstance(value, list):
            return []
        return sanitize_keys([str(item) for item in value])
