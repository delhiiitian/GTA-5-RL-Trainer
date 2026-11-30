"""Binary lockstep RL bridge protocol shared between System A (GTA V) and System B (Trainer)."""

from __future__ import annotations

import json
import socket
import struct
from dataclasses import dataclass
from typing import Any, Literal, Optional

import numpy as np

FRAME_HEIGHT = 84
FRAME_WIDTH = 160
DEFAULT_RL_PORT = 5555
DEFAULT_TELEMETRY_PORT = 5556

# Action packet v1 (legacy, 13 B): float32 steering, float32 throttle_brake, float32 handbrake, uint8 flags
ACTION_FMT_V1 = "!fffB"
ACTION_SIZE_V1 = struct.calcsize(ACTION_FMT_V1)
# Action packet v2 (19 B): v1 + float32 fire [-1, 1], uint8 set_wanted (255 = none, else 0..5), uint8 task id
ACTION_FMT_V2 = "!fffBfBB"
ACTION_SIZE_V2 = struct.calcsize(ACTION_FMT_V2)
# Action packet v3 (23 B): v2 + float32 hold_sec (how long the server keeps this action pressed; 0 = one tick)
ACTION_FMT_V3 = "!fffBfBBf"
ACTION_SIZE_V3 = struct.calcsize(ACTION_FMT_V3)
# Action packet v4 (28 B): v3 + uint16 frame height, uint16 frame width, uint8 channels (1 grey / 3 RGB): the picture the trainer wants
# (0, 0, 0 = no request; sent as v3). The Game PC switches its screen capture to it, so the picture mode is set in ONE place (.env).
ACTION_FMT = "!fffBfBBfHHB"
ACTION_SIZE = struct.calcsize(ACTION_FMT)

NO_WANTED_REQUEST = 255
TASK_FREE, TASK_DRIVE, TASK_FOOT, TASK_EVADE = 0, 1, 2, 3

FLAG_RESET = 0x01
FLAG_RELEASE_ALL = 0x02
FLAG_ABANDON = 0x04
FLAG_JUMP = 0x08
FLAG_EXIT_VEHICLE = 0x10  # one-shot: leave the current vehicle (used when switching to the on-foot task)
FLAG_NO_AUTO_ENTER = 0x20  # disable the server's auto-F boarding assist this step (on-foot task)

# Observation packet header:
# float32 reward, uint8 terminated, uint8 truncated, uint16 height, uint16 width, uint32 telemetry_len
OBS_HEADER_FMT = "!fBBHHI"
OBS_HEADER_SIZE = struct.calcsize(OBS_HEADER_FMT)

# 4-byte unsigned message length prefix for raw TCP lockstep framing
TCP_LEN_FMT = "!I"
TCP_LEN_SIZE = struct.calcsize(TCP_LEN_FMT)

TransportKind = Literal["tcp", "zmq"]


@dataclass(slots=True)
class RLAction:
    """Normalized 3-axis driving action sent from System B to System A."""

    steering: float = 0.0
    throttle_brake: float = 0.0
    handbrake: float = -1.0  # > 0.5 activates Space handbrake when moving fast
    reset: bool = False
    release_all: bool = False
    abandon: bool = False
    jump: bool = False
    fire: float = -1.0  # > 0.5 -> auto-aimed shot at the best target (on foot only)
    set_wanted: int = -1  # >= 0 -> ask the in-game script to set this wanted level (training injector)
    task: int = TASK_FREE  # active task id (drives server-side assists)
    exit_vehicle: bool = False
    no_auto_enter: bool = False
    hold_sec: float = 0.0  # keep the keys down this long (interrupts can end it early); 0 = a single tick
    frame_req: tuple = (0, 0, 0)  # (height, width, channels) of the picture wanted from the Game PC; zeros = no request


@dataclass(slots=True)
class RLObservation:
    """Single step observation and scalar telemetry reply from System A to System B."""

    frame: np.ndarray  # (H, W) uint8 grayscale or (H, W, 3) uint8 RGB
    reward: float
    terminated: bool
    truncated: bool
    info: dict[str, Any]


HOLD_MIN_SEC = 0.1
HOLD_MAX_SEC = 4.0  # the agent's "hold" output covers 0.1 .. 4 s on a log scale; activities can cap it lower


def hold_from_output(out: float, cap_sec: float = HOLD_MAX_SEC) -> float:
    """Agent output in [-1, 1] -> seconds the action stays pressed (log scale, capped per activity)."""
    f = (max(-1.0, min(1.0, float(out))) + 1.0) / 2.0
    sec = HOLD_MIN_SEC * (HOLD_MAX_SEC / HOLD_MIN_SEC) ** f
    return float(max(HOLD_MIN_SEC, min(sec, cap_sec, HOLD_MAX_SEC)))


def output_from_hold(sec: float) -> float:
    """Inverse of hold_from_output (used to describe what the human did as an agent action)."""
    import math

    sec = max(HOLD_MIN_SEC, min(float(sec), HOLD_MAX_SEC))
    f = math.log(sec / HOLD_MIN_SEC) / math.log(HOLD_MAX_SEC / HOLD_MIN_SEC)
    return float(2.0 * f - 1.0)


def clamp_float(value: float, low: float = -1.0, high: float = 1.0) -> float:
    """Clamp scalar value to [low, high]."""
    return float(max(low, min(high, value)))


def pack_action(action: RLAction) -> bytes:
    """Encode an RLAction into 23 (v3) or, when a picture format is requested, 28 (v4) compact binary bytes."""
    flags = 0
    if action.reset:
        flags |= FLAG_RESET
    if action.release_all:
        flags |= FLAG_RELEASE_ALL
    if action.abandon:
        flags |= FLAG_ABANDON
    if action.jump:
        flags |= FLAG_JUMP
    if action.exit_vehicle:
        flags |= FLAG_EXIT_VEHICLE
    if action.no_auto_enter:
        flags |= FLAG_NO_AUTO_ENTER
    steer = clamp_float(action.steering)
    throttle = clamp_float(action.throttle_brake)
    hb = clamp_float(action.handbrake)
    fire = clamp_float(action.fire)
    wanted = NO_WANTED_REQUEST if action.set_wanted < 0 else max(0, min(5, int(action.set_wanted)))
    task = max(0, min(254, int(action.task)))
    hold = max(0.0, min(30.0, float(action.hold_sec)))
    fh, fw, fc = (int(x) for x in (tuple(action.frame_req) + (0, 0, 0))[:3])
    if fh <= 0 or fw <= 0:
        return struct.pack(ACTION_FMT_V3, steer, throttle, hb, flags, fire, wanted, task, hold)
    return struct.pack(ACTION_FMT, steer, throttle, hb, flags, fire, wanted, task, hold, min(fh, 65535), min(fw, 65535), 3 if fc == 3 else 1)


def unpack_action(payload: bytes) -> RLAction:
    """Decode a v4 (28 B), v3 (23 B), v2 (19 B), v1 (13 B) or legacy (9 B) binary RLAction packet."""
    fire, wanted, task, hold = -1.0, NO_WANTED_REQUEST, TASK_FREE, 0.0
    frame_req = (0, 0, 0)
    if len(payload) == 9:
        steer, throttle, flags = struct.unpack("!ffB", payload)
        hb = -1.0
    elif len(payload) == ACTION_SIZE_V1:
        steer, throttle, hb, flags = struct.unpack(ACTION_FMT_V1, payload)
    elif len(payload) == ACTION_SIZE_V2:
        steer, throttle, hb, flags, fire, wanted, task = struct.unpack(ACTION_FMT_V2, payload)
    elif len(payload) == ACTION_SIZE_V3:
        steer, throttle, hb, flags, fire, wanted, task, hold = struct.unpack(ACTION_FMT_V3, payload)
    elif len(payload) == ACTION_SIZE:
        steer, throttle, hb, flags, fire, wanted, task, hold, fh, fw, fc = struct.unpack(ACTION_FMT, payload)
        frame_req = (int(fh), int(fw), int(fc))
    else:
        raise ValueError(f"Expected {ACTION_SIZE} action bytes, got {len(payload)}")
    return RLAction(
        steering=clamp_float(steer),
        throttle_brake=clamp_float(throttle),
        handbrake=clamp_float(hb),
        reset=bool(flags & FLAG_RESET),
        release_all=bool(flags & FLAG_RELEASE_ALL),
        abandon=bool(flags & FLAG_ABANDON),
        jump=bool(flags & FLAG_JUMP),
        fire=clamp_float(fire),
        set_wanted=-1 if wanted == NO_WANTED_REQUEST else int(wanted),
        task=int(task),
        exit_vehicle=bool(flags & FLAG_EXIT_VEHICLE),
        no_auto_enter=bool(flags & FLAG_NO_AUTO_ENTER),
        hold_sec=max(0.0, min(30.0, float(hold))),
        frame_req=frame_req,
    )


def pack_observation(
    frame: np.ndarray,
    reward: float,
    terminated: bool = False,
    truncated: bool = False,
    info: Optional[dict[str, Any]] = None,
) -> bytes:
    """Encode a uint8 frame ((H, W) grey or (H, W, 3) RGB) + reward/done + optional telemetry info.

    The channel count travels in the high nibble of the `terminated` byte (0 = 1 channel, so old servers / clients still work)."""
    arr = np.asarray(frame, dtype=np.uint8)
    if arr.ndim == 2:
        channels = 1
    elif arr.ndim == 3 and arr.shape[2] in (1, 3):
        channels = int(arr.shape[2])
        if channels == 1:
            arr = arr[:, :, 0]
    else:
        raise ValueError(f"Expected a (H, W) grey or (H, W, 3) RGB frame, got shape {arr.shape}")
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape[:2]
    telemetry_bytes = json.dumps(info or {}, separators=(",", ":")).encode("utf-8")
    header = struct.pack(
        OBS_HEADER_FMT,
        float(reward),
        (1 if terminated else 0) | ((channels - 1) << 4),
        1 if truncated else 0,
        h,
        w,
        len(telemetry_bytes),
    )
    return header + arr.tobytes() + telemetry_bytes


def unpack_observation(payload: bytes) -> RLObservation:
    """Decode an observation reply packet back into RLObservation."""
    if len(payload) < OBS_HEADER_SIZE:
        raise ValueError(f"Observation payload too short: {len(payload)} bytes")
    reward, term_u8, trunc_u8, h, w, telem_len = struct.unpack(
        OBS_HEADER_FMT, payload[:OBS_HEADER_SIZE]
    )
    channels = ((term_u8 >> 4) & 0x0F) + 1
    term_u8 &= 0x01
    frame_len = h * w * channels
    expected_len = OBS_HEADER_SIZE + frame_len + telem_len
    if len(payload) != expected_len:
        raise ValueError(f"Expected {expected_len} observation bytes, got {len(payload)}")

    frame_start = OBS_HEADER_SIZE
    frame_end = frame_start + frame_len
    shape = (h, w) if channels == 1 else (h, w, channels)
    frame = np.frombuffer(payload, dtype=np.uint8, count=frame_len, offset=frame_start).reshape(shape).copy()

    info: dict[str, Any] = {}
    if telem_len > 0:
        info = json.loads(payload[frame_end : frame_end + telem_len].decode("utf-8"))

    return RLObservation(
        frame=frame,
        reward=float(reward),
        terminated=bool(term_u8),
        truncated=bool(trunc_u8),
        info=info,
    )


def _recv_exact(sock: socket.socket, nbytes: int) -> bytes:
    """Read exactly nbytes from a blocking TCP socket or raise ConnectionError."""
    chunks = bytearray()
    while len(chunks) < nbytes:
        chunk = sock.recv(nbytes - len(chunks))
        if not chunk:
            raise ConnectionError("Peer closed TCP socket")
        chunks.extend(chunk)
    return bytes(chunks)


def tcp_send_packet(sock: socket.socket, payload: bytes) -> None:
    """Send one length-prefixed packet over TCP."""
    sock.sendall(struct.pack(TCP_LEN_FMT, len(payload)) + payload)


def tcp_recv_packet(sock: socket.socket) -> bytes:
    """Receive one length-prefixed packet over TCP."""
    (length,) = struct.unpack(TCP_LEN_FMT, _recv_exact(sock, TCP_LEN_SIZE))
    if length > 16 * 1024 * 1024:
        raise ValueError(f"Refusing oversized packet: {length} bytes")
    return _recv_exact(sock, length)


def configure_tcp_socket(sock: socket.socket, timeout_sec: Optional[float] = None) -> None:
    """Disable Nagle's algorithm and set optional timeout for low-latency lockstep RPC."""
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except OSError:
        pass
    if timeout_sec is not None:
        sock.settimeout(timeout_sec)


def zmq_available() -> bool:
    """Return True if pyzmq is importable in the active Python environment."""
    try:
        import zmq  # noqa: F401
        return True
    except ImportError:
        return False
