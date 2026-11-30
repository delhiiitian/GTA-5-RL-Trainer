"""Auto server discovery + save-and-reconnect when the Game PC / network drops."""

from __future__ import annotations

import socket
import threading
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from compute_brain import discovery
from compute_brain.multi_policy import train_multi
from compute_brain.remote_gtav_env import VEC_OBS_DIM, RemoteGTAVEnv
from shared.rl_protocol import (
    FRAME_HEIGHT,
    FRAME_WIDTH,
    RLObservation,
    pack_observation,
    tcp_recv_packet,
    tcp_send_packet,
)


class _FakeRLServer:
    """Answers every packet like the real bridge (valid observation reply)."""

    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(4)
        self.sock.settimeout(0.2)
        self.port = self.sock.getsockname()[1]
        self._stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except (socket.timeout, OSError):
                continue
            threading.Thread(target=self._serve, args=(conn,), daemon=True).start()

    def _serve(self, conn: socket.socket) -> None:
        conn.settimeout(2.0)
        try:
            while not self._stop.is_set():
                tcp_recv_packet(conn)
                tcp_send_packet(conn, pack_observation(np.zeros((FRAME_HEIGHT, FRAME_WIDTH), np.uint8), 0.0))
        except (OSError, ValueError):
            pass
        finally:
            conn.close()

    def close(self) -> None:
        self._stop.set()
        self.sock.close()


def test_verify_scan_beacon_and_discover(tmp_path: Path) -> None:
    srv = _FakeRLServer()
    try:
        assert discovery.verify_server("127.0.0.1", srv.port) is True
        assert discovery.verify_server("127.0.0.1", 1, timeout=0.3) is False
        assert "127.0.0.1" in discovery.scan_subnets(srv.port, prefixes=["127.0.0"], timeout=0.3)

        # beacon: a UDP broadcast-style message from the "Game PC"
        bport = 55999

        def send_beacon() -> None:
            time.sleep(0.3)
            u = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            u.sendto((discovery.BEACON_MAGIC + ';{"service":"gta-rl","port":%d}' % srv.port).encode(), ("127.0.0.1", bport))
            u.close()

        threading.Thread(target=send_beacon, daemon=True).start()
        assert discovery.listen_for_beacon(3.0, beacon_port=bport) == ("127.0.0.1", srv.port)

        cache = tmp_path / ".last_game_host"
        host = discovery.discover_game_host(srv.port, cache_file=cache, beacon_wait=0.0, scan=True,
                                            verbose=False, prefixes=["127.0.0"])
        assert host == "127.0.0.1" and cache.read_text().strip() == "127.0.0.1"
        # second call is answered from the cache without beacon/scan
        assert discovery.discover_game_host(srv.port, cache_file=cache, beacon_wait=0.0, scan=False,
                                            verbose=False) == "127.0.0.1"
    finally:
        srv.close()


def test_resolve_game_host_modes(monkeypatch, tmp_path: Path) -> None:
    srv = _FakeRLServer()
    try:
        assert discovery.resolve_game_host("127.0.0.1", srv.port, cache_file=None) == "127.0.0.1"
        monkeypatch.setattr(discovery, "discover_game_host", lambda *a, **k: "127.0.0.1")
        assert discovery.resolve_game_host("auto", srv.port, cache_file=None) == "127.0.0.1"
        assert discovery.resolve_game_host("203.0.113.9", 1, cache_file=None) == "127.0.0.1"  # dead IP -> discover
        monkeypatch.setattr(discovery, "discover_game_host", lambda *a, **k: None)
        assert discovery.resolve_game_host("203.0.113.9", 1, cache_file=None) == "203.0.113.9"
    finally:
        srv.close()


def test_env_saves_waits_reconnects_and_follows_ip_change(monkeypatch) -> None:
    saved: list[int] = []
    env = RemoteGTAVEnv(host="10.0.0.5", port=5555, host_resolver=lambda: "10.0.0.7")
    env.on_connection_lost = lambda: saved.append(1)
    monkeypatch.setattr(time, "sleep", lambda s: None)

    calls = {"once": 0, "connect": 0}

    def fake_once(action):
        calls["once"] += 1
        if calls["once"] == 2:  # second RPC (first step after reset) hits a dead network
            raise ConnectionResetError("wifi off")
        return RLObservation(frame=np.zeros((FRAME_HEIGHT, FRAME_WIDTH), np.uint8), reward=0.0,
                             terminated=False, truncated=False, info={"raw": {"in_vehicle": True}})

    def fake_connect(connect_timeout=None):
        calls["connect"] += 1
        if calls["connect"] < 4:
            raise ConnectionRefusedError("server still down")
        env._tcp_sock = object()  # connected

    monkeypatch.setattr(env, "_rpc_once", fake_once)
    monkeypatch.setattr(env, "_connect", fake_connect)

    env.reset()
    obs, r, term, trunc, info = env.step(np.zeros(4, np.float32))
    assert info.get("connection_lost") is True and trunc is True and term is False and r == 0.0
    assert saved == [1] and env.connection_losses == 1
    assert env.host == "10.0.0.7"  # followed the Game PC to its new IP
    env._tcp_sock = None
    obs2, *_ = env.step(np.zeros(4, np.float32))  # normal operation resumes
    assert obs2["image"].shape == (4, FRAME_HEIGHT, FRAME_WIDTH)


def test_reconnect_timeout_raises(monkeypatch) -> None:
    import pytest

    env = RemoteGTAVEnv(host="10.0.0.5", reconnect_timeout_sec=0.05)
    monkeypatch.setattr(time, "sleep", lambda s: time.monotonic())
    monkeypatch.setattr(env, "_connect", lambda connect_timeout=None: (_ for _ in ()).throw(ConnectionRefusedError()))
    monkeypatch.setattr(env, "_rpc_once", lambda a: (_ for _ in ()).throw(ConnectionResetError()))
    real_sleep = time.sleep
    monkeypatch.setattr(time, "sleep", lambda s: real_sleep(0.03))
    with pytest.raises(ConnectionError):
        env.reset()


class _DropEnv(gym.Env):
    """Fake GTA whose connection drops once mid-training."""

    def __init__(self) -> None:
        self.observation_space = spaces.Dict({
            "image": spaces.Box(0, 255, (4, FRAME_HEIGHT, FRAME_WIDTH), np.uint8),
            "vec": spaces.Box(-2, 2, (VEC_OBS_DIM,), np.float32),
        })
        self.action_space = spaces.Box(-1.0, 1.0, (4,), np.float32)
        self.reward_scale = 1.0
        self.t = 0
        self.drops = 0
        self.on_connection_lost = None

    def _obs(self):
        return {"image": np.zeros((4, FRAME_HEIGHT, FRAME_WIDTH), np.uint8), "vec": np.zeros(VEC_OBS_DIM, np.float32)}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return self._obs(), {"raw": {"in_vehicle": True}}

    def step(self, action):
        self.t += 1
        if self.t == 15 and self.drops == 0:
            self.drops += 1
            if self.on_connection_lost:
                self.on_connection_lost()  # what the real env does before waiting for the server
            return self._obs(), 0.0, False, True, {"connection_lost": True}
        return self._obs(), 1.0, False, self.t % 40 == 0, {"raw": {"in_vehicle": True}}

    def release_controls(self):
        pass


def test_training_survives_connection_loss_and_saves_first(tmp_path: Path) -> None:
    env = _DropEnv()
    kw = dict(batch_size=4, device="cpu", buffer_size=64, gradient_steps=1, train_freq=1,
              learning_starts=8, save_every_steps=10_000, replay_every_steps=10_000)
    train_multi(env, tmp_path, total_timesteps=30, **kw)
    assert env.drops == 1 and env.on_connection_lost is not None
    assert (tmp_path / "gtav_sac_driving_latest.zip").exists()  # the fake env never leaves the car
    assert (tmp_path / "replay_driving" / "meta.json").exists()  # replay buffer is saved on disconnect too
    import csv

    with (tmp_path / "gtav_sac_split_metrics.csv").open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    assert len(rows) == 29  # the interrupted step is skipped, everything else logged


class _SilentServer(_FakeRLServer):
    """Accepts TCP but never answers: like a Game PC server stuck on an old / dead connection."""

    def _serve(self, conn: socket.socket) -> None:
        time.sleep(5.0)
        conn.close()


def test_server_that_accepts_but_never_answers_is_reported_fast() -> None:
    import pytest

    srv = _SilentServer()
    try:
        env = RemoteGTAVEnv(host="127.0.0.1", port=srv.port, handshake_timeout_sec=0.6, reconnect_timeout_sec=1.0)
        t = time.time()
        with pytest.raises(ConnectionError) as ei:
            env._connect()
        assert time.time() - t < 3.0
        assert "run_rl_server.bat" in str(ei.value) and env._tcp_sock is None
    finally:
        srv.close()


def test_working_server_passes_the_handshake() -> None:
    srv = _FakeRLServer()
    try:
        env = RemoteGTAVEnv(host="127.0.0.1", port=srv.port, handshake_timeout_sec=2.0)
        env._connect()
        assert env._tcp_sock is not None
        env._drop_connection()
    finally:
        srv.close()
