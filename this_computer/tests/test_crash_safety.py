"""Nothing may crash silently: game server, in-game script and trainer all recover on their own."""

from __future__ import annotations

import re
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
_GAME_DIR = ROOT / "game_computer"
if _GAME_DIR.exists() and str(_GAME_DIR) not in sys.path:
    sys.path.append(str(_GAME_DIR))

from game_connector.rl_server import RLBridgeServer, TelemetryListener
from shared.rl_protocol import (
    RLAction,
    configure_tcp_socket,
    pack_action,
    tcp_recv_packet,
    tcp_send_packet,
    unpack_observation,
)


class _Grab:
    def grab_gray(self):
        return np.zeros((84, 160), np.uint8)

    def close(self):
        pass


class _ExplodingActuator:
    def __init__(self) -> None:
        self.explode = True
        self.steps = 0

    def apply_step(self, *a, **k):
        self.steps += 1
        if self.explode:
            raise RuntimeError("keyboard backend exploded")

    def release_all(self):
        pass

    def bail_out_vehicle(self):
        pass

    def close(self):
        pass


class _NoCmd:
    def send(self, **k):
        pass

    def close(self):
        pass


def _server(act) -> tuple[RLBridgeServer, TelemetryListener]:
    tel = TelemetryListener(host="127.0.0.1", port=0)
    srv = RLBridgeServer(host="127.0.0.1", port=0, step_tick_sec=0.0, grabber=_Grab(), actuator=act,
                         telemetry=tel, commands=_NoCmd())
    return srv, tel


def test_a_failing_request_becomes_an_error_reply_not_a_crash() -> None:
    act = _ExplodingActuator()
    srv, tel = _server(act)
    try:
        obs = unpack_observation(srv._safe_process(pack_action(RLAction(throttle_brake=0.5))))
        assert "keyboard backend exploded" in obs.info["server_error"] and obs.terminated is False
        act.explode = False
        obs2 = unpack_observation(srv._safe_process(pack_action(RLAction(throttle_brake=0.5))))
        assert "server_error" not in obs2.info  # the very next request works normally
        garbage = unpack_observation(srv._safe_process(b"\x01\x02\x03"))  # not even a valid action packet
        assert "server_error" in garbage.info
        assert srv.request_errors == 2
    finally:
        srv.stop()
        tel.close()


def _start(srv: RLBridgeServer) -> int:
    ready = threading.Event()
    threading.Thread(target=srv.serve_forever, kwargs={"ready_event": ready}, daemon=True).start()
    assert ready.wait(3.0)
    return srv.bound_port


def test_tcp_server_survives_bad_requests_and_clients_that_vanish() -> None:
    act = _ExplodingActuator()
    srv, tel = _server(act)
    port = _start(srv)
    try:
        c1 = socket.create_connection(("127.0.0.1", port), timeout=5)
        configure_tcp_socket(c1, timeout_sec=5)
        tcp_send_packet(c1, pack_action(RLAction(throttle_brake=0.1)))  # actuator explodes
        assert "server_error" in unpack_observation(tcp_recv_packet(c1)).info
        act.explode = False
        tcp_send_packet(c1, pack_action(RLAction(throttle_brake=0.1)))  # same connection keeps working
        assert "server_error" not in unpack_observation(tcp_recv_packet(c1)).info

        # a trainer that sends a request and vanishes before reading the reply (Wi-Fi died)
        c1.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, b"\x01\x00\x00\x00\x00\x00\x00\x00")
        tcp_send_packet(c1, pack_action(RLAction(throttle_brake=0.1)))
        c1.close()
        time.sleep(0.3)

        c2 = socket.create_connection(("127.0.0.1", port), timeout=5)  # the server must still be alive
        configure_tcp_socket(c2, timeout_sec=15)
        tcp_send_packet(c2, pack_action(RLAction(throttle_brake=0.1)))
        assert unpack_observation(tcp_recv_packet(c2)).frame.shape == (84, 160)
        c2.close()
    finally:
        srv.stop()
        tel.close()


def test_trainer_supervisor_restarts_after_a_crash_and_never_reuses_fresh(monkeypatch) -> None:
    from compute_brain import train_rl

    monkeypatch.setattr(train_rl.time, "sleep", lambda s: None)

    class _Env:
        dropped = 0

        def _drop_connection(self):
            self.dropped += 1

    env = _Env()
    seen: list[int] = []

    def run_once(attempt: int):
        seen.append(attempt)
        if attempt < 2:
            raise RuntimeError("unknown crash")
        return "finished"

    assert train_rl.run_supervised(run_once, env, max_restarts=5) == "finished"
    assert seen == [0, 1, 2] and env.dropped == 2

    with pytest.raises(RuntimeError):
        train_rl.run_supervised(lambda attempt: (_ for _ in ()).throw(RuntimeError("always")), env, max_restarts=2)
    with pytest.raises(KeyboardInterrupt):  # Ctrl+C is never swallowed
        train_rl.run_supervised(lambda attempt: (_ for _ in ()).throw(KeyboardInterrupt()), env, max_restarts=5)


def test_env_reports_server_side_errors_once(monkeypatch, capsys) -> None:
    from compute_brain.remote_gtav_env import RemoteGTAVEnv
    from shared.rl_protocol import RLObservation

    def fake_rpc(self, action, reconnect=True):
        return RLObservation(frame=np.zeros((84, 160), np.uint8), reward=0.0, terminated=False, truncated=False,
                             info={"server_error": "RuntimeError: boom"})

    monkeypatch.setattr(RemoteGTAVEnv, "_rpc", fake_rpc)
    env = RemoteGTAVEnv()
    env.reset()
    env.step(np.zeros(4, np.float32))
    env.step(np.zeros(4, np.float32))
    out = capsys.readouterr().out
    assert out.count("RuntimeError: boom") == 1 and "keeps running" in out


def test_in_game_script_has_self_recovery_and_health_fields() -> None:
    cs = (ROOT / "game_computer" / "RLTelemetry.cs").read_text(encoding="utf-8")
    for needle in ("SoftRecover()", "consecutiveErrors >= 5", "script_errors", "script_recoveries",
                   "script_uptime_sec", "script_tick_ms", "telemetry_extra.txt"):
        assert needle in cs, needle


def test_example_lines_in_telemetry_extra_are_valid_against_the_sdk_header() -> None:
    header = ROOT / "scripthook" / "inc" / "natives.h"
    extra = ROOT / "game_computer" / "telemetry_extra.txt"
    if not header.exists():
        pytest.skip("SDK header missing")
    text = header.read_text(encoding="utf-8", errors="ignore")
    decl = {}
    for m in re.finditer(r"static\s+\w+\*?\s+(\w+)\(([^)]*)\)\s*\{\s*(?:return\s+)?invoke<[^>]*>\((0x[0-9A-Fa-f]+)", text):
        decl[m.group(3).upper().replace("0X", "0x")] = (m.group(1), [a for a in m.group(2).split(",") if a.strip()])
    examples = [ln[1:].strip() for ln in extra.read_text(encoding="utf-8").splitlines()
                if re.match(r"#\s*\w+\|0x[0-9A-Fa-f]+\|", ln)]
    assert len(examples) >= 8
    for line in examples:
        name, h, ret, args = (line.split("|") + [""])[:4]
        h = h.upper().replace("0X", "0x")
        assert h in decl, f"{name}: hash {h} is not in natives.h"
        n_args = len([a for a in args.split(",") if a.strip()])
        assert n_args == len(decl[h][1]), f"{name}: {n_args} args given, SDK declares {len(decl[h][1])}"
        assert ret in ("bool", "int", "uint", "float", "string", "vec3")


def test_trainer_warns_when_the_game_pc_still_runs_the_old_telemetry(monkeypatch, capsys) -> None:
    from compute_brain.remote_gtav_env import RemoteGTAVEnv
    from shared.rl_protocol import RLObservation

    state = {"raw": {"in_vehicle": False, "player_health": 200.0, "pos_x": 0.0, "pos_y": 0.0}}

    def fake_rpc(self, action, reconnect=True):
        return RLObservation(frame=np.zeros((84, 160), np.uint8), reward=0.0, terminated=False, truncated=False,
                             info={"raw": dict(state["raw"])})

    monkeypatch.setattr(RemoteGTAVEnv, "_rpc", fake_rpc)
    env = RemoteGTAVEnv()
    env.reset()
    for i in range(30):
        _, _, _, _, info = env.step(np.zeros(5, np.float32))
    out = capsys.readouterr().out
    assert out.count("NOT sending the new telemetry") == 1 and "Insert" in out
    assert info["telemetry_new"] is False
    state["raw"]["ped_speed"] = 1.0  # the updated script starts sending
    _, _, _, _, info = env.step(np.zeros(5, np.float32))
    assert info["telemetry_new"] is True and "Rich telemetry detected" in capsys.readouterr().out
