"""A full-size packet with every field the in-game script sends (right JSON types) must survive the game server."""

from __future__ import annotations

import json
import re
import socket
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_GAME_DIR = ROOT / "game_computer"
if _GAME_DIR.exists() and str(_GAME_DIR) not in sys.path:
    sys.path.append(str(_GAME_DIR))

from game_connector.rl_server import TelemetryListener, TelemetryPacket  # noqa: E402


def _script_fields() -> dict[str, object]:
    """Every J*(key, ...) helper call in RLTelemetry.cs with a value of the type that helper emits."""
    cs = (ROOT / "game_computer" / "RLTelemetry.cs").read_text(encoding="utf-8")
    sample = {"B": True, "I": 7, "F": 12.5, "S": "DOWNT"}
    return {k: sample[t] for t, k in re.findall(r'\bJ([BIFS])\("([a-z_0-9]+)"', cs)}


def test_packet_with_every_script_field_is_parsed_and_forwarded() -> None:
    fields = _script_fields()
    assert len(fields) > 55
    base = {"in_vehicle": False, "speed": 1.5, "road_dist": 0.0, "on_road": False, "heading_diff": 0.0, "crashed": False,
            "body_health": 1000.0, "engine_health": 1000.0, "is_driveable": False, "player_health": 150.0,
            "is_dead": False, "wanted_level": 0, "stars_flashing": False, "pos_x": 10.5, "pos_y": -20.25,
            "nearest_road_dist": -1.0, "nearest_road_angle": 0.0, "nearest_veh_id": -1, "nearest_veh_dist": -1.0,
            "nearest_ped_dist": 4.0, "threat_combat": False, "in_water": False, "is_swimming": False, "in_boat": False,
            "entering_vehicle": False, "cam_player_angle": 0.0, "cam_pitch": -8.0, "peds_hit": 1, "kills": 0,
            "vehs_hit": 0, "damage_dealt": 40, "hit_events": 2, "dead_seen": 0, "cops_nearby": 0}
    payload = {**fields, **base}
    text = json.dumps(payload)
    assert len(text.encode()) < 8000
    tel = TelemetryListener(host="127.0.0.1", port=0)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        udp.sendto(text.encode(), ("127.0.0.1", tel.bound_port))
        time.sleep(0.3)
        pkt = tel.get_latest()
        assert pkt is not None, "the server rejected a packet made of the script's own field types"
        raw = pkt.to_raw()
        missing = [k for k in fields if k not in raw]
        assert not missing, f"fields lost on the way to the trainer: {missing}"
        assert raw["zone"] == "DOWNT" and raw["ped_speed"] == 12.5 and raw["hits_head"] == 7
        assert raw["player_health"] == 150.0 and raw["peds_hit"] == 1
    finally:
        udp.close()
        tel.close()


def test_numbers_that_arrive_as_text_do_not_break_the_known_fields() -> None:
    """The in-game script writes numbers, but a '12' or '3.5' string must not take the whole packet down."""
    tel = TelemetryListener(host="127.0.0.1", port=0)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        udp.sendto(json.dumps({"in_vehicle": True, "speed": "12.5", "wanted_level": "2", "veh_id": "77",
                               "player_health": "180", "zone": "VINE"}).encode(), ("127.0.0.1", tel.bound_port))
        time.sleep(0.3)
        pkt = tel.get_latest()
        assert pkt is not None and pkt.speed == 12.5 and pkt.wanted_level == 2 and pkt.veh_id == 77
        assert pkt.to_raw()["zone"] == "VINE"
    finally:
        udp.close()
        tel.close()


def test_a_garbage_value_in_one_field_keeps_the_rest_of_the_packet() -> None:
    tel = TelemetryListener(host="127.0.0.1", port=0)
    udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        udp.sendto(json.dumps({"in_vehicle": False, "speed": "not-a-number", "player_health": 120.0,
                               "wanted_level": 3, "zone": "VINE"}).encode(), ("127.0.0.1", tel.bound_port))
        time.sleep(0.3)
        pkt = tel.get_latest()
        assert pkt is not None, "one bad field threw away the whole packet"
        assert pkt.player_health == 120.0 and pkt.wanted_level == 3 and pkt.speed == 0.0
        assert isinstance(TelemetryPacket().to_raw(), dict)
    finally:
        udp.close()
        tel.close()
