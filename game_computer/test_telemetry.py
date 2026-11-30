"""Step 1 verification listener for GTA V ScriptHookVDotNet UDP telemetry."""

from __future__ import annotations

import json
import math
import socket


def main() -> None:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("127.0.0.1", 5556))
    print("Listening for GTA V telemetry on 127.0.0.1:5556... Get into a car in Story Mode.")

    prev_health = None
    try:
        while True:
            raw, _ = sock.recvfrom(2048)
            try:
                text = raw.decode("utf-8", errors="replace").strip().rstrip("\x00")
                data = json.loads(text)
            except json.JSONDecodeError as exc:
                print(f"[WARN] Invalid JSON packet ({exc}): {raw!r}")
                continue

            if data.get("in_vehicle") is False:
                prev_health = None
                print("[CONNECTED] RLTelemetry.cs is active in GTA V — get into a vehicle to stream driving data.")
                continue

            health_drop = 0.0 if prev_health is None else max(0.0, prev_health - data["body_health"])
            prev_health = data["body_health"]
            is_crash = bool(data["crashed"]) or (health_drop > 1.0)

            alignment = math.cos(math.radians(data["heading_diff"]))
            reward = data["speed"] * alignment
            if not data["on_road"] or data["road_dist"] > 5.0:
                reward -= 5.0
            if is_crash:
                reward -= 25.0

            print(
                f"Speed: {data['speed'] * 3.6:5.1f} km/h | "
                f"RoadDist: {data['road_dist']:4.2f} m | "
                f"OnRoad: {str(data['on_road']):5s} | "
                f"AngleErr: {data['heading_diff']:+6.1f} deg | "
                f"Crash: {str(is_crash):5s} | "
                f"Reward: {reward:+6.2f}"
            )
    except KeyboardInterrupt:
        print("\nStopped telemetry listener.")
    finally:
        sock.close()


if __name__ == "__main__":
    main()
