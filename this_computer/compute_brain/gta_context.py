"""Compact, activity-based GTA 5 gameplay, steering, and carjack-survival context."""

from __future__ import annotations

GTA5_WORLD_AND_CONTROLS = """GTA 5 PC rules:
1. Pick ONE visible objective from what you see (e.g. "Walk to red car on road and tap F", "Drive on road and stop near a truck"). Keep objective_status="active" until "completed" or "failed".
2. Camera & Movement:
   - Keep player_facing="back_visible". If "facing_camera", set keys_hold=[] and mouse_dx=1200 to swing camera behind back.
   - On foot: hold ["w"] (or ["w","shift"] to sprint). Steer smoothly with small mouse_dx (-140..+140, or +-320 to turn corners). Do NOT hold "a"/"d" with "w"+mouse_dx, and do NOT press "s" on foot to turn.
   - Next to target vehicle: keys_hold=[], keys_tap=["f"].
   - Inside vehicle ("in_vehicle"): keep mouse_dx=0, hold ["w"] gas, ["a"]/["d"] steer lane, ["s"] brake near target.
3. Danger / Carjacking:
   - If stealing a car or if an angry NPC/owner/cop is chasing or hitting you, set threat=true and drive/sprint away immediately!
4. Speech:
   - Narrate in 1 short lively sentence what our objective is and what we're doing right now."""
