"""Local reward, multi-objective mode, endurance, car-switch, and evasion engine on System B.

Computes rewards and termination/abandon decisions locally from raw GTA V telemetry
received in `info["raw"]`, supporting live switching across `balanced`, `calm`, and `rogue`
objectives without modifying or restarting the Game PC server.
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Optional

VALID_OBJECTIVES = ("balanced", "calm", "rogue")


class LocalRewardEngine:
    """Computes RL reward, done flags, and abandon triggers from raw System A telemetry."""

    HP_LOSS_COST = 0.15  # points lost per player health point lost
    # ---- PARITY: the same pay for the same effort, whether walking or driving ----------------------------------
    # Full-effort movement earns PROGRESS_RATE points per second in BOTH modes (running at FOOT_FULL_SPEED, or driving
    # at CAR_FULL_SPEED); slower movement pays proportionally less in both; faster than "full" earns nothing extra.
    # Penalties (stuck, stalled, damage, ...) and the new-area bonus are also identical in both modes. The only
    # deliberate asymmetries left are the ones you asked for: the 10-minute on-foot budget and boarding / exit rules.
    PROGRESS_RATE = 2.0
    # ======================= SPEC SCORING (spec_scoring=True): points and seconds exactly as specified ===========
    # ON FOOT   -1 per second the whole time; after 5 min an extra -100, then -100 every further minute;
    #           -30 if nobody was hit for 30 s.
    # MOVING    (driving AND walking, identical) every second of a movement burst costs -1 for its first 5 s
    #           (a burst shorter than 2 s costs at least -2); every EXTRA second of continuous movement beyond
    #           5 s pays +1. Standing still: -1/s in a vehicle (on foot the -1/s time cost already covers it).
    # HITS      hitting a person +30 (on foot or with a vehicle), the hit that kills +90.
    # VEHICLE   leaving it right away -200, -100 after 2.5 min, 0 after 5 min, then +1 per second stayed beyond 5 min;
    #           every hit on the vehicle -10; smoking / burning cost per second; leaving a smoking one pays.
    # DEATH     -500 (burned in the vehicle or killed on foot).
    SPEC_FOOT_COST_PER_SEC = 1.0
    SPEC_FOOT_LUMP = 100.0
    SPEC_FOOT_LUMP_EVERY_SEC = 60.0
    SPEC_NO_HIT_SEC = 30.0
    SPEC_NO_HIT_PENALTY = 30.0
    SPEC_MOVE_SPEED = 2.0  # m/s: faster than this counts as running / driving
    SPEC_STOP_SPEED = 1.0  # a burst only ends after speed stays below this for SPEC_STOP_HOLD_SEC
    SPEC_STOP_HOLD_SEC = 0.5
    SPEC_RUN_RATE = 1.0  # +1 per second of continuous movement beyond SPEC_RUN_MIN_SEC
    SPEC_RUN_MIN_SEC = 5.0
    SPEC_BURST_COST_PER_SEC = 1.0  # -1 per second while a burst is still shorter than SPEC_RUN_MIN_SEC
    SPEC_SHORT_BURST_SEC = 2.0
    SPEC_SHORT_BURST_PENALTY = 2.0  # a burst shorter than this costs at least this much in total
    SPEC_IDLE_VEHICLE_PER_SEC = 1.0
    SPEC_HIT_POINTS = 30.0
    SPEC_KILL_POINTS = 90.0
    SPEC_EXIT_PENALTY_MAX = 200.0
    SPEC_EXIT_HALF_SEC = 150.0  # penalty has fallen to half (-100) after this long in the vehicle
    SPEC_EXIT_ZERO_SEC = 300.0  # ... and to zero after this long; beyond it staying pays +1 per second
    SPEC_EXIT_BONUS_PER_SEC = 1.0
    SPEC_EXIT_BONUS_CAP = 300.0
    SPEC_ESCAPE_MIN = 100.0
    SPEC_ESCAPE_MAX = 250.0
    SPEC_VEH_HIT_PENALTY = 10.0
    SPEC_VEH_TAP_PENALTY = 2.0
    SPEC_SMOKE_PER_SEC = 2.0  # + up to 3.0 more as the vehicle gets worse
    SPEC_BURN_PER_SEC = 8.0
    SPEC_DEATH_PENALTY = 500.0
    # ---- DRIVING QUALITY (points per second, +1 at best, -1 at worst; every second of it counts +1 / -1 in the unit mode)
    # road: +1 while centred on the road (road_dist <= 2 m), fading to 0 at 6 m, then the off-road rate of the playstyle
    driving_quality = True  # False: only the exact spec rules (movement streak, crash, smoke ...) without the road / speed quality term
    SPEC_Q_ROAD_FULL_M = 2.0
    SPEC_Q_ROAD_ZERO_M = 6.0
    SPEC_Q_OFFROAD = {"calm": -1.0, "balanced": -0.5, "rogue": 0.0}  # rogue may play off road: no punishment for it
    # speed: below 3 m/s (11 km/h) it is NEGATIVE (down to -0.5 when standing), 0 at 3 m/s, +1 from the full speed up
    SPEC_Q_SPEED_ZERO = 3.0
    SPEC_Q_SPEED_FULL = {"calm": 15.0, "balanced": 15.0, "rogue": 22.0}  # 54 km/h (rogue: 79 km/h)
    SPEC_Q_WEIGHTS = {"calm": (0.5, 0.5), "balanced": (0.5, 0.5), "rogue": (0.0, 1.0)}  # (road, speed): rogue is all about speed
    SPEC_RESET_PENALTY = 10.0  # episode ended because the player was stuck / stalled
    SPEC_BUSTED_PENALTY = 100.0
    # ---- foot <-> vehicle incentives (all tunable) -----------------------------------------------------------
    # On foot past the free budget (on_foot_grace_sec, default 5 min): linear penalty per step that grows with the
    # time spent beyond it - 0.5 per step after 5 more minutes - capped; boarding a vehicle resets it to zero.
    ON_FOOT_SLOPE = 0.5 / 300.0
    ON_FOOT_MAX_PENALTY = 3.0
    # Leaving a healthy vehicle: -EXIT_PENALTY_MAX right after boarding, shrinking linearly to 0 over DECAY seconds.
    EXIT_PENALTY_MAX = 25.0
    EXIT_PENALTY_DECAY_SEC = 180.0
    # A vehicle whose engine or body health is below SMOKE_HEALTH smokes. Climbing out of it is rewarded
    # (ESCAPE_BONUS_MIN..MAX, bigger the worse the state); every health point it loses costs VEH_DAMAGE_COST.
    SMOKE_HEALTH = 400.0
    ESCAPE_BONUS_MIN = 10.0
    ESCAPE_BONUS_MAX = 25.0
    VEH_DAMAGE_COST = 0.05
    SMOKE_STEP_PENALTY = 0.5  # + up to 2.0 more as the car gets worse, per step while smoking
    BURN_STEP_PENALTY = 3.0  # per step while the vehicle is on fire / engine dead
    DEATH_PENALTY = 50.0
    FOOT_FULL_SPEED = 6.0
    CAR_FULL_SPEED = 15.0
    NEW_CELL_POINTS = 1.5
    # Points per damaging hit by body region (fighting modes: free / foot task, not calm). Edit freely.
    # Regions come from the in-game script: hits_head / hits_neck / hits_torso / hits_arms / hits_legs / hits_other.
    HIT_REGION_POINTS = {"head": 2.0, "neck": 1.5, "torso": 0.5, "arms": 0.3, "legs": 0.3, "other": 0.0}

    def __init__(
        self,
        terminate_on_crash: bool = True,
        terminate_offroad_steps: int = 0,
        terminate_stuck_steps: int = 40,
        min_engine_health: float = 300.0,
        min_body_health: float = 300.0,
        max_episode_steps: int = 1500,
        grace_steps: int = 4,
        abandon_after_resets: int = 4,
        objective: str = "balanced",
        objective_file: Optional[Path | str] = None,
        clean_milestone_sec: float = 600.0,
        switch_unit_sec: float = 60.0,
        on_foot_grace_sec: float = 300.0,
        terminate_on_foot: bool = True,
        step_dt: Optional[float] = None,
        max_switch_bonus_mult: float = 5.0,
        stall_window_sec: float = 5.0,
        stall_radius_m: float = 3.0,
        stall_terminate_sec: float = 6.0,
        custom_rules_file: Optional[Path | str] = None,
        agent_controls_exit: bool = False,
        spec_scoring: bool = False,
    ) -> None:
        self.spec_scoring = bool(spec_scoring)
        # True: the agent has an exit action. A crash / wreck no longer ends the episode (the agent must climb out of
        # a smoking car itself) and damage is punished in proportion; False keeps the old scripted behaviour.
        self.agent_controls_exit = bool(agent_controls_exit)
        self.veh_boarded_at: Optional[float] = None
        self.terminate_on_crash = terminate_on_crash
        self.terminate_offroad_steps = terminate_offroad_steps
        self.terminate_stuck_steps = terminate_stuck_steps
        self.min_engine_health = min_engine_health
        self.min_body_health = min_body_health
        self.max_episode_steps = max_episode_steps
        self.grace_steps = grace_steps
        self.abandon_after_resets = max(1, int(abandon_after_resets))
        self.objective = objective if objective in VALID_OBJECTIVES else "balanced"
        self.objective_file: Optional[Path] = Path(objective_file) if objective_file is not None else None
        self._last_obj_mtime: Optional[float] = None
        self.clean_milestone_sec = max(0.01, float(clean_milestone_sec))
        self.switch_unit_sec = max(0.01, float(switch_unit_sec))
        self.on_foot_grace_sec = max(0.01, float(on_foot_grace_sec))
        self.terminate_on_foot = terminate_on_foot
        # Game clock. step_dt=None (default): every evaluate() advances it by a smoothed measurement of the
        # real time per step (clamped, so lag spikes / checkpoint saves / GPU pauses add at most ~1 s), which
        # makes "10 minutes" and "5 seconds" mean real play time at whatever FPS you actually get.
        # A number (tests) gives a fixed, deterministic step length instead.
        self.step_dt: Optional[float] = None if step_dt is None else max(0.0, float(step_dt))
        self.max_switch_bonus_mult = max(0.0, float(max_switch_bonus_mult))
        self._clock: float = 0.0
        self._dt_ema: float = 0.08
        self._last_wall: Optional[float] = None
        self._last_dt: float = 0.08
        # No-progress detector (on foot AND in vehicles): staying inside `stall_radius_m` for a whole
        # `stall_window_sec` without hitting / killing anyone is stalling - even when wiggling or taking
        # tiny steps. Penalty is heavy and escalates; after `stall_terminate_sec` more the episode resets.
        self.stall_window_sec = max(0.5, float(stall_window_sec))
        self.stall_radius_m = float(stall_radius_m)
        self.stall_terminate_sec = max(0.5, float(stall_terminate_sec))
        self._stall_window: deque[tuple[float, float, float]] = deque()
        self.stall_sec: float = 0.0
        self._progress_until: float = -1.0

        self.prev_health: Optional[float] = None
        self.prev_engine_health: Optional[float] = None
        self.prev_wanted_level: int = 0
        self.chase_peak_wanted: int = 0
        self.prev_steer: float = 0.0
        self._pos_history: deque[tuple[float, float]] = deque(maxlen=20)
        self._long_pos_history: deque[tuple[float, float]] = deque(maxlen=80)
        self._recent_cells: deque[tuple[int, int]] = deque(maxlen=32)
        self._zone_camp_steps: int = 0
        self._zone_camp_sec: float = 0.0
        self.traffic_wait_sec: float = 0.0
        self.foot_move_steps: int = 0
        self.episode_start_pos: Optional[tuple[float, float]] = None
        self.episode_max_disp: float = 0.0
        self.stuck_anchor_pos: Optional[tuple[float, float]] = None
        self.trapped_resets: int = 0
        self.pending_abandon: bool = False
        self.offroad_steps = 0
        self.stuck_steps = 0
        self.episode_steps = 0

        # Session-spanning progression metrics
        self.seen_veh_ids: set[int] = set()
        self.active_veh_id: int = -1
        self.active_veh_start_hp: float = 1000.0
        self.active_veh_min_hp: float = 1000.0
        self.active_veh_steps: int = 0
        self.active_veh_entered_at: Optional[float] = None
        self.clean_drive_sec: float = 0.0
        self.clean_milestone_tier: int = 0
        self._last_eval_ts: Optional[float] = None
        self.prev_peds_hit: Optional[int] = None
        self.prev_kills: Optional[int] = None
        self.prev_vehs_hit: Optional[int] = None
        self.session_kills: int = 0
        self.swim_steps: int = 0
        self.boat_steps: int = 0
        self.on_foot_steps: int = 0
        self.on_foot_sec: float = 0.0
        self.continuous_drive_steps: int = 0
        self.was_in_vehicle: bool = True
        self.prev_nearest_veh_dist: Optional[float] = None
        self.prev_nearest_road_dist: Optional[float] = None
        self.task: str = "free"
        self._fire: float = -1.0
        self.exit_info: dict[str, Any] = {}
        self._run_active = False  # inside a continuous burst of movement
        self._run_sec = 0.0
        self._slow_sec = 0.0
        self._foot_lump_next = self.on_foot_grace_sec
        self._no_hit_sec = 0.0
        self._pending_exit_r = 0.0
        self._sp_prev_hits: Optional[int] = None
        self._sp_prev_kills: Optional[int] = None
        self._sp_prev_peds: Optional[int] = None
        self.veh_crash_count: int = 0  # crashes in the CURRENT vehicle
        self.veh_damage_cost: float = 0.0  # punishment taken from hits in the current vehicle
        self.prev_damage_dealt: Optional[float] = None
        self.prev_hit_events: Optional[int] = None
        self.seen_zones: set[str] = set()  # city districts visited this session (exploration reward)
        self.prev_region_hits: dict[str, int] = {}
        self.custom_rules_file: Optional[Path] = Path(custom_rules_file) if custom_rules_file is not None else None
        self._custom_rules: list[dict[str, Any]] = []
        self.activity_rules: list[dict[str, Any]] = []  # the chosen activity's own reward rules (set by the env)
        self._act_prev: dict[str, float] = {}
        self._act_unit = 0.0
        self._custom_mtime: Optional[float] = None
        self._custom_prev: dict[str, float] = {}
        self.prev_headshots: Optional[int] = None
        self.prev_headshot_hits: Optional[int] = None
        self.prev_wanted_center: Optional[float] = None
        self.aircraft_steps: int = 0
        self.prev_cops_hit: Optional[int] = None
        self.prev_cops_killed: Optional[int] = None
        self.prev_player_health: Optional[float] = None
        self.prev_cop_dist: Optional[float] = None
        self.session_cop_kills: int = 0

    # ------------------------------------------------------------------ task conditioning
    def set_task(self, task: str) -> None:
        """Switch the commanded task (free | drive | foot | evade). Resets the on-foot clock on change."""
        if task not in ("free", "drive", "foot", "evade"):
            task = "free"
        if task != self.task:
            self.task = task
            self.on_foot_sec = 0.0
            self.continuous_drive_steps = 0

    def _effective_objective(self, obj: str) -> str:
        """Tasks override the playstyle: drive -> calm, foot -> rogue, evade -> balanced."""
        return {"drive": "calm", "foot": "rogue", "evade": "balanced"}.get(self.task, obj)

    def _combat_scale(self) -> float:
        return 0.0 if self.task == "evade" else 1.0  # ditching the police: fighting earns nothing

    def _foot_grace(self) -> float:
        if self.task == "drive":
            return 0.0
        if self.task == "foot":
            return 1.0e9
        return self.on_foot_grace_sec

    def _police_and_combat(
        self,
        raw: dict[str, Any],
        obj: str,
        in_vehicle: bool,
        wanted: int,
        flashing: bool,
        fire: float,
    ) -> tuple[float, dict[str, Any]]:
        """Police dilemma + shooting + health shaping shared by the driving and on-foot paths.

        Shooting cops pays (free/foot) but raises danger (health loss, wanted tax); fleeing / hiding is
        rewarded and fighting is worthless in the evade task, so the agent weighs fight vs. flee itself.
        """
        r = 0.0
        task = self.task
        cops_hit = int(raw.get("cops_hit", 0) or 0)
        cops_killed = int(raw.get("cops_killed", 0) or 0)
        d_hit = 0 if self.prev_cops_hit is None else max(0, cops_hit - self.prev_cops_hit)
        d_kill = 0 if self.prev_cops_killed is None else max(0, cops_killed - self.prev_cops_killed)
        self.prev_cops_hit, self.prev_cops_killed = cops_hit, cops_killed
        self.session_cop_kills += d_kill

        if self.spec_scoring:
            if task == "evade":
                r -= 30.0 * d_hit  # provoking more police is the opposite of ditching them
        elif task == "evade":
            r -= 3.0 * d_hit  # provoking more police is the opposite of ditching them
        elif task == "drive" or obj == "calm":
            r -= 5.0 * d_hit + 10.0 * d_kill
        elif obj == "rogue":
            r += 4.0 * d_hit + 12.0 * d_kill
        else:
            r += 3.0 * d_hit + 8.0 * d_kill

        # Getting hit costs points: -0.15 per health point lost (a 22 HP hit = -3.3; death = -15 more).
        # This is what makes "shoot the cops" a real trade-off against fleeing.
        health_lost = 0.0
        hp = raw.get("player_health")
        if hp is not None:
            hp = float(hp)
            if self.prev_player_health is not None:
                health_lost = max(0.0, min(100.0, self.prev_player_health - hp))
                r -= self.HP_LOSS_COST * health_lost
            self.prev_player_health = hp

        # Damage DEALT: every health point NPCs lose while we are their last damager (punches, bullets, cars)
        dmg = raw.get("damage_dealt")
        d_dmg = 0.0
        if dmg is not None:
            dmg = float(dmg)
            if self.prev_damage_dealt is not None:
                d_dmg = max(0.0, min(80.0, dmg - self.prev_damage_dealt))
            self.prev_damage_dealt = dmg
        hits_now = raw.get("hit_events")
        d_hits = 0
        if hits_now is not None:
            hits_now = int(hits_now)
            if self.prev_hit_events is not None:
                d_hits = max(0, hits_now - self.prev_hit_events)
            self.prev_hit_events = hits_now
        if d_dmg > 0.0 and not self.spec_scoring:
            if task == "evade":
                per_hp = 0.0  # ditching the police: fighting earns nothing
            elif task == "drive" or obj == "calm":
                per_hp = -0.10  # hurting anyone is wrong in calm / drive
            elif obj == "rogue" or task == "foot":
                per_hp = 0.12
            else:
                per_hp = 0.08
            r += per_hp * d_dmg

        stars = max(0, wanted)
        if stars > 0:
            tax = {"evade": 0.10, "drive": 0.05, "foot": 0.03}.get(task, 0.02)
            r -= tax * stars
            cop_d = float(raw.get("nearest_cop_dist", -1.0) or -1.0)
            if cop_d >= 0.0:
                if self.prev_cop_dist is not None:
                    delta = max(-1.5, min(1.5, cop_d - self.prev_cop_dist))
                    r += (0.25 if task == "evade" else 0.10) * delta
                self.prev_cop_dist = cop_d
            else:
                self.prev_cop_dist = None
        else:
            self.prev_cop_dist = None

        fire_target = float(raw.get("fire_target_dist", -1.0) or -1.0)
        if fire > 0.5 and (in_vehicle or fire_target < 0.0):
            r -= 0.05  # trigger-happy with nothing to shoot at (or drive-by, unsupported)

        return r, {
            "health_lost": round(health_lost, 1),
            "damage_dealt": raw.get("damage_dealt", 0.0),
            "damage_step": round(d_dmg, 1),
            "hit_events": raw.get("hit_events", 0),
            "dead_seen": raw.get("dead_seen", 0),
            "hits_step": d_hits,
            "cops_hit": cops_hit,
            "cops_killed": cops_killed,
            "cop_kills_session": self.session_cop_kills,
            "nearest_cop_dist": raw.get("nearest_cop_dist", -1.0),
            "player_health": raw.get("player_health"),
            "task": task,
        }

    @property
    def current_dt(self) -> float:
        """Game seconds represented by the most recent step."""
        return self._last_dt

    def obs_signals(self, raw: Optional[dict[str, Any]]) -> dict[str, float]:
        """What the agent must SEE to decide when to leave a vehicle (all 0..1):
        damage taken, smoke, crashes in this vehicle, what leaving would still cost, and time spent on foot."""
        raw = raw or {}
        if bool(raw.get("in_vehicle", False)):
            eng = float(raw.get("engine_health", 1000.0) or 0.0)
            body = float(raw.get("body_health", 1000.0) or 0.0)
            worst = max(0.0, min(eng, body))
            return {
                "veh_damage": 1.0 - min(1.0, worst / 1000.0),
                "smoke": self._vehicle_danger(eng, body),
                "crashes": min(1.0, self.veh_crash_count / 5.0),
                "exit_cost": max(0.0, 1.0 - self.vehicle_dwell_sec() / self.EXIT_PENALTY_DECAY_SEC),
                "foot_time": 0.0,
            }
        return {
            "veh_damage": 0.0, "smoke": 0.0, "crashes": 0.0, "exit_cost": 0.0,
            "foot_time": min(2.0, self.on_foot_sec / max(1.0, self.on_foot_grace_sec)) / 2.0,
        }

    # ---------------------------------------------------------------- spec scoring helpers
    def _spec_end_burst(self) -> float:
        """A continuous burst of movement just ended. The -1/s for its first seconds was already charged while it
        lasted; a burst shorter than SPEC_SHORT_BURST_SEC costs at least SPEC_SHORT_BURST_PENALTY in total."""
        d = self._run_sec
        self._run_active = False
        self._run_sec = 0.0
        self._slow_sec = 0.0
        if d < self.SPEC_SHORT_BURST_SEC:
            return -(self.SPEC_SHORT_BURST_PENALTY - d * self.SPEC_BURST_COST_PER_SEC)
        return 0.0

    def _spec_movement(self, speed: float, dt: float, blocked: bool, exempt: bool, idle_per_sec: float) -> float:
        """Same rule for walking and driving: -1 per second for the first 5 s of a burst, +1 per extra second after
        that, short bursts punished, optional idle cost while standing still."""
        if exempt:
            self._run_active = False
            self._run_sec = 0.0
            self._slow_sec = 0.0
            return 0.0
        r = 0.0
        if self._run_active:
            if speed < self.SPEC_STOP_SPEED or blocked:
                self._slow_sec += dt
                if self._slow_sec >= self.SPEC_STOP_HOLD_SEC:
                    r += self._spec_end_burst()  # stopped for good: the burst is over
                else:
                    return r  # a brief dip: neither paid nor charged, and not counted as part of the burst
            else:
                self._slow_sec = 0.0
        elif speed >= self.SPEC_MOVE_SPEED and not blocked:
            self._run_active = True
            self._run_sec = 0.0
            self._slow_sec = 0.0
        if self._run_active:
            before = self._run_sec
            self._run_sec += dt
            m = self.SPEC_RUN_MIN_SEC
            if self._run_sec <= m:
                r -= dt * self.SPEC_BURST_COST_PER_SEC
            elif before < m:  # crossing the 5 s mark inside this step
                r -= (m - before) * self.SPEC_BURST_COST_PER_SEC
                r += (self._run_sec - m) * self.SPEC_RUN_RATE
            else:
                r += dt * self.SPEC_RUN_RATE
        else:
            r -= idle_per_sec * dt
        return r

    def _spec_hits(self, raw: dict[str, Any], obj: str, hiding: bool) -> tuple[float, int, int]:
        """+30 for every hit on a person, +90 for the hit that kills (feet, bullets or vehicle). Calm / drive: negative,
        evade: nothing."""
        hit_events = raw.get("hit_events")
        d_hits = 0
        if hit_events is not None:
            hit_events = int(hit_events)
            if self._sp_prev_hits is not None:
                d_hits = max(0, hit_events - self._sp_prev_hits)
            self._sp_prev_hits = hit_events
        peds = raw.get("peds_hit")
        d_peds = 0
        if peds is not None:
            peds = int(peds)
            if self._sp_prev_peds is not None:
                d_peds = max(0, peds - self._sp_prev_peds)
            self._sp_prev_peds = peds
        kills = raw.get("kills")
        d_kills = 0
        if kills is not None:
            kills = int(kills)
            if self._sp_prev_kills is not None:
                d_kills = max(0, kills - self._sp_prev_kills)
            self._sp_prev_kills = kills
        d_hits = max(d_hits, d_peds, d_kills)  # an older script only reports first hits / kills
        plain = max(0, d_hits - d_kills)
        pts = self.SPEC_HIT_POINTS * plain + self.SPEC_KILL_POINTS * d_kills
        if self.task == "evade" or hiding:
            sign = 0.0
        elif obj == "calm" or self.task == "drive":
            sign = -1.0
        else:
            sign = 1.0
        if d_hits > 0:
            self._no_hit_sec = 0.0
        return sign * pts, d_hits, d_kills

    def _spec_driving_quality(
        self, obj: str, speed: float, on_road: bool, road_dist: float, heading_diff: float, exempt: bool
    ) -> float:
        """Points per second for HOW the car is driven, from the ScriptHookV driving values:

        road     centred on the road pays, fading out with road_dist; off the road costs (calm -1, balanced -0.5, rogue 0)
        lane     driving along the road (heading_diff, either direction) counts fully, sideways across it half
        speed    standing / crawling is negative, then more speed pays more, up to the playstyle's full speed
        Crashes, getting stuck, smoke, fire and hitting people are charged separately (the existing rules), and a queue at a red
        light / hiding from police / water is exempt (0)."""
        if exempt or not self.driving_quality:
            return 0.0
        w_road, w_speed = self.SPEC_Q_WEIGHTS.get(obj, self.SPEC_Q_WEIGHTS["balanced"])
        if on_road and road_dist <= self.SPEC_Q_ROAD_FULL_M:
            road = 1.0
        elif on_road and road_dist < self.SPEC_Q_ROAD_ZERO_M:
            road = 1.0 - (road_dist - self.SPEC_Q_ROAD_FULL_M) / (self.SPEC_Q_ROAD_ZERO_M - self.SPEC_Q_ROAD_FULL_M)
        else:
            road = self.SPEC_Q_OFFROAD.get(obj, -0.5)
        if road > 0.0:
            road *= 0.5 + 0.5 * abs(math.cos(math.radians(heading_diff)))
        full = self.SPEC_Q_SPEED_FULL.get(obj, 15.0)
        if speed < self.SPEC_Q_SPEED_ZERO:
            sp = -0.5 * (1.0 - max(0.0, speed) / self.SPEC_Q_SPEED_ZERO)
        else:
            sp = min(1.0, (speed - self.SPEC_Q_SPEED_ZERO) / max(1.0, full - self.SPEC_Q_SPEED_ZERO))
        return w_road * road + w_speed * sp

    def _u(self, value: float, rate: bool = False) -> float:
        """UNIT reward of one scoring component: +1 or -1 whatever its size in points (0 for shaping crumbs).
        Rates (points per second) count +-1 per second; events (a hit, a kill, a crash, a lump...) count +-1 once.
        So a kill is worth the same as a hit or one second of running: nothing can dominate the policy."""
        dts = max(self._last_dt, 1e-6)
        if abs(value) < (0.2 * dts if rate else 0.5):
            return 0.0
        sign = 1.0 if value > 0.0 else -1.0
        return sign * (dts if rate else 1.0)

    def _spec_exit_reward(self, dwell: float, danger: float) -> float:
        """Leaving a vehicle. Healthy: -200 right away, -100 after 2.5 min, 0 after 5 min, +1/s beyond. Smoking: pays."""
        if self.task == "foot":
            return 0.0
        if danger > 0.0:
            return self.SPEC_ESCAPE_MIN + (self.SPEC_ESCAPE_MAX - self.SPEC_ESCAPE_MIN) * danger
        half, zero = self.SPEC_EXIT_HALF_SEC, self.SPEC_EXIT_ZERO_SEC
        if dwell <= half:
            return -(self.SPEC_EXIT_PENALTY_MAX - (self.SPEC_EXIT_PENALTY_MAX / 2.0) * dwell / half)
        if dwell <= zero:
            return -(self.SPEC_EXIT_PENALTY_MAX / 2.0) * (1.0 - (dwell - half) / (zero - half))
        return min(self.SPEC_EXIT_BONUS_CAP, (dwell - zero) * self.SPEC_EXIT_BONUS_PER_SEC)

    def vehicle_dwell_sec(self) -> float:
        """Seconds spent in the current vehicle since boarding it (0 on foot)."""
        if self.veh_boarded_at is None:
            return 0.0
        return max(0.0, self._now() - self.veh_boarded_at)

    def _vehicle_danger(self, engine_health: Optional[float], body_health: Optional[float]) -> float:
        """0 = healthy, up to 1 = about to burn. Positive once engine or body health drops below SMOKE_HEALTH."""
        worst = min(1000.0 if engine_health is None else engine_health, 1000.0 if body_health is None else body_health)
        return max(0.0, min(1.0, (self.SMOKE_HEALTH - worst) / self.SMOKE_HEALTH))

    def _tick_dt(self) -> float:
        """Seconds of game time this step represents (adaptive or fixed)."""
        if self.step_dt is not None:
            self._last_dt = self.step_dt
            return self.step_dt
        now = time.monotonic()
        if getattr(self, "unsmoothed_dt", False):
            # Variable-length decisions (hold 0.1 - 4 s + trainer latency): each step is worth exactly the real time that
            # passed since the previous one, so points-per-second rules stay correct for short and long holds alike.
            raw = max(0.02, min(30.0, now - self._last_wall)) if self._last_wall is not None else max(self._dt_ema, 0.1)
            self._last_wall = now
            self._last_dt = raw
            return raw
        if self._last_wall is not None:
            raw = max(0.02, min(1.0, now - self._last_wall))
            self._dt_ema += 0.05 * (raw - self._dt_ema)
        self._last_wall = now
        self._last_dt = self._dt_ema
        return self._dt_ema

    def _stall_check(self, px: Optional[float], py: Optional[float], progress: bool, exempt: bool) -> bool:
        """True while the player has made no progress: stayed within stall_radius_m for stall_window_sec.

        Progress = hitting / killing NPCs (restarts the clock). Exempt = hiding from police, entering a car,
        boats, etc. Wiggling or sliding along a wall does NOT count as progress.
        """
        if px is None or py is None:
            return False
        t = self._clock
        self._stall_window.append((t, px, py))
        horizon = t - self.stall_window_sec
        while len(self._stall_window) > 1 and self._stall_window[1][0] <= horizon:
            self._stall_window.popleft()
        if progress:
            self._progress_until = t + self.stall_window_sec
        covers = self._stall_window[0][0] <= horizon + 0.05 * self.stall_window_sec
        if exempt or t < self._progress_until or not covers:
            self.stall_sec = 0.0
            return False
        xs = [e[1] for e in self._stall_window]
        ys = [e[2] for e in self._stall_window]
        if math.hypot(max(xs) - min(xs), max(ys) - min(ys)) < self.stall_radius_m:
            self.stall_sec += self._last_dt
            return True
        self.stall_sec = 0.0
        return False

    def _stall_penalty(self) -> float:
        """Heavy: -1.0 per step right away, growing to -5.0 after 12 s stalled."""
        return 1.0 * (1.0 + min(4.0, self.stall_sec / 3.0))

    def _refresh_custom_rules(self) -> None:
        f = self.custom_rules_file
        if f is None or not f.exists():
            return
        try:
            mtime = f.stat().st_mtime
            if mtime == self._custom_mtime:
                return
            self._custom_mtime = mtime
            data = json.loads(f.read_text(encoding="utf-8"))
            rules = data.get("rules", []) if isinstance(data, dict) else []
            self._custom_rules = [r for r in rules if isinstance(r, dict) and r.get("field")]
            self._custom_prev = {}
        except Exception:
            pass  # a half-saved file must never crash training

    def _apply_custom_rules(self, raw: dict[str, Any], obj: str) -> float:
        """Rules like {"field": "x_ped_money", "mode": "delta", "weight": 0.01, "tasks": ["free"]}.

        mode: delta (increase only) | neg_delta (decrease only) | level (weight * value) | flag (weight if truthy)
        optional: tasks, objectives, min, max_per_step.
        """
        self._refresh_custom_rules()
        if not self._custom_rules:
            return 0.0
        total = 0.0
        for rule in self._custom_rules:
            field = str(rule["field"])
            val = raw.get(field)
            if val is None:
                continue
            try:
                v = float(val)
            except (TypeError, ValueError):
                v = 1.0 if val in (True, "true", "True") else 0.0
            prev = self._custom_prev.get(field)
            self._custom_prev[field] = v
            tasks = rule.get("tasks")
            objs = rule.get("objectives")
            if (tasks and self.task not in tasks) or (objs and obj not in objs):
                continue
            mode = str(rule.get("mode", "delta"))
            w = float(rule.get("weight", 0.0))
            if mode == "level":
                pts = w * v
            elif mode == "flag":
                pts = w if v else 0.0
            elif prev is None:
                pts = 0.0
            elif mode == "neg_delta":
                pts = w * max(0.0, prev - v)
            else:
                pts = w * max(0.0, v - prev)
            cap = rule.get("max_per_step")
            if cap is not None:
                pts = max(-abs(float(cap)), min(abs(float(cap)), pts))
            total += pts
        return total

    def _apply_activity_rules(self, raw: dict[str, Any], obj: str) -> tuple[float, float]:
        """The chosen activity's own rules: (points, unit reward). In unit mode one event / one second of a level counts +1 / -1."""
        rules = self.activity_rules
        if not rules:
            return 0.0, 0.0
        dts = max(self._last_dt, 1e-6)
        pts_total, unit = 0.0, 0.0
        for rule in rules:
            field = str(rule.get("field", ""))
            val = raw.get(field)
            if not field or val is None:
                continue
            try:
                v = float(val)
            except (TypeError, ValueError):
                v = 1.0 if val in (True, "true", "True") else 0.0
            prev = self._act_prev.get(field)
            self._act_prev[field] = v
            tasks, objs = rule.get("tasks"), rule.get("objectives")
            if (tasks and self.task not in tasks) or (objs and obj not in objs):
                continue
            mode = str(rule.get("mode", "delta"))
            w = float(rule.get("weight", 1.0))
            rate = False
            if mode == "level":
                pts, rate = w * v, True
            elif mode == "flag":
                pts, rate = (w if v else 0.0), True
            elif prev is None:
                pts = 0.0
            elif mode == "neg_delta":
                pts = w * max(0.0, prev - v)
            else:
                pts = w * max(0.0, v - prev)
            cap = rule.get("max_per_step")
            if cap is not None:
                pts = max(-abs(float(cap)), min(abs(float(cap)), pts))
            pts_total += pts
            if pts != 0.0:
                unit += (1.0 if pts > 0 else -1.0) * (dts if rate else 1.0)
        return pts_total, unit

    def _extra_signals(
        self, raw: dict[str, Any], obj: str, in_vehicle: bool, speed: float, hiding: bool
    ) -> tuple[float, dict[str, Any], bool]:
        """Rewards / punishments from the rich telemetry (RLTelemetry.cs). Returns (reward, info, busted)."""
        r = 0.0
        task = self.task

        # --- busted (arrested): the worst outcome of a police chase
        busted = bool(raw.get("is_busted", False))
        if busted:
            r -= 25.0

        # --- body / car in trouble
        if raw.get("on_fire", False) or raw.get("veh_on_fire", False):
            r -= 1.0
        if raw.get("is_ragdoll", False):
            r -= 0.2  # knocked down / tumbling
        if in_vehicle and (raw.get("veh_upside_down", False) or raw.get("veh_stuck_on_roof", False)):
            r -= 1.0

        # --- exploration: every new city district (zone) once per session
        zone = raw.get("zone")
        new_zone_name = ""
        if zone:
            if zone not in self.seen_zones:
                if self.seen_zones:  # the spawn district itself does not count
                    r += 3.0
                    new_zone_name = str(zone)
                self.seen_zones.add(str(zone))

        # --- headshot kills (style bonus, not while calm / driving task / ditching the police)
        hs = raw.get("headshot_kills")
        d_head = 0
        if hs is not None:
            hs = int(hs)
            if self.prev_headshots is not None:
                d_head = max(0, hs - self.prev_headshots)
            self.prev_headshots = hs
        hh = raw.get("headshot_hits")
        d_head_hits = 0
        if hh is not None:
            hh = int(hh)
            if self.prev_headshot_hits is not None:
                d_head_hits = max(0, hh - self.prev_headshot_hits)
            self.prev_headshot_hits = hh
        fighting = obj != "calm" and task in ("free", "foot")
        if fighting:
            r += 3.0 * d_head  # a head KILL pays +3 on top of the per-hit region points below

        # --- where the hit landed: different points for different body parts
        region_hits: dict[str, int] = {}
        region_r = 0.0
        for region, pts in self.HIT_REGION_POINTS.items():
            cur = raw.get(f"hits_{region}")
            if cur is None:
                continue
            cur = int(cur)
            prev = self.prev_region_hits.get(region)
            if prev is not None and cur > prev:
                region_hits[region] = cur - prev
                region_r += pts * (cur - prev)
            self.prev_region_hits[region] = cur
        if fighting:
            r += region_r

        # --- your own rules from custom_rewards.json (any telemetry field, hot-reloaded)
        custom_r = self._apply_custom_rules(raw, obj)
        r += custom_r
        act_pts, self._act_unit = self._apply_activity_rules(raw, obj)
        r += act_pts

        # --- careful driving (calm / drive task): no sliding, tailgating or near-misses with pedestrians
        if in_vehicle and (obj == "calm" or task == "drive"):
            lat = abs(float(raw.get("veh_lat_speed", 0.0) or 0.0))
            if lat > 4.0 and speed > 8.0:
                r -= min(0.5, 0.03 * (lat - 4.0))
            ahead = float(raw.get("traffic_ahead_dist", -1.0) or -1.0)
            if 0.0 <= ahead < 6.0 and speed > 15.0:
                r -= 0.15
            ped_ahead = float(raw.get("ped_ahead_dist", -1.0) or -1.0)
            if 0.0 <= ped_ahead < 8.0 and speed > 8.0:
                r -= 0.2

        # --- police: get away from the search area (distance to where the police think you are)
        wc = float(raw.get("wanted_center_dist", -1.0) or -1.0)
        if int(raw.get("wanted_level", 0) or 0) > 0 and wc >= 0.0:
            if self.prev_wanted_center is not None and task in ("evade", "free"):
                r += 0.05 * max(-3.0, min(3.0, wc - self.prev_wanted_center))
            self.prev_wanted_center = wc
        else:
            self.prev_wanted_center = None

        return r, {
            "busted": busted,
            "zones_visited": len(self.seen_zones),
            "new_zone": new_zone_name,
            "zone": zone or "",
            "headshots": hs if hs is not None else 0,
            "headshot_hits": hh if hh is not None else 0,
            "region_hits": region_hits,
            "custom_reward": round(custom_r, 3),
            "is_aircraft": bool(raw.get("is_aircraft", False)),
        }, busted

    def _now(self) -> float:
        return self._clock

    def advance_clock(self, seconds: float) -> None:
        """Manually advance the simulated game clock (used by tests / pauses)."""
        self._clock += max(0.0, float(seconds))

    def _refresh_objective(self) -> str:
        """Hot-reload objective mode from objective_file if present (an activity chosen on the Game PC locks it)."""
        lock = getattr(self, "objective_lock", None)
        if lock in VALID_OBJECTIVES:
            self.objective = lock
            return self.objective
        if self.objective_file is None or not self.objective_file.exists():
            return self.objective
        try:
            mtime = self.objective_file.stat().st_mtime
            if self._last_obj_mtime == mtime:
                return self.objective
            self._last_obj_mtime = mtime
            raw_text = self.objective_file.read_text(encoding="utf-8").strip()
            candidate = raw_text.lower()
            if raw_text.startswith("{"):
                parsed = json.loads(raw_text)
                if isinstance(parsed, dict):
                    candidate = str(parsed.get("objective", "")).strip().lower()
            if candidate in VALID_OBJECTIVES:
                self.objective = candidate
        except Exception:
            pass
        return self.objective

    def on_reset(self, raw: Optional[dict[str, Any]]) -> None:
        self._refresh_objective()
        self.prev_health = float(raw["body_health"]) if raw and "body_health" in raw else None
        self.prev_engine_health = float(raw["engine_health"]) if raw and "engine_health" in raw else None
        self.prev_wanted_level = int(raw.get("wanted_level", 0)) if raw else 0
        self.chase_peak_wanted = self.prev_wanted_level
        if raw and "peds_hit" in raw:
            self.prev_peds_hit = int(raw["peds_hit"])
        if raw and "kills" in raw:
            self.prev_kills = int(raw["kills"])
        if raw and "vehs_hit" in raw:
            self.prev_vehs_hit = int(raw["vehs_hit"])
        self.prev_steer = 0.0
        self.prev_cops_hit = int(raw.get("cops_hit", 0)) if raw and "cops_hit" in raw else None
        self.prev_cops_killed = int(raw.get("cops_killed", 0)) if raw and "cops_killed" in raw else None
        self.prev_player_health = float(raw["player_health"]) if raw and raw.get("player_health") is not None else None
        ncd = float(raw.get("nearest_cop_dist", -1.0) or -1.0) if raw else -1.0
        self.prev_cop_dist = ncd if ncd >= 0.0 else None
        self.prev_headshots = int(raw["headshot_kills"]) if raw and raw.get("headshot_kills") is not None else None
        self.prev_headshot_hits = int(raw["headshot_hits"]) if raw and raw.get("headshot_hits") is not None else None
        self.prev_region_hits = {
            reg: int(raw[f"hits_{reg}"]) for reg in self.HIT_REGION_POINTS if raw and raw.get(f"hits_{reg}") is not None
        }
        self._custom_prev = {}
        wcd = float(raw.get("wanted_center_dist", -1.0) or -1.0) if raw else -1.0
        self.prev_wanted_center = wcd if (raw and int(raw.get("wanted_level", 0) or 0) > 0 and wcd >= 0.0) else None
        self.aircraft_steps = 0
        self.prev_damage_dealt = float(raw["damage_dealt"]) if raw and raw.get("damage_dealt") is not None else None
        self.prev_hit_events = int(raw["hit_events"]) if raw and raw.get("hit_events") is not None else None
        self._stall_window.clear()
        self.stall_sec = 0.0
        self._progress_until = -1.0
        self.traffic_wait_sec = 0.0
        self.foot_move_steps = 0
        # spec scoring: a new episode starts from a clean slate (no half-finished burst, fresh counters baselines)
        self._run_active = False
        self._run_sec = 0.0
        self._slow_sec = 0.0
        self._foot_lump_next = self._foot_grace()
        self._no_hit_sec = 0.0
        self._pending_exit_r = 0.0
        self._sp_prev_hits = int(raw["hit_events"]) if raw and raw.get("hit_events") is not None else None
        self._sp_prev_kills = int(raw["kills"]) if raw and raw.get("kills") is not None else None
        self._sp_prev_peds = int(raw["peds_hit"]) if raw and raw.get("peds_hit") is not None else None
        self._last_wall = None  # the reset itself (seconds of scripted recovery) is not play time
        self._pos_history.clear()
        self._long_pos_history.clear()
        self._zone_camp_steps = 0
        self._zone_camp_sec = 0.0
        self.episode_start_pos = None
        self.episode_max_disp = 0.0
        if raw and raw.get("pos_x") is not None and raw.get("pos_y") is not None:
            px, py = float(raw["pos_x"]), float(raw["pos_y"])
            self._pos_history.append((px, py))
            self._long_pos_history.append((px, py))
            self.episode_start_pos = (px, py)
            cell = (int(math.floor(px / 10.0)), int(math.floor(py / 10.0)))
            if cell not in self._recent_cells:
                self._recent_cells.append(cell)
        self.pending_abandon = False
        self.offroad_steps = 0
        self.stuck_steps = 0
        self.episode_steps = 0
        self.swim_steps = 0
        self.on_foot_steps = 0
        self.continuous_drive_steps = 0
        self.was_in_vehicle = bool(raw.get("in_vehicle", True)) if raw else True
        self.veh_boarded_at = self._now() if self.was_in_vehicle else None
        self.veh_crash_count = 0
        self.veh_damage_cost = 0.0
        nv_init = raw.get("nearest_veh_dist", -1.0) if raw else -1.0
        self.prev_nearest_veh_dist = float(nv_init) if nv_init is not None and float(nv_init) >= 0.0 else None
        nr_init = raw.get("nearest_road_dist", -1.0) if raw else -1.0
        self.prev_nearest_road_dist = float(nr_init) if nr_init is not None and float(nr_init) >= 0.0 else None
        self._last_eval_ts = self._now()

    def consume_abandon_flag(self) -> bool:
        val = self.pending_abandon
        self.pending_abandon = False
        return val

    def _update_vehicle_switch_and_mastery(
        self, veh_id: int, engine_health: float, body_health: float
    ) -> float:
        """Reward switching after long use (>10m linear gain; <10m -10x..-1x penalty) & damage tiers."""
        if veh_id < 0:
            return 0.0
        now_ts = self._now()
        bonus = 0.0
        cur_hp = min(engine_health, body_health)
        if self.active_veh_id >= 0 and veh_id != self.active_veh_id:
            damage_used = max(0.0, self.active_veh_start_hp - self.active_veh_min_hp)
            elapsed_mins = (
                0.0
                if self.active_veh_entered_at is None
                else max(0.0, (now_ts - self.active_veh_entered_at) / self.switch_unit_sec)
            )
            if self.active_veh_steps >= 5:
                if elapsed_mins <= 10.0:
                    # 1m -> -10x, 2m -> -9x, ..., 10m -> -1x
                    freq_mult = -(11.0 - max(1.0, min(10.0, elapsed_mins)))
                else:
                    # After 10 mins, switch score increases linearly (+1x/min)
                    # (capped so waiting 40 minutes and swapping can't be farmed)
                    freq_mult = min(self.max_switch_bonus_mult, elapsed_mins - 10.0)
                bonus += 3.0 * (0.0 if (freq_mult < 0.0 and damage_used >= 200.0) else freq_mult)

            if self.active_veh_steps >= 10:
                damage_tier = max(1, math.ceil(damage_used / 200.0)) if damage_used > 0.0 else 1
                bonus += 3.0 * damage_tier
            if veh_id not in self.seen_veh_ids and (elapsed_mins > 10.0 or damage_used >= 200.0):
                bonus += 5.0
            self.seen_veh_ids.add(veh_id)
            self.active_veh_id = veh_id
            self.active_veh_start_hp = cur_hp
            self.active_veh_min_hp = cur_hp
            self.active_veh_steps = 1
            self.active_veh_entered_at = now_ts
            self.veh_crash_count = 0
            self.veh_damage_cost = 0.0
        elif self.active_veh_id < 0:
            self.seen_veh_ids.add(veh_id)
            self.active_veh_id = veh_id
            self.active_veh_start_hp = cur_hp
            self.active_veh_min_hp = cur_hp
            self.active_veh_steps = 1
            self.active_veh_entered_at = now_ts
        else:
            self.active_veh_min_hp = min(self.active_veh_min_hp, cur_hp)
            self.active_veh_steps += 1
        return bonus

    def _update_clean_endurance(
        self,
        speed: float,
        is_crash: bool,
        health_drop: float,
        eng_drop: float,
        clean_traffic: bool,
    ) -> float:
        """Reward keeping a vehicle undamaged over time (10m=1x, 20m=2x, 30m=3x)."""
        now_ts = self._now()
        dt = 0.05 if self._last_eval_ts is None else max(0.0, min(1.0, now_ts - self._last_eval_ts))
        self._last_eval_ts = now_ts

        if is_crash or health_drop > 1.0 or eng_drop > 5.0:
            self.clean_drive_sec = 0.0
            self.clean_milestone_tier = 0
            return 0.0

        if speed >= 1.5 and clean_traffic:
            self.clean_drive_sec += dt
            bonus = 0.05 * min(3.0, self.clean_drive_sec / max(60.0, self.clean_milestone_sec * 0.5))
            tier = int(self.clean_drive_sec // self.clean_milestone_sec)
            if tier > self.clean_milestone_tier:
                self.clean_milestone_tier = tier
                bonus += 15.0 * tier
            return bonus
        return 0.0

    def _evaluate_on_foot(
        self,
        raw: dict[str, Any],
        obj: str,
        px: Optional[float],
        py: Optional[float],
        truncated: bool,
    ) -> tuple[float, bool, bool, dict[str, Any]]:
        """Score continuous RL gameplay on foot (roaming, fighting, approaching & boarding vehicles)."""
        self.on_foot_steps += 1
        self.continuous_drive_steps = 0
        reward = 0.0
        now_ts = self._now()
        dt_foot = 0.05 if self._last_eval_ts is None else max(0.0, min(1.0, now_ts - self._last_eval_ts))
        self._last_eval_ts = now_ts
        self.on_foot_sec += dt_foot

        # On-foot budget (default 10 min of game time): nearly free to fight/explore inside the budget,
        # then an escalating penalty (up to ~-1.05/step after ~3 more minutes) pushes it to find a car.
        overdue_sec = self.on_foot_sec - self._foot_grace()
        if overdue_sec > 0.0:
            # linear: the longer on foot beyond the budget, the more it costs, until a vehicle is boarded
            reward -= 0.01 + min(self.ON_FOOT_MAX_PENALTY, self.ON_FOOT_SLOPE * overdue_sec)
        else:
            reward -= 0.01
        if self.task == "drive":
            reward -= 0.30  # drive task: being on foot is simply wrong, get a car now

        # Leaving the vehicle. Healthy car: heavy penalty right after boarding, fading linearly the longer the player
        # stayed. Smoking car: it is the right move, so it pays (more the worse the state).
        if self.was_in_vehicle:
            dwell = self.vehicle_dwell_sec()
            danger = self._vehicle_danger(self.prev_engine_health, self.prev_health)
            self.exit_info = {"exit_dwell_sec": round(dwell, 1), "exit_danger": round(danger, 2)}
            if self.spec_scoring:
                self._pending_exit_r = self._spec_exit_reward(dwell, danger)
                self.exit_info["exit_reward"] = round(self._pending_exit_r, 1)
                self._foot_lump_next = self._foot_grace()
            if self.task == "foot":
                pass  # the trainer asked the game to leave the car: not the driving agent's mistake
            elif danger > 0.0:
                reward += self.ESCAPE_BONUS_MIN + (self.ESCAPE_BONUS_MAX - self.ESCAPE_BONUS_MIN) * danger
                self.exit_info["escaped_damaged_vehicle"] = True
            else:
                pen = self.EXIT_PENALTY_MAX * max(0.0, 1.0 - dwell / self.EXIT_PENALTY_DECAY_SEC)
                reward -= pen
                self.exit_info["exit_penalty"] = round(pen, 1)
            self.was_in_vehicle = False
            self.veh_boarded_at = None

        peds_hit = int(raw.get("peds_hit", 0))
        kills = int(raw.get("kills", 0))
        vehs_hit = int(raw.get("vehs_hit", 0))
        delta_peds = 0 if self.prev_peds_hit is None else max(0, peds_hit - self.prev_peds_hit)
        delta_kills = 0 if self.prev_kills is None else max(0, kills - self.prev_kills)
        self.prev_peds_hit = peds_hit
        self.prev_kills = kills
        self.prev_vehs_hit = vehs_hit
        self.session_kills += delta_kills

        net_disp = None
        new_zone = False
        if px is not None and py is not None:
            if self.episode_start_pos is None:
                self.episode_start_pos = (px, py)
            travel = math.hypot(px - self.episode_start_pos[0], py - self.episode_start_pos[1])
            if travel > self.episode_max_disp:
                self.episode_max_disp = travel
            self._pos_history.append((px, py))
            self._long_pos_history.append((px, py))
            if len(self._pos_history) >= self._pos_history.maxlen:
                x0, y0 = self._pos_history[0]
                net_disp = math.hypot(px - x0, py - y0)
            cell = (int(math.floor(px / 10.0)), int(math.floor(py / 10.0)))
            if cell not in self._recent_cells:
                self._recent_cells.append(cell)
                new_zone = True
                self._zone_camp_steps = 0
                self._zone_camp_sec = 0.0
                reward += self.NEW_CELL_POINTS
            else:
                self._zone_camp_steps += 1
                self._zone_camp_sec += self._last_dt

        hiding_foot = bool(raw.get("stars_flashing", False)) and int(raw.get("wanted_level", 0) or 0) > 0
        cop_progress = int(raw.get("cops_hit", 0) or 0) > (self.prev_cops_hit or 0)
        stalled = self._stall_check(
            px, py,
            progress=(delta_peds > 0 or delta_kills > 0 or cop_progress),
            exempt=hiding_foot or bool(raw.get("entering_vehicle", False)),
        )
        stall_pen_applied = self._stall_penalty() if stalled else 0.0
        reward -= stall_pen_applied

        dt_foot_step = self._last_dt
        foot_moving = (net_disp is not None and net_disp >= 0.8) and not stalled and not raw.get("is_ragdoll", False)
        if foot_moving:
            ped_speed = raw.get("ped_speed")
            ped_speed = float(ped_speed) if ped_speed is not None else net_disp / max(1e-3, 19.0 * dt_foot_step)
            frac_foot = min(ped_speed, self.FOOT_FULL_SPEED) / self.FOOT_FULL_SPEED
            self.foot_move_steps += 1
            spotted_foot = int(raw.get("wanted_level", 0) or 0) > 0 and not bool(raw.get("stars_flashing", False))
            reward += self.PROGRESS_RATE * dt_foot_step * frac_foot * (4.0 / 3.0 if spotted_foot else 1.0) * (
                1.0 + min(0.5, self.foot_move_steps * dt_foot_step / 60.0)
            )
            self.stuck_steps = 0
        else:
            self.foot_move_steps = 0
        if foot_moving:
            pass
        elif hiding_foot:
            # Hiding from police on foot: standing still is the right move, not stalling
            self.stuck_steps = 0
            if net_disp is not None and net_disp < 0.8:
                reward += 0.35
        elif self._clock < self._progress_until:
            # Recently hit / killed someone: fighting in place is progress, not stalling
            self.stuck_steps = 0
        elif not bool(raw.get("entering_vehicle", False)) and (
            (net_disp is not None and net_disp < 0.8) or self._zone_camp_sec >= 7.0
        ):
            self.stuck_steps += 1
            # the larger of "stuck" and "stalled" applies, not both added together
            reward -= max(0.0, 0.25 * (1.0 + min(3.0, self.stuck_steps / 10.0)) - stall_pen_applied)

        nr_dist = float(raw.get("nearest_road_dist", -1.0))
        if nr_dist >= 0.0:
            if self.prev_nearest_road_dist is not None and nr_dist > 3.5:
                delta_r = max(-0.3, min(1.0, self.prev_nearest_road_dist - nr_dist))
                reward += 0.40 * delta_r
            self.prev_nearest_road_dist = nr_dist
        else:
            self.prev_nearest_road_dist = None

        nv_dist = float(raw.get("nearest_veh_dist", -1.0))
        if nv_dist >= 0.0:
            if self.prev_nearest_veh_dist is not None:
                delta_v = max(-0.4, min(1.2, self.prev_nearest_veh_dist - nv_dist))
                # Gentle pull toward cars inside the on-foot budget, full pull once overdue
                reward += (0.80 if overdue_sec > 0.0 else 0.20) * delta_v
            self.prev_nearest_veh_dist = nv_dist
        else:
            self.prev_nearest_veh_dist = None

        if obj == "calm":
            reward -= 15.0 * delta_peds + 25.0 * delta_kills
        elif obj == "rogue":
            kill_mult = 1.0 + min(3.0, self.session_kills * 0.25)
            reward += self._combat_scale() * (6.0 * delta_peds + 15.0 * kill_mult * delta_kills)
        else:
            kill_mult = 1.0 + min(2.0, self.session_kills * 0.20)
            reward += self._combat_scale() * (4.0 * delta_peds + 10.0 * kill_mult * delta_kills)

        wanted_level = int(raw.get("wanted_level", 0))
        if wanted_level > 0:
            self.chase_peak_wanted = max(self.chase_peak_wanted, wanted_level)
        escape_bonus_foot = 0.0
        if self.prev_wanted_level > 0 and wanted_level == 0:
            star_scale = 1.0 + 0.25 * max(0, self.chase_peak_wanted - 1)
            reward += 100.0 * star_scale
            escape_bonus_foot = 100.0 * star_scale
            self.chase_peak_wanted = 0
        self.prev_wanted_level = wanted_level

        police_r, police_info = self._police_and_combat(
            raw, obj, False, wanted_level, bool(raw.get("stars_flashing", False)), self._fire
        )
        reward += police_r
        extra_r, extra_info, busted_foot = self._extra_signals(raw, obj, False, 0.0, hiding_foot)
        reward += extra_r

        stall_term = self.stall_sec >= self.stall_terminate_sec
        stuck_term = self.stuck_steps >= 60
        if stall_term or stuck_term:
            reward -= 8.0  # forces a game reset: the server turns the character away from the wall
        term_foot = stuck_term or stall_term or busted_foot
        spec_info: dict[str, Any] = {}
        if self.spec_scoring:
            dts = self._last_dt
            ped_speed = raw.get("ped_speed")
            if ped_speed is None:
                ped_speed = (net_disp / max(1e-3, 19.0 * dts)) if net_disp is not None else 0.0
            hit_r, d_hits, d_kills = self._spec_hits(raw, obj, hiding_foot)
            r = hit_r
            u = self._u(hit_r)  # unit reward: +1 / -1 per component (see _u)
            # -1 per second on foot; running pays it back (+1/s after 5 s); stop-start shuffling is punished
            if self.task != "foot":
                r -= self.SPEC_FOOT_COST_PER_SEC * dts
                u -= dts
            mv = self._spec_movement(
                float(ped_speed), dts, blocked=stalled, exempt=hiding_foot or bool(raw.get("entering_vehicle", False)) or bool(raw.get("is_ragdoll", False)),
                idle_per_sec=0.0,
            )
            r += mv
            u += self._u(mv, rate=True)
            # after the free budget: -100, then -100 every minute (boarding a vehicle stops it)
            lump = 0.0
            while self.on_foot_sec >= self._foot_lump_next and self._foot_lump_next < 1.0e8:
                lump += self.SPEC_FOOT_LUMP
                self._foot_lump_next += self.SPEC_FOOT_LUMP_EVERY_SEC
            r -= lump
            if lump > 0.0:
                u -= 1.0
            # nobody hit for 30 s while on foot: -30
            if self._combat_scale() > 0.0 and not hiding_foot:
                self._no_hit_sec += dts
                if self._no_hit_sec >= self.SPEC_NO_HIT_SEC:
                    r -= self.SPEC_NO_HIT_PENALTY
                    u -= 1.0
                    self._no_hit_sec = 0.0
                    spec_info["no_hit_penalty"] = self.SPEC_NO_HIT_PENALTY
            r += self._pending_exit_r
            u += self._u(self._pending_exit_r)
            self._pending_exit_r = 0.0
            r += police_r + extra_r + escape_bonus_foot
            u += self._u(police_r + extra_r + escape_bonus_foot) + self._act_unit
            if stall_term or stuck_term:
                r -= self.SPEC_RESET_PENALTY
                u -= 1.0
            if busted_foot:
                r -= self.SPEC_BUSTED_PENALTY - 25.0  # _extra_signals already charged 25
                u -= 1.0
            reward = r
            spec_info.update({"spec": True, "unit_reward": round(u, 4), "foot_lump": lump, "hits_step": d_hits, "kills_step": d_kills, "run_sec": round(self._run_sec, 1)})
        info = {
            "telemetry_ok": True,
            "objective": obj,
            "in_vehicle": False,
            "is_dead": False,
            "is_swimming": False,
            "entering_vehicle": bool(raw.get("entering_vehicle", False)),
            "nearest_veh_dist": round(nv_dist, 2),
            "pos_x": round(px, 2) if px is not None else None,
            "pos_y": round(py, 2) if py is not None else None,
            "net_disp": round(net_disp, 2) if net_disp is not None else None,
            "max_disp": round(self.episode_max_disp, 2),
            "zone_camp": self._zone_camp_steps,
            "new_zone": new_zone,
            "stuck_steps": self.stuck_steps,
            "on_foot_steps": self.on_foot_steps,
            "on_foot_sec": round(self.on_foot_sec, 1),
            "wanted_level": wanted_level,
            "kills": self.session_kills,
            "peds_hit": peds_hit,
            "vehs_hit": vehs_hit,
            "unique_vehs": len(self.seen_veh_ids),
            "episode_steps": self.episode_steps,
            "stars_flashing": bool(raw.get("stars_flashing", False)),
            "stalled": stalled,
            "stall_sec": round(self.stall_sec, 1),
            "stuck": bool(stall_term or stuck_term),
            "raw": raw,
        }
        info.update(police_info)
        info.update(extra_info)
        info.update(spec_info)
        if self.exit_info:
            info.update(self.exit_info)
            self.exit_info = {}
        return float(reward), term_foot, truncated, info

    def evaluate(
        self, raw: Optional[dict[str, Any]], steering: float = 0.0, fire: float = -1.0
    ) -> tuple[float, bool, bool, dict[str, Any]]:
        obj = self._effective_objective(self._refresh_objective())
        self._fire = float(fire)
        self._clock += self._tick_dt()
        self.episode_steps += 1
        truncated = self.max_episode_steps > 0 and self.episode_steps >= self.max_episode_steps

        if not raw:
            return 0.0, False, truncated, {
                "telemetry_ok": False,
                "in_vehicle": None,
                "objective": obj,
                "episode_steps": self.episode_steps,
            }

        in_vehicle = bool(raw.get("in_vehicle", True))
        is_dead = bool(raw.get("is_dead", False))
        in_water = bool(raw.get("in_water", False))
        is_swimming = bool(raw.get("is_swimming", False))
        in_boat = bool(raw.get("in_boat", False))
        px_raw = raw.get("pos_x")
        py_raw = raw.get("pos_y")
        px = float(px_raw) if px_raw is not None else None
        py = float(py_raw) if py_raw is not None else None

        if is_dead or ((not in_vehicle and not is_swimming) and self.terminate_on_foot):
            # Penalize exiting/abandoning a healthy vehicle quickly after entering it
            now_exit = self._now()
            early_exit = (
                (not is_dead)
                and self.active_veh_entered_at is not None
                and ((now_exit - self.active_veh_entered_at) < 60.0 or self.episode_steps <= 60)
            )
            exit_reward = -(self.SPEC_DEATH_PENALTY if self.spec_scoring else self.DEATH_PENALTY) if is_dead else (-35.0 if early_exit else -15.0)
            if is_dead:
                # One death = one penalty. While the dead player waits for the respawn, every reset sees is_dead
                # again; charging -500 each time filled the replay buffer with 1-step -500 episodes.
                if getattr(self, "_death_charged", False):
                    exit_reward = 0.0
                self._death_charged = True
            self.pending_abandon = bool(is_dead)
            return exit_reward, True, truncated, {
                "telemetry_ok": True,
                "unit_reward": (-1.0 if is_dead and exit_reward != 0.0 else (-1.0 if exit_reward < 0.0 else 0.0)),
                "objective": obj,
                "in_vehicle": in_vehicle,
                "is_dead": is_dead,
                "is_swimming": is_swimming,
                "wanted_level": int(raw.get("wanted_level", 0)),
                "pos_x": round(px, 2) if px is not None else None,
                "pos_y": round(py, 2) if py is not None else None,
                "max_disp": round(self.episode_max_disp, 2),
                "kills": self.session_kills,
                "unique_vehs": len(self.seen_veh_ids),
                "episode_steps": self.episode_steps,
                "raw": raw,
            }

        self._death_charged = False  # alive again: the next death is charged once more
        if not in_vehicle and not is_swimming:
            return self._evaluate_on_foot(raw, obj, px, py, truncated)

        if not in_vehicle and is_swimming:
            self.swim_steps += 1
            swim_scale = 1.0 + min(4.0, self.swim_steps / 10.0)
            swim_reward = -0.5 * swim_scale
            term_swim = self.swim_steps >= 25
            if term_swim:
                swim_reward -= 10.0
                self.pending_abandon = True
            return float(swim_reward), term_swim, truncated, {
                "telemetry_ok": True,
                "objective": obj,
                "in_vehicle": False,
                "is_dead": False,
                "is_swimming": True,
                "in_water": in_water,
                "swim_steps": self.swim_steps,
                "pos_x": round(px, 2) if px is not None else None,
                "pos_y": round(py, 2) if py is not None else None,
                "kills": self.session_kills,
                "unique_vehs": len(self.seen_veh_ids),
                "episode_steps": self.episode_steps,
                "raw": raw,
            }

        if bool(raw.get("is_aircraft", False)):
            # Flying is not trained yet: road / speed rewards make no sense in the air. Small penalty, then ask the
            # game PC to bail out (pending_abandon) by ending the episode.
            self.aircraft_steps += 1
            air_reward = -0.3
            air_term = self.aircraft_steps >= 40
            if air_term:
                air_reward -= 5.0
                self.pending_abandon = True
            return float(air_reward), air_term, truncated, {
                "telemetry_ok": True,
                "objective": obj,
                "in_vehicle": True,
                "is_aircraft": True,
                "aircraft_steps": self.aircraft_steps,
                "pending_abandon": self.pending_abandon,
                "wanted_level": int(raw.get("wanted_level", 0) or 0),
                "kills": self.session_kills,
                "unique_vehs": len(self.seen_veh_ids),
                "episode_steps": self.episode_steps,
                "raw": raw,
            }

        speed = float(raw.get("speed", 0.0))
        road_dist = float(raw.get("road_dist", 0.0))
        on_road = bool(raw.get("on_road", False))
        heading_diff = float(raw.get("heading_diff", 0.0))
        crashed_flag = bool(raw.get("crashed", False))
        body_health = float(raw.get("body_health", 1000.0))
        engine_health = float(raw.get("engine_health", 1000.0))
        is_driveable = bool(raw.get("is_driveable", True))
        wanted_level = int(raw.get("wanted_level", 0))
        stars_flashing = bool(raw.get("stars_flashing", False))
        veh_id = int(raw.get("veh_id", -1))

        peds_hit = int(raw.get("peds_hit", 0))
        kills = int(raw.get("kills", 0))
        vehs_hit = int(raw.get("vehs_hit", 0))
        delta_peds = 0 if self.prev_peds_hit is None else max(0, peds_hit - self.prev_peds_hit)
        delta_kills = 0 if self.prev_kills is None else max(0, kills - self.prev_kills)
        delta_vehs = 0 if self.prev_vehs_hit is None else max(0, vehs_hit - self.prev_vehs_hit)
        self.prev_peds_hit = peds_hit
        self.prev_kills = kills
        self.prev_vehs_hit = vehs_hit
        self.session_kills += delta_kills

        health_drop = 0.0 if self.prev_health is None else max(0.0, self.prev_health - body_health)
        eng_drop = 0.0 if self.prev_engine_health is None else max(0.0, self.prev_engine_health - engine_health)
        if wanted_level > 0:
            self.chase_peak_wanted = max(self.chase_peak_wanted, wanted_level)
        escaped_police = self.prev_wanted_level > 0 and wanted_level == 0
        self.prev_health = body_health
        self.prev_engine_health = engine_health
        self.prev_wanted_level = wanted_level

        in_grace = self.episode_steps <= self.grace_steps
        damage_crash = (health_drop > 1.0) or (eng_drop > 5.0)
        hard_impact = crashed_flag and (damage_crash or speed >= 5.0)
        minor_tap = crashed_flag and not hard_impact
        is_crash = (not in_grace) and (hard_impact or damage_crash)
        is_wrecked = (not is_driveable) or (engine_health < self.min_engine_health) or (body_health < self.min_body_health)

        net_disp = None
        long_disp = None
        new_zone = False
        if px is not None and py is not None:
            if self.episode_start_pos is None:
                self.episode_start_pos = (px, py)
            travel = math.hypot(px - self.episode_start_pos[0], py - self.episode_start_pos[1])
            if travel > self.episode_max_disp:
                self.episode_max_disp = travel
            self._pos_history.append((px, py))
            self._long_pos_history.append((px, py))
            if len(self._pos_history) >= self._pos_history.maxlen:
                x0, y0 = self._pos_history[0]
                net_disp = math.hypot(px - x0, py - y0)
            if len(self._long_pos_history) >= self._long_pos_history.maxlen:
                lx0, ly0 = self._long_pos_history[0]
                long_disp = math.hypot(px - lx0, py - ly0)
            cell = (int(math.floor(px / 10.0)), int(math.floor(py / 10.0)))
            if cell not in self._recent_cells:
                self._recent_cells.append(cell)
                new_zone = True
                self._zone_camp_steps = 0
                self._zone_camp_sec = 0.0
            else:
                self._zone_camp_steps += 1
                self._zone_camp_sec += self._last_dt

        hiding_unseen = wanted_level > 0 and stars_flashing
        spotted_wanted = wanted_level > 0 and not stars_flashing
        traffic_ahead = float(raw.get("traffic_ahead_dist", -1.0) or -1.0)
        if on_road and speed < 1.5 and 0.0 <= traffic_ahead < 8.0 and self.traffic_wait_sec < 40.0:
            self.traffic_wait_sec += self._last_dt
            blocked_by_traffic = True  # queued behind another vehicle / red light
        else:
            blocked_by_traffic = False
            if speed >= 1.5 or not (0.0 <= traffic_ahead < 8.0):
                self.traffic_wait_sec = 0.0

        circling_in_place = (long_disp is not None and long_disp < 8.0) or (self._zone_camp_sec >= 7.0)
        not_moving = (speed < 1.5) or (net_disp is not None and net_disp < 2.5) or circling_in_place
        if not not_moving and not circling_in_place and self.episode_max_disp >= 10.0:
            self.trapped_resets = 0
            self.stuck_anchor_pos = None

        alignment = abs(math.cos(math.radians(heading_diff)))  # either lane direction is fine
        speed_weight = 0.40 if spotted_wanted else 0.30
        cramped = (net_disp is not None and net_disp < 2.5) or (long_disp is not None and long_disp < 8.0) or (self._zone_camp_sec >= 5.0)
        fwd_speed = raw.get("veh_fwd_speed")
        reversing = fwd_speed is not None and float(fwd_speed) < -0.5
        effective_speed = 0.0 if (cramped or reversing) else speed
        dt = self._last_dt
        frac = min(effective_speed, self.CAR_FULL_SPEED) / self.CAR_FULL_SPEED
        chase_mult = 4.0 / 3.0 if spotted_wanted else 1.0  # being chased pays more for getting away (same on foot)
        reward = float(self.PROGRESS_RATE * dt * frac * alignment * chase_mult)

        # Keeping it up: up to +50% after 30 s of non-stop movement (same rule on foot)
        if effective_speed >= 2.0 and alignment > 0.0:
            self.continuous_drive_steps += 1
            reward += self.PROGRESS_RATE * dt * frac * chase_mult * min(0.5, self.continuous_drive_steps * dt / 60.0)
        else:
            self.continuous_drive_steps = 0

        if new_zone and not hiding_unseen:
            # a car crosses 10 m cells faster than a runner: pay per cell scaled so points per SECOND match on foot
            reward += self.NEW_CELL_POINTS * self.FOOT_FULL_SPEED / self.CAR_FULL_SPEED
        elif not hiding_unseen and not blocked_by_traffic and self._zone_camp_sec >= 5.0:
            zone_scale = 1.0 + min(4.0, (self._zone_camp_sec - 5.0) / 1.2)
            reward -= 0.25 * zone_scale

        steer_delta = abs(float(steering) - self.prev_steer)
        self.prev_steer = float(steering)
        if effective_speed > 3.0:
            reward -= 0.05 * steer_delta

        # 5x police escape bonus scaled by peak wanted stars
        if escaped_police:
            star_scale = 1.0 + 0.25 * max(0, self.chase_peak_wanted - 1)
            reward += 100.0 * star_scale
            self.chase_peak_wanted = 0

        # Vehicle boarding (faster boarding gives higher points) & switching reward
        if not self.was_in_vehicle:
            self.veh_boarded_at = self._now()
            self.veh_crash_count = 0
            self.veh_damage_cost = 0.0
            self._foot_lump_next = self._foot_grace()
            self._no_hit_sec = 0.0
            self._run_active = False
            self._run_sec = 0.0
        if not self.was_in_vehicle and self.on_foot_steps > 0:
            # Boarding is worth 15; once past the on-foot budget it grows to 35 (+0.2/s overdue)
            over_board = max(0.0, self.on_foot_sec - self._foot_grace())
            reward += -10.0 if self.task == "foot" else min(35.0, 15.0 + 0.2 * over_board)
            self.on_foot_steps = 0
            self.prev_nearest_veh_dist = None
            self.prev_nearest_road_dist = None
        self.on_foot_sec = 0.0
        self.was_in_vehicle = True
        reward += self._update_vehicle_switch_and_mastery(veh_id, engine_health, body_health)

        # Undamaged endurance streak (10m=1x, 20m=2x, 30m=3x)
        reward += self._update_clean_endurance(
            speed=speed,
            is_crash=is_crash,
            health_drop=health_drop,
            eng_drop=eng_drop,
            clean_traffic=(delta_vehs == 0 and delta_peds == 0),
        )

        # Boat vs water handling
        off_road = (not on_road) or (road_dist > 5.0)
        if in_boat:
            self.boat_steps += 1
            self.swim_steps = 0
            self.offroad_steps = 0
            boat_scale = 1.0 + min(3.0, self.boat_steps / 50.0)
            reward += 0.30 * boat_scale
        elif in_water:
            self.swim_steps += 1
            water_scale = 1.0 + min(4.0, self.swim_steps / 10.0)
            reward -= 1.0 * water_scale
        else:
            self.swim_steps = 0
            if hiding_unseen:
                if speed < 2.0:
                    reward += 0.35
                self.offroad_steps = 0
            elif off_road:
                self.offroad_steps += 1
                if obj == "calm":
                    reward -= 1.25
                elif obj == "balanced":
                    reward -= 0.25
            else:
                self.offroad_steps = 0
                if effective_speed >= 4.0 and alignment > 0.65:
                    pass  # parity: no extra pay just for sitting in a car (leaving the road is still punished)

        # Objective-specific pedestrian & traffic combat/peaceful shaping
        if obj == "calm":
            reward -= 15.0 * delta_peds + 25.0 * delta_kills + 6.0 * delta_vehs
            if effective_speed >= 4.0 and delta_vehs == 0 and delta_peds == 0 and not is_crash:
                pass  # parity: calm style is enforced by the hit / crash penalties, not by a driving-only bonus
        elif obj == "rogue":
            kill_mult = 1.0 + min(3.0, self.session_kills * 0.25)
            reward += self._combat_scale() * (5.0 * delta_peds + 10.0 * kill_mult * delta_kills)
        else:
            kill_mult = 1.0 + min(2.0, self.session_kills * 0.20)
            reward += self._combat_scale() * (2.0 * delta_peds + 5.0 * kill_mult * delta_kills)

        police_r, police_info = self._police_and_combat(raw, obj, True, wanted_level, stars_flashing, self._fire)
        reward += police_r
        if self.task == "foot":
            reward -= 0.5  # foot-only command: sitting in a vehicle is wrong
        escape_bonus_veh = 100.0 * (1.0 + 0.25 * max(0, self.chase_peak_wanted - 1)) if escaped_police else 0.0

        extra_r, extra_info, busted_veh = self._extra_signals(raw, obj, True, speed, hiding_unseen)
        reward += extra_r

        terminated = busted_veh
        if (not in_grace) and minor_tap:
            reward -= 2.5 if obj == "calm" else 1.0
        danger = self._vehicle_danger(engine_health, body_health)
        if is_crash:
            self.veh_crash_count += 1
        on_fire_now = bool(raw.get("veh_on_fire", False)) or engine_health <= 0.0
        if self.agent_controls_exit:
            # The agent can climb out, so a crash no longer ends the episode: damage is punished as it happens,
            # smoking every step, fire harder, and death (-50) is what waits for a player who never leaves.
            dmg_cost = self.VEH_DAMAGE_COST * (health_drop + eng_drop) + (2.0 if is_crash else 0.0)
            reward -= dmg_cost
            self.veh_damage_cost += dmg_cost
            if danger > 0.0:
                reward -= self.SMOKE_STEP_PENALTY + 2.0 * danger
            if on_fire_now:
                reward -= self.BURN_STEP_PENALTY
        elif is_crash or is_wrecked:
            reward -= 15.0 if obj == "calm" else 10.0
            if self.terminate_on_crash or is_wrecked:
                terminated = True

        if self.terminate_offroad_steps > 0 and self.offroad_steps >= self.terminate_offroad_steps:
            reward -= 5.0
            terminated = True

        is_stuck = False
        stuck_pen_applied = 0.0
        if hiding_unseen:
            self.stuck_steps = 0
        elif (not in_grace) and not_moving and not blocked_by_traffic:
            self.stuck_steps += 1
            stall_scale = 1.0 + min(4.0, self.stuck_steps / 5.0)
            base_stall = 0.6 if spotted_wanted else 0.3
            stuck_pen_applied = base_stall * stall_scale
            reward -= stuck_pen_applied
            if self.terminate_stuck_steps > 0 and self.stuck_steps >= self.terminate_stuck_steps:
                reward -= 8.0
                terminated = True
                is_stuck = True
        else:
            self.stuck_steps = 0

        stalled_v = self._stall_check(
            px, py,
            progress=(delta_peds > 0 or delta_kills > 0),
            exempt=hiding_unseen or in_boat or in_water or blocked_by_traffic,
        )
        if stalled_v and not in_grace:
            # the larger of "stuck" and "stalled" applies, not both added together
            reward -= max(0.0, self._stall_penalty() - stuck_pen_applied)
            if self.stall_sec >= self.stall_terminate_sec:
                reward -= 8.0
                terminated = True
                is_stuck = True

        if is_wrecked and not self.agent_controls_exit:
            self.pending_abandon = True
        elif terminated and (is_stuck or self.episode_max_disp < 3.0):
            if px is not None and py is not None:
                if (
                    self.stuck_anchor_pos is None
                    or self.episode_max_disp >= 2.0
                    or math.hypot(px - self.stuck_anchor_pos[0], py - self.stuck_anchor_pos[1]) >= 2.0
                ):
                    self.stuck_anchor_pos = (px, py)
                    self.trapped_resets = 1
                else:
                    self.trapped_resets += 1
            else:
                self.trapped_resets += 1
            if self.trapped_resets >= self.abandon_after_resets:
                self.pending_abandon = True
                self.trapped_resets = 0
                self.stuck_anchor_pos = None

        spec_info: dict[str, Any] = {}
        if self.spec_scoring:
            dts = self._last_dt
            hit_r, d_hits, d_kills = self._spec_hits(raw, obj, hiding_unseen)
            r = hit_r
            u = self._u(hit_r)
            reversing_now = reversing
            mv = self._spec_movement(
                0.0 if reversing_now else speed, dts,
                blocked=bool(stalled_v),
                exempt=hiding_unseen or blocked_by_traffic or in_water,
                idle_per_sec=self.SPEC_IDLE_VEHICLE_PER_SEC,
            )
            r += mv
            u += self._u(mv, rate=True)
            quality = self._spec_driving_quality(
                obj, 0.0 if reversing_now else speed, on_road, road_dist, heading_diff,
                exempt=hiding_unseen or blocked_by_traffic or in_water or in_boat,
            )
            r += quality * dts
            u += self._u(quality * dts, rate=True)
            if is_crash:
                r -= self.SPEC_VEH_HIT_PENALTY  # every hit on the vehicle: -10
                u -= 1.0
            elif minor_tap and not in_grace:
                r -= self.SPEC_VEH_TAP_PENALTY
                u -= 1.0
            if danger > 0.0:
                r -= (self.SPEC_SMOKE_PER_SEC + 3.0 * danger) * dts
                u -= dts
            if on_fire_now:
                r -= self.SPEC_BURN_PER_SEC * dts
                u -= dts
            if self.task == "foot":
                r -= 2.0 * dts  # foot-only command: sitting in a vehicle is wrong
                u -= dts
            r += police_r + extra_r + escape_bonus_veh
            u += self._u(police_r + extra_r + escape_bonus_veh) + self._act_unit
            if is_stuck:
                r -= self.SPEC_RESET_PENALTY
                u -= 1.0
            if busted_veh:
                r -= self.SPEC_BUSTED_PENALTY - 25.0
                u -= 1.0
            reward = r
            spec_info.update({"spec": True, "drive_quality": round(quality, 3), "unit_reward": round(u, 4), "hits_step": d_hits, "kills_step": d_kills, "run_sec": round(self._run_sec, 1)})
        info = {
            "telemetry_ok": True,
            "objective": obj,
            "speed": round(speed, 3),
            "net_disp": round(net_disp, 2) if net_disp is not None else None,
            "max_disp": round(self.episode_max_disp, 2),
            "long_disp": round(long_disp, 2) if long_disp is not None else None,
            "zone_camp": self._zone_camp_steps,
            "new_zone": new_zone,
            "pos_x": round(px, 2) if px is not None else None,
            "pos_y": round(py, 2) if py is not None else None,
            "trapped_resets": self.trapped_resets,
            "pending_abandon": self.pending_abandon,
            "road_dist": round(road_dist, 3),
            "on_road": on_road,
            "heading_diff": round(heading_diff, 2),
            "crashed": is_crash,
            "wrecked": is_wrecked,
            "vehicle_danger": round(danger, 2),
            "veh_crashes": self.veh_crash_count,
            "veh_punishment": round(self.veh_damage_cost, 1),
            "stuck": is_stuck,
            "stalled": stalled_v,
            "blocked_by_traffic": blocked_by_traffic,
            "stall_sec": round(self.stall_sec, 1),
            "stuck_steps": self.stuck_steps,
            "hiding_unseen": hiding_unseen,
            "escaped_police": escaped_police,
            "body_health": round(body_health, 1),
            "engine_health": round(engine_health, 1),
            "wanted_level": wanted_level,
            "stars_flashing": stars_flashing,
            "in_vehicle": in_vehicle,
            "veh_id": veh_id,
            "unique_vehs": len(self.seen_veh_ids),
            "kills": self.session_kills,
            "peds_hit": peds_hit,
            "vehs_hit": vehs_hit,
            "clean_drive_sec": round(self.clean_drive_sec, 1),
            "continuous_drive_steps": self.continuous_drive_steps,
            "in_boat": in_boat,
            "is_swimming": is_swimming,
            "in_water": in_water,
            "boat_steps": self.boat_steps,
            "swim_steps": self.swim_steps,
            "offroad_steps": self.offroad_steps,
            "episode_steps": self.episode_steps,
            "raw": raw,
        }
        info.update(police_info)
        info.update(extra_info)
        info.update(spec_info)
        return float(reward), terminated, truncated, info
