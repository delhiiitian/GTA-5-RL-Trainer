"""The reward matrix: every telemetry value is a row, every activity a column, a cell is a signed weight."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from compute_brain.reward_matrix import DEFAULT_COLUMNS, ROW_BY_KEY, ROWS, RewardMatrix
from shared.telemetry_schema import FIELDS

CAR = {"in_vehicle": True, "speed": 9.72, "road_dist": 0.5, "on_road": True, "heading_diff": 0.0, "body_health": 1000.0, "engine_health": 1000.0,
       "is_driveable": True, "player_health": 200.0, "wanted_level": 0, "peds_hit": 0, "kills": 0, "hit_events": 0, "zone": "A"}
FOOT = {"in_vehicle": False, "speed": 4.0, "ped_speed": 4.0, "player_health": 200.0, "wanted_level": 0, "peds_hit": 0, "kills": 0, "hit_events": 0, "zone": "A"}


def _run(m: RewardMatrix, column: str, frames: list[dict], dt: float = 1.0) -> list[float]:
    m.reset()
    return [m.evaluate(f, column, dt)[0] for f in frames]


def test_every_telemetry_value_is_a_row_and_every_default_weight_points_at_a_real_row() -> None:
    fields = {r.field for r in ROWS}
    missing = [f for f in FIELDS if f not in fields]
    assert not missing, f"telemetry values without a row in the matrix: {missing}"
    for col, weights in DEFAULT_COLUMNS.items():
        for key in weights:
            assert key in ROW_BY_KEY, f"{col}: unknown row {key}"
    assert len(ROWS) >= 120 and len({r.key for r in ROWS}) == len(ROWS)


def test_the_speed_example_from_the_design_talk() -> None:
    m = RewardMatrix()
    m.reset()
    m.evaluate(CAR, "drive_calm", 1.0)
    _, parts = m.evaluate(CAR, "drive_calm", 1.0)
    assert parts["speed_kmh"] == pytest.approx(0.5 * 35.0 / 100.0, abs=0.003)  # +0.5 x (35 km/h / 100) = 0.175 per second
    fast = {**CAR, "speed": 19.44}  # 70 km/h
    _, parts2 = m.evaluate(fast, "drive_calm", 1.0)
    assert parts2["speed_kmh"] == pytest.approx(0.35, abs=0.005) and parts2["speed_kmh"] > parts["speed_kmh"]  # faster = more
    slow = {**CAR, "speed": 1.0}
    assert m.evaluate(slow, "drive_calm", 1.0)[1]["speed_kmh"] < parts["speed_kmh"]  # slower = less


def test_calm_driving_cares_about_driving_only_and_rogue_pays_for_speed_and_hurting_people() -> None:
    m = RewardMatrix()
    hurt = [CAR, {**CAR, "peds_hit": 1, "kills": 1, "hit_events": 2}]
    calm = _run(m, "drive_calm", hurt)
    rogue = _run(m, "drive_rogue", hurt)
    assert calm[1] < calm[0] - 1.0  # running somebody over is clearly negative in calm driving
    assert rogue[1] > rogue[0] + 1.0  # and clearly positive in rogue
    w = m.weights_for("drive_calm")
    assert w.get("hits_head", 0) == 0 and w.get("shots_fired", 0) == 0 and w.get("new_zone", 0) == 0  # combat / exploration rows are off
    off = {**CAR, "on_road": False, "road_dist": 30.0}  # off the road: punished in calm, ignored in rogue
    assert _run(m, "drive_calm", [off, off])[1] < _run(m, "drive_calm", [CAR, CAR])[1] - 0.5
    parts_rogue = m.evaluate(off, "drive_rogue", 1.0)[1]
    assert "off_road" not in parts_rogue and "road_centre" not in parts_rogue
    near = m.evaluate({**CAR, "road_dist": 0.5}, "drive_calm", 1.0)[1]["road_centre"]
    far = m.evaluate({**CAR, "road_dist": 4.0}, "drive_calm", 1.0)[1]["road_centre"]
    assert near > far > 0.0  # on the road centre pays, the further away the less


def test_crash_stuck_and_death_are_negative_and_a_crash_is_minus_half() -> None:
    m = RewardMatrix()
    m.reset()
    m.evaluate(CAR, "drive_calm", 1.0)
    _, parts = m.evaluate({**CAR, "crashed": True, "body_health": 700.0}, "drive_calm", 1.0)
    assert parts["crash"] == pytest.approx(-0.5) and parts["vehicle_damage"] < 0  # crash -0.5, damage on top
    stuck = {**CAR, "speed": 0.0}
    vals = [m.evaluate(stuck, "drive_calm", 1.0)[1].get("stuck_time", 0.0) for _ in range(6)]
    assert vals[-1] < vals[1] < 0  # standing stuck costs more the longer it lasts
    m.reset()
    m.evaluate(FOOT, "run_explore", 1.0)
    assert m.evaluate({**FOOT, "is_dead": True}, "run_explore", 1.0)[1]["dead"] == pytest.approx(-1.0)  # ALL: death is negative everywhere


def test_swimming_and_police_stars_get_worse_the_longer_and_the_higher() -> None:
    m = RewardMatrix()
    swim = {**FOOT, "in_water": True, "is_swimming": True}
    s = _run(m, "run_explore", [swim] * 8)
    assert s[-1] < s[1] < 0  # the longer in the water the more negative per second

    def chase(stars: int) -> list[dict]:
        return [{**FOOT, "wanted_level": stars}] * 6

    one, five = _run(m, "mix", chase(1)), _run(m, "mix", chase(5))
    assert five[-1] < one[-1] < 0 and one[-1] < one[0]  # more stars worse, a longer chase worse
    assert _run(m, "evade_police", chase(3))[-1] < _run(m, "mix", chase(3))[-1]  # evading is stricter about stars


def test_activity_cell_overrides_all_and_blank_inherits(tmp_path: Path) -> None:
    m = RewardMatrix(tmp_path / "reward_matrix.csv")
    assert m.weights_for("run_explore")["dead"] == -1.0  # inherited from ALL
    m.columns["run_explore"]["dead"] = 0.0  # an explicit 0 switches the ALL row off for this activity
    assert m.weights_for("run_explore")["dead"] == 0.0 and m.weights_for("drive_calm")["dead"] == -1.0


def test_foot_and_vehicle_rows_are_gated_by_context() -> None:
    m = RewardMatrix()
    _, on_foot = m.evaluate({**FOOT, "road_dist": 0.0, "on_road": True}, "drive_calm", 1.0)
    assert "road_centre" not in on_foot and "speed_kmh" not in on_foot  # vehicle rows never count on foot
    _, in_car = m.evaluate({**CAR, "ped_speed": 6.0}, "run_explore", 1.0)
    assert "ped_speed" not in in_car  # foot rows never count in a car


def test_csv_is_the_editable_source_hot_reloaded_with_new_rows_and_columns(tmp_path: Path) -> None:
    path = tmp_path / "reward_matrix.csv"
    m = RewardMatrix(path)
    assert path.exists() and "speed_kmh" in path.read_text(encoding="utf-8")
    assert m.ensure_column("Night Racing", "drive_rogue") is True and m.ensure_column("night_racing") is False  # a new activity: a new column
    assert m.weights_for("night_racing")["speed_kmh"] == m.weights_for("drive_rogue")["speed_kmh"]  # starts as a copy of its parent
    import csv

    with path.open(encoding="utf-8", newline="") as fp:
        table = list(csv.reader(fp))
    head = table[0]
    col = head.index("night_racing")
    for row in table[1:]:
        if row[0] == "speed_kmh":
            row[col] = "1.5"  # edit a cell like in a spreadsheet
    new_row = ["x_ped_money", "x_ped_money", "any", "up", "lin", "100", "3", "money picked up"] + [""] * (len(head) - 8)
    new_row[col] = "0.8"  # a brand new row for a value you added with telemetry_extra.txt
    table.append(new_row)
    with path.open("w", encoding="utf-8", newline="") as fp:
        csv.writer(fp).writerows(table)
    os.utime(path, (time.time() + 5, time.time() + 5))
    m.reload_if_changed()
    assert m.weights_for("night_racing")["speed_kmh"] == 1.5
    assert "x_ped_money" in {r.key for r in m.rows}
    m.reset()
    m.evaluate({**CAR, "x_ped_money": 0.0}, "night_racing", 1.0)
    _, parts = m.evaluate({**CAR, "x_ped_money": 200.0}, "night_racing", 1.0)
    assert parts["x_ped_money"] == pytest.approx(0.8 * 2.0, abs=0.01)  # +200 money / 100 = 2.0 units x 0.8


def test_events_exploration_boarding_and_police_escape() -> None:
    m = RewardMatrix()
    m.reset()
    m.evaluate({**FOOT, "zone": "A"}, "find_a_vehicle", 1.0)
    _, p = m.evaluate({**CAR, "zone": "A"}, "find_a_vehicle", 1.0)
    assert p["enter_vehicle"] == pytest.approx(2.0)  # boarding a vehicle in "find a vehicle"
    m.reset()
    m.evaluate({**FOOT, "zone": "A"}, "run_explore", 1.0)
    _, p = m.evaluate({**FOOT, "zone": "B"}, "run_explore", 1.0)
    assert p["new_zone"] == pytest.approx(1.0)
    _, p = m.evaluate({**FOOT, "zone": "B"}, "run_explore", 1.0)
    assert "new_zone" not in p  # only once per district
    m.reset()
    m.evaluate({**FOOT, "wanted_level": 3}, "evade_police", 1.0)
    _, p = m.evaluate({**FOOT, "wanted_level": 0}, "evade_police", 1.0)
    assert p["escaped_police"] == pytest.approx(3.0)


def test_leaving_a_vehicle_soon_after_boarding_costs_more_than_after_a_long_drive() -> None:
    m = RewardMatrix()

    def exit_cost(seconds_in_car: int) -> float:
        m.reset()
        m.evaluate(FOOT, "drive_calm", 1.0)
        for _ in range(seconds_in_car):
            m.evaluate(CAR, "drive_calm", 1.0)
        return m.evaluate(FOOT, "drive_calm", 1.0)[1].get("exit_early", 0.0)

    assert exit_cost(2) < exit_cost(150) < 0 and exit_cost(400) == 0.0


def test_markdown_export_lists_every_row() -> None:
    md = RewardMatrix().to_markdown()
    for r in ROWS:
        assert f"`{r.key}`" in md
    assert "drive_calm" in md and "| `speed_kmh` |" in md


# ---------------------------------------------------------------- shooting accuracy: a shot into a wall costs, a shot into a person or a car pays
def _shoot_run(column: str, steps: list[dict]) -> list[tuple[float, dict]]:
    m = RewardMatrix()
    m.reset()
    base = {**FOOT, "shots_fired": 0, "hit_events": 0, "veh_hit_events": 0, "veh_damage_dealt": 0}
    out = []
    for i, st in enumerate([{}] + steps):
        out.append(m.evaluate({**base, **st}, column, 1.0))
    return out[1:]


def test_shooting_at_nothing_is_a_penalty_and_hitting_a_person_or_a_vehicle_is_a_reward() -> None:
    miss = _shoot_run("shoot_practice", [{"shots_fired": 1}])[0]  # a shot, nothing damaged
    assert miss[1]["shots_missed"] == pytest.approx(-0.25) and miss[0] < 0
    ped = _shoot_run("shoot_practice", [{"shots_fired": 1, "hit_events": 1}])[0]  # a shot that hurt a person
    assert "shots_missed" not in ped[1] and ped[1]["hit_events"] > 0 and ped[0] > 0.3
    car = _shoot_run("shoot_practice", [{"shots_fired": 1, "veh_hit_events": 1, "veh_damage_dealt": 300}])[0]  # a shot that damaged a car
    assert "shots_missed" not in car[1] and car[1]["veh_hit_events"] == pytest.approx(0.1) and car[1]["veh_damage_dealt"] == pytest.approx(0.024)
    assert car[0] > 0 and ped[0] > car[0] > miss[0]
    # three shots, only one lands: two are charged
    mixed = _shoot_run("shoot_practice", [{"shots_fired": 3, "hit_events": 1}])[0]
    assert mixed[1]["shots_missed"] == pytest.approx(-0.25 * (1.0 + 1.25))  # two misses in a row: 1x then 1.25x


def test_a_hit_reported_one_decision_after_its_shot_is_not_charged_as_a_miss() -> None:
    steps = _shoot_run("shoot_practice", [{"shots_fired": 1}, {"shots_fired": 1, "hit_events": 1}])
    # step 1: the shot is charged (the hit is not known yet); step 2: the hit arrives, its credit forgives nothing extra but is not charged again
    assert steps[0][1]["shots_missed"] == pytest.approx(-0.25)
    second = steps[1][1]
    assert "shots_missed" not in second and second["hit_events"] > 0


def test_other_activities_treat_shots_by_their_own_rules() -> None:
    m = RewardMatrix()
    assert m.weights_for("fight_bare_hands")["shots_missed"] < m.weights_for("shoot_practice")["shots_missed"] < 0  # bare hands: never shoot
    assert m.weights_for("drive_calm")["veh_hit_events"] < 0  # calm: damaging vehicles is wrong
    assert m.weights_for("shoot_practice")["veh_hit_events"] > 0


def test_swinging_at_nothing_costs_and_a_swing_that_lands_pays() -> None:
    def run(steps: list[dict]):
        m = RewardMatrix()
        m.reset()
        base = {**FOOT, "shots_fired": 0, "hit_events": 0, "veh_hit_events": 0, "swings": 0}
        res = [m.evaluate({**base, **st}, "fight_bare_hands", 1.0) for st in [{}] + steps]
        return res[1:]

    air = run([{"swings": 1}])[0]
    assert air[1]["swings_missed"] == pytest.approx(-0.25) and air[0] < 0  # a punch into the air costs
    landed = run([{"swings": 1, "hit_events": 1}])[0]
    assert "swings_missed" not in landed[1] and landed[1]["swings_on_target"] == pytest.approx(0.2) and landed[0] > air[0] + 0.5
    two = run([{"swings": 2, "hit_events": 1}])[0]  # two swings, one lands
    assert two[1]["swings_missed"] == pytest.approx(-0.25) and two[1]["swings_on_target"] == pytest.approx(0.2)
    # a shot and a swing in the same decision share the hits: the shot gets the hit first
    both = run([{"shots_fired": 1, "swings": 1, "hit_events": 1}])[0]
    assert "shots_missed" not in both[1] and both[1]["swings_missed"] == pytest.approx(-0.25)  # the shot takes the hit, the swing is the miss
    m = RewardMatrix()
    assert m.weights_for("drive_calm")["swings_missed"] < 0 and m.weights_for("shoot_practice")["swings_missed"] < 0


def test_random_flailing_gets_worse_the_longer_it_goes_on_and_a_hit_resets_it() -> None:
    steps = [{"swings": i + 1} for i in range(14)]  # fourteen decisions in a row: one swing each, nothing hit
    res = _swing_series(steps)
    miss = [r[1].get("swings_missed", 0.0) for r in res]
    assert miss[0] == pytest.approx(-0.25) and all(b < a for a, b in zip(miss, miss[1:5]))  # every further miss costs more
    assert miss[-1] == pytest.approx(-1.0) and miss[9] == pytest.approx(-0.25 * (1 + 0.25 * 9))  # ... up to 4x the base
    after_hit = _swing_series([{"swings": 1}, {"swings": 2}, {"swings": 3}, {"swings": 4, "hit_events": 1}, {"swings": 5, "hit_events": 1}])
    assert after_hit[3][1].get("swings_missed", 0.0) == 0.0 and after_hit[3][1]["swings_on_target"] > 0  # a swing that lands: no penalty
    assert after_hit[4][1]["swings_missed"] == pytest.approx(-0.25)  # the run starts again at the base penalty
    # standing next to a person must not outweigh the penalty any more
    w = RewardMatrix().weights_for("fight_bare_hands")
    assert w["nearest_ped_close"] <= 0.05 < abs(w["swings_missed"])


def _swing_series(steps: list[dict]):
    m = RewardMatrix()
    m.reset()
    base = {**FOOT, "shots_fired": 0, "hit_events": 0, "veh_hit_events": 0, "swings": 0}
    res = [m.evaluate({**base, **st}, "fight_bare_hands", 1.0) for st in [{}] + steps]
    return res[1:]


# ---------------------------------------------------------------- reversing, repeated damage, camping, dry spells
def test_driving_pays_for_forward_speed_only_and_reversing_is_charged_unless_the_car_was_stuck() -> None:
    m = RewardMatrix()
    m.reset()
    m.evaluate(CAR, "drive_calm", 1.0)
    fwd = m.evaluate({**CAR, "veh_fwd_speed": 9.7}, "drive_calm", 1.0)[1]
    back = m.evaluate({**CAR, "speed": 9.7, "veh_fwd_speed": -9.7}, "drive_calm", 1.0)[1]
    assert fwd["speed_kmh"] > 0 > back["speed_kmh"]  # backwards speed is not rewarded, it is punished
    assert back["reverse_free"] < 0  # reversing without having been stuck
    # ... but getting out of being stuck by reversing is allowed: no extra charge right after a stuck moment
    m.reset()
    m.evaluate(CAR, "drive_calm", 1.0)
    for _ in range(3):
        m.evaluate({**CAR, "speed": 0.0, "veh_fwd_speed": 0.0}, "drive_calm", 1.0)  # stuck for 3 s
    out = m.evaluate({**CAR, "speed": 2.0, "veh_fwd_speed": -2.0}, "drive_calm", 1.0)[1]
    assert "reverse_free" not in out and out.get("stuck_time", 0) <= 0
    for _ in range(6):  # still reversing 6 s later: that is not stuck any more
        late = m.evaluate({**CAR, "speed": 2.0, "veh_fwd_speed": -2.0}, "drive_calm", 1.0)[1]
    assert late["reverse_free"] < 0


def test_every_further_impact_in_a_short_time_costs_more() -> None:
    m = RewardMatrix()
    m.reset()
    m.evaluate({**CAR, "crashed": False}, "drive_calm", 1.0)
    costs = []
    health = 1000.0
    for i in range(4):
        health -= 120.0
        _, p = m.evaluate({**CAR, "crashed": True, "body_health": health}, "drive_calm", 1.0)
        costs.append(p.get("crash", 0.0) + p.get("crash_chain", 0.0))
        m.evaluate({**CAR, "crashed": False, "body_health": health}, "drive_calm", 1.0)
    assert costs[0] > costs[1] > costs[2] > costs[3]  # -0.5, then -0.7, -0.9, -1.1 (negative numbers: more and more negative)
    m.reset()
    m.evaluate(CAR, "drive_calm", 1.0)
    for _ in range(40):
        m.evaluate(CAR, "drive_calm", 1.0)  # 40 quiet seconds: the chain is forgotten
    _, p = m.evaluate({**CAR, "crashed": True, "body_health": 800.0}, "drive_calm", 1.0)
    assert "crash_chain" not in p


def test_staying_in_the_same_area_without_police_costs_more_and_more_and_moving_on_resets_it() -> None:
    m = RewardMatrix()
    circle = [{**CAR, "pos_x": 10.0 * ((i % 4) - 1.5), "pos_y": 10.0 * (((i // 2) % 4) - 1.5)} for i in range(120)]  # driving in circles
    m.reset()
    pen = [m.evaluate(f, "mix", 1.0)[1].get("camp_time", 0.0) for f in circle]
    assert pen[100] < pen[40] < pen[5] <= 0 and pen[100] < -0.15  # worse every second it keeps circling
    # driving off to somewhere else: the centre moves, the clock restarts
    m.reset()
    fx = [m.evaluate({**CAR, "pos_x": 6.0 * i, "pos_y": 0.0}, "mix", 1.0)[1].get("camp_time", 0.0) for i in range(120)]
    assert max(abs(v) for v in fx) < 0.12
    # police stars switch it off (hiding / fleeing is allowed) and fighting in one place is the activity in shoot practice
    m.reset()
    chase = [m.evaluate({**circle[i], "wanted_level": 2}, "mix", 1.0)[1].get("camp_time", 0.0) for i in range(60)]
    assert all(v == 0.0 for v in chase)
    assert m.weights_for("shoot_practice")["camp_time"] == 0.0 and m.weights_for("fight_bare_hands")["camp_time"] == 0.0


def test_a_long_time_without_any_success_costs_more_and_more_and_a_success_resets_it() -> None:
    m = RewardMatrix()
    m.reset()
    base = {**FOOT, "hit_events": 0, "kills": 0, "peds_hit": 0}
    pen = []
    for i in range(80):  # exploring on foot, running in a straight line, nothing ever succeeds
        pen.append(m.evaluate({**base, "pos_x": 100.0 * i, "pos_y": 0.0, "zone": "A"}, "run_explore", 1.0)[1].get("dry_time", 0.0))
    assert pen[70] < pen[40] < pen[5] <= 0
    _, p = m.evaluate({**base, "pos_x": 9000.0, "pos_y": 0.0, "zone": "B"}, "run_explore", 1.0)  # a new district: a success
    assert p["new_zone"] > 0
    _, after = m.evaluate({**base, "pos_x": 9100.0, "pos_y": 0.0, "zone": "B"}, "run_explore", 1.0)
    assert after.get("dry_time", 0.0) > pen[70]  # the clock restarted (a small penalty again)


# ---------------------------------------------------------------- crash gaps, crash-free reward, slow vs fast driving
def _drive(frames: list[dict], column: str = "drive_calm", dt: float = 1.0) -> list[dict]:
    m = RewardMatrix()
    m.reset()
    return [m.evaluate(f, column, dt)[1] for f in frames]


def test_crashes_close_together_cost_more_and_a_gap_of_a_minute_costs_nothing_extra() -> None:
    def second_crash_extra(gap: int) -> float:
        frames = [CAR, {**CAR, "crashed": True, "body_health": 900.0}]
        frames += [{**CAR, "body_health": 900.0}] * (gap - 1)
        frames += [{**CAR, "crashed": True, "body_health": 800.0}]
        return _drive(frames)[-1].get("crash_chain", 0.0)

    assert second_crash_extra(5) < second_crash_extra(30) < 0  # the closer to the previous crash, the more it costs
    assert second_crash_extra(59) > second_crash_extra(30)
    assert second_crash_extra(61) == 0.0  # a minute or more apart: nothing extra, only the normal crash penalty


def test_driving_a_long_time_without_a_crash_is_rewarded_more_and_more_and_a_crash_starts_it_again() -> None:
    frames = [CAR] * 200
    res = _drive(frames)
    r = [p.get("clean_drive", 0.0) for p in res]
    assert r[30] == 0.0 and r[59] == 0.0  # the first minute pays nothing
    assert 0 < r[70] < r[100] < r[160]  # then it grows linearly
    assert r[160] == pytest.approx(0.3 * (160 - 60 + 1 - 1) / 60 * 1.0, rel=0.05) or r[160] > r[100]
    crashed = _drive([CAR] * 150 + [{**CAR, "crashed": True, "body_health": 800.0}] + [{**CAR, "body_health": 800.0}] * 20)
    assert crashed[149].get("clean_drive", 0.0) > 0.3
    assert crashed[160].get("clean_drive", 0.0) == 0.0  # the crash reset the clock
    leave = _drive([CAR] * 120 + [FOOT] * 3 + [CAR] * 10)
    assert leave[-1].get("clean_drive", 0.0) == 0.0  # a new vehicle starts a new clock


def test_slow_driving_for_more_than_ten_seconds_is_penalised_and_fast_driving_pays_linearly() -> None:
    slow = {**CAR, "speed": 6.0}  # 21.6 km/h, moving
    res = _drive([slow] * 40)
    pen = [p.get("slow_time", 0.0) for p in res]
    assert all(v == 0.0 for v in pen[:10])  # up to 10 s: nothing
    assert pen[39] < pen[20] < pen[11] < 0  # then it grows the longer it lasts
    for kmh, expect in ((30.0, 0.0), (65.0, 30.0 / 65.0), (100.0, 1.0)):  # reward only for the speed ABOVE 35 km/h, linear
        p = _drive([CAR, {**CAR, "speed": kmh / 3.6}])[1]
        assert p.get("fast_kmh", 0.0) == pytest.approx(0.3 * expect, abs=0.01), kmh
        assert "slow_time" not in p
    assert _drive([{**CAR, "speed": 100 / 3.6}, {**CAR, "speed": 100 / 3.6}])[1]["fast_kmh"] > _drive([{**CAR, "speed": 70 / 3.6}] * 2)[1]["fast_kmh"]
    # queueing behind traffic and standing still are not "slow driving" (queue is exempt, standing still is the stuck rule)
    queued = _drive([{**CAR, "speed": 2.0, "traffic_ahead_dist": 5.0}] * 40)
    assert all("slow_time" not in p for p in queued)
    still = _drive([{**CAR, "speed": 0.0}] * 40)
    assert all("slow_time" not in p for p in still) and still[-1].get("stuck_time", 0) < 0


def test_nearest_vehicle_pays_only_for_approaching_on_foot_and_never_while_driving() -> None:
    near_car = {**CAR, "nearest_veh_dist": 0.0}
    assert all("nearest_veh_close" not in p for p in _drive([near_car] * 5, "mix") + _drive([near_car] * 5, "find_a_vehicle"))
    standing = _drive([{**FOOT, "nearest_veh_dist": 3.0}] * 6, "find_a_vehicle")
    assert all("nearest_veh_close" not in p for p in standing)  # standing next to a car pays nothing
    approach = _drive([{**FOOT, "nearest_veh_dist": 30.0}, {**FOOT, "nearest_veh_dist": 20.0}], "find_a_vehicle")[1]
    assert 0 < approach["nearest_veh_close"] < 0.2


def test_dry_spell_does_not_run_in_calm_driving_and_fast_driving_is_progress() -> None:
    m = RewardMatrix()
    m.reset()
    for _ in range(60):
        m.evaluate({**CAR, "speed": 6.0}, "drive_calm", 1.0)
    assert m.dry_seconds() == 0.0  # calm driving has no dry-spell rule: the HUD never shows it
    m.reset()
    for _ in range(60):
        m.evaluate({**CAR, "speed": 20.0}, "mix", 1.0)
    assert m.dry_seconds() == 0.0  # driving at 72 km/h is progress
    m.reset()
    for _ in range(40):
        m.evaluate({**FOOT, "nearest_veh_dist": 50.0}, "run_explore", 1.0)
    assert m.dry_seconds() > 20


def test_shooting_a_working_vehicle_is_on_target_not_a_miss() -> None:
    m = RewardMatrix()
    m.reset()
    base = {**FOOT, "shots_fired": 0, "veh_hit_events": 0}
    m.evaluate(base, "shoot_practice", 1.0)
    _, p = m.evaluate({**base, "shots_fired": 2, "veh_hit_events": 2}, "shoot_practice", 1.0)
    assert p.get("veh_hit_events", 0) > 0 and "shots_missed" not in p and p.get("shots_on_target", 0) >= 0
    _, q = m.evaluate({**base, "shots_fired": 4, "veh_hit_events": 2}, "shoot_practice", 1.0)
    assert q.get("shots_missed", 0) < 0  # shots that hit nothing still cost


def test_on_foot_the_gun_in_hand_pays_and_close_combat_swings_pay_in_mix() -> None:
    pistol, fists = 0x1B06D571, 0xA2719263
    gun = _drive([{**FOOT, "weapon_hash": pistol}] * 2, "run_explore")[1]
    assert gun.get("gun_drawn", 0) > 0
    assert "gun_drawn" not in _drive([{**FOOT, "weapon_hash": fists}] * 2, "run_explore")[1]
    assert "gun_drawn" not in _drive([{**CAR, "weapon_hash": pistol}] * 2, "mix")[1]  # never counted in a vehicle


def test_a_blank_swing_cannot_hide_inside_the_running_reward() -> None:
    m = RewardMatrix()
    m.reset()
    run = {**FOOT, "ped_speed": 7.0, "swings": 0, "weapon_hash": 0xA2719263}
    _, base = m.evaluate(run, "run_explore", 1.0)
    _, blank = m.evaluate({**run, "swings": 1}, "run_explore", 1.0)
    assert base.get("ped_speed", 0) > 0 and "ped_speed" not in blank and blank["swings_missed"] <= -0.5


def test_a_wide_road_far_from_the_lane_centre_is_not_off_road() -> None:
    on = _drive([{**CAR, "on_road": True, "road_dist": 7.0}] * 3)[-1]
    assert "off_road" not in on and "offroad_time" not in on and on.get("on_road", 0) > 0
    off = _drive([{**CAR, "on_road": False, "road_dist": 2.0}] * 3)[-1]
    assert off["off_road"] < 0


def test_reversing_out_of_a_stuck_or_off_road_spot_costs_nothing_but_free_reversing_does() -> None:
    back = {**CAR, "speed": 3.0, "veh_fwd_speed": -3.0}
    still = {**CAR, "speed": 0.0, "veh_fwd_speed": 0.0}
    res = _drive([still] * 4 + [back] * 3)
    assert all("reversing" not in p and "reverse_free" not in p and p.get("speed_kmh", 0.0) >= 0.0 for p in res[4:])  # stuck, then backing out: free
    off = _drive([{**back, "on_road": False}] * 12)
    assert all("reverse_free" not in p and "reversing" not in p for p in off)  # off the road: free
    free = _drive([CAR] * 10 + [back] * 3)
    assert free[-1].get("reverse_free", 0.0) < 0 or free[-1].get("speed_kmh", 0.0) < 0  # on a good road, not stuck: still penalised


def test_ped_ahead_is_a_small_penalty_in_calm_driving() -> None:
    p = _drive([{**CAR, "ped_ahead_dist": 3.0}] * 2)[-1]
    assert -0.1 < p.get("ped_ahead", 0.0) < 0


def test_stunts_pay_for_air_time_with_speed_and_for_a_clean_landing() -> None:
    air = {**CAR, "speed": 20.0, "veh_in_air": True, "veh_on_all_wheels": False, "veh_height_above_ground": 2.5}
    res = _drive([CAR, air, air, air, CAR], "drive_rogue")
    assert res[2]["stunt_air"] > res[1]["stunt_air"] > 0  # the longer the jump, the more per second
    assert res[4]["stunt_landed"] > 0  # landed upright
    crash = _drive([CAR, air, air, air, {**CAR, "crashed": True, "body_health": 600.0}], "drive_rogue")[-1]
    assert "stunt_landed" not in crash  # no bonus for a crash landing
    slow = _drive([CAR, {**air, "speed": 3.0}, {**air, "speed": 3.0}], "drive_rogue")[-1]
    assert "stunt_air" not in slow  # being thrown into the air without speed is not a stunt
    low = _drive([CAR, {**air, "veh_height_above_ground": 0.3}] * 2, "drive_rogue")[-1]
    assert "stunt_air" not in low  # a bump is not a stunt
    assert "stunt_air" not in _drive([CAR, air, air], "drive_calm")[-1]  # calm driving stays calm


def test_reward_vector_separates_what_paid_from_what_cost():
    import numpy as np
    from compute_brain.reward_matrix import GROUP_NAMES, REWARD_VEC_DIM, reward_vector

    v = reward_vector({"speed_kmh": 0.3, "crash": -0.5, "shots_missed": -0.2, "kills": 0.4, "mystery_row": 0.1})
    assert v.shape == (REWARD_VEC_DIM,) and v.dtype == np.float32 and (v >= 0).all() and (v <= 1).all()
    g = lambda name: GROUP_NAMES.index(name)  # noqa: E731
    assert v[2 * g("driving_speed")] > 0 and v[2 * g("driving_speed") + 1] == 0   # paid, no cost
    assert v[2 * g("vehicle_harm")] == 0 and v[2 * g("vehicle_harm") + 1] > 0     # cost only
    assert v[2 * g("gun_misses") + 1] > 0 and v[2 * g("gun_hits")] > 0
    assert v[2 * g("other")] > 0                                                   # unknown rows are not lost
    assert not reward_vector({}).any()


def test_a_shot_with_nothing_in_the_picture_is_wasted():
    from compute_brain.reward_matrix import RewardMatrix

    def run(ped_angle, ped_dist):
        m = RewardMatrix(None)
        base = {"in_vehicle": False, "speed": 0.0, "ped_speed": 0.0, "nearest_veh_dist": -1.0, "nearest_cop_dist": -1.0,
                "nearest_ped_dist": ped_dist, "nearest_ped_angle": ped_angle}
        m.evaluate(dict(base, shots_fired=10, hit_events=0), "shoot_practice", 0.4)
        return m.evaluate(dict(base, shots_fired=11, hit_events=0), "shoot_practice", 0.4)[1]

    assert run(0.0, -1.0).get("shots_no_target", 0.0) < 0      # nobody around: wasted on top of the miss
    assert run(120.0, 10.0).get("shots_no_target", 0.0) < 0    # somebody is behind the camera: not in the picture
    assert "shots_no_target" not in run(10.0, 10.0)            # somebody in front: only the normal miss


def test_boarding_a_vehicle_quickly_pays_more_than_slowly():
    from compute_brain.reward_matrix import RewardMatrix

    def board(seconds_on_foot):
        m = RewardMatrix(None)
        foot = {"in_vehicle": False, "speed": 0.0, "ped_speed": 3.0}
        m.evaluate(foot, "find_a_vehicle", 0.5)
        for _ in range(int(seconds_on_foot / 5)):
            m.evaluate(foot, "find_a_vehicle", 5.0)
        return m.evaluate(dict(foot, in_vehicle=True, speed=1.0), "find_a_vehicle", 0.5)[1].get("boarded_fast", 0.0)

    fast, slow, late = board(10), board(90), board(150)
    assert fast > slow > 0.0 and late == 0.0 and fast <= 1.5


def test_standing_still_is_not_idle_during_the_shooting_drill():
    from compute_brain.reward_matrix import RewardMatrix

    def idle(drill):
        m = RewardMatrix(None)
        raw = {"in_vehicle": False, "speed": 0.0, "ped_speed": 0.0, "drill_stand": drill}
        m.evaluate(raw, "run_explore", 3.0)
        return m.evaluate(raw, "run_explore", 3.0)[1].get("idle_time", 0.0)

    assert idle(False) < 0 and idle(True) == 0.0


def test_circling_is_detected_and_straight_driving_is_not() -> None:
    import math

    from compute_brain.reward_matrix import RewardMatrix

    def run(points):
        m = RewardMatrix.__new__(RewardMatrix)
        m.__init__("drive_calm") if "profile" in RewardMatrix.__init__.__code__.co_varnames else m.__init__()
        out = []
        for x, y in points:
            raw = {"in_vehicle": True, "speed": 12.0, "on_road": True, "pos_x": x, "pos_y": y}
            try:
                cond, _ = m._derive({k: float(v) for k, v in raw.items()}, raw, 0.5)
            except Exception as exc:  # pragma: no cover
                raise AssertionError(f"_derive failed: {exc}")
            out.append(cond["circle"])
        return out

    circle = [(30 * math.cos(i * 0.25), 30 * math.sin(i * 0.25)) for i in range(60)]
    line = [(i * 6.0, 0.0) for i in range(60)]
    assert any(run(circle))
    assert not any(run(line))


def test_rogue_agent_rewards_police_stars_fighting_cops_and_gives_points(tmp_path: Path) -> None:
    from compute_brain.scoreboard import ScoreBoard

    m = RewardMatrix(None)

    # Holding existing wanted stars (stationary) or randomly swinging in the air must NOT give free passive points
    idle_wanted = {**FOOT, "speed": 0.0, "ped_speed": 0.0, "wanted_level": 3, "swings": 0, "hit_events": 0, "veh_hit_events": 0}
    m.reset()
    m.evaluate(idle_wanted, "rogue_agent", 1.0)
    r_hold, p_hold = m.evaluate(idle_wanted, "rogue_agent", 1.0)
    assert "wanted_stars" not in p_hold and "wanted_time" not in p_hold and "stars_gained" not in p_hold and r_hold <= 0.0
    r_swing, p_swing = m.evaluate({**idle_wanted, "swings": 1}, "rogue_agent", 1.0)
    assert p_swing["swings_missed"] < 0.0 and r_swing < 0.0

    # Gaining a NEW star (0 -> 1 -> 2) pays strongly!
    m.reset()
    m.evaluate({**FOOT, "wanted_level": 0}, "rogue_agent", 1.0)
    r_up1, p_up1 = m.evaluate({**FOOT, "wanted_level": 1}, "rogue_agent", 1.0)
    r_up2, p_up2 = m.evaluate({**FOOT, "wanted_level": 2}, "rogue_agent", 1.0)
    assert p_up1["stars_gained"] > 1.0 and p_up2["stars_gained"] > 1.0 and r_up1 > 1.0 and r_up2 > 1.0

    m.reset()
    base = {**FOOT, "wanted_level": 2, "cops_hit": 0, "cops_killed": 0, "hit_events": 0, "kills": 0, "damage_dealt": 0.0}
    m.evaluate(base, "rogue_agent", 1.0)
    r_hit, p_hit = m.evaluate({**base, "cops_hit": 1, "hit_events": 1, "damage_dealt": 40.0}, "rogue_agent", 1.0)
    r_kill, p_kill = m.evaluate({**base, "cops_hit": 1, "cops_killed": 1, "hit_events": 1, "kills": 1, "damage_dealt": 100.0}, "rogue_agent", 1.0)
    assert p_hit["cops_hit"] > 0.0 and p_kill["cops_killed"] > 0.0
    assert r_kill > r_hit > 0.0

    sb = ScoreBoard()
    sb.on_step(r_hit, {"task": "rogue agent", "in_vehicle": False, "cops_killed": 0, "kills": 0, "hit_events": 1, "damage_dealt": 40.0}, 1.0)
    sb.on_step(r_kill, {"task": "rogue agent", "in_vehicle": False, "cops_killed": 1, "kills": 1, "hit_events": 2, "damage_dealt": 100.0}, 1.0)
    assert sb.total_points == pytest.approx(r_hit + r_kill) and sb.total_points > 3.0 and sb.cops_killed == 1

    # Existing CSVs missing rogue_agent get the column added cleanly on load
    import csv

    csv_path = tmp_path / "rm.csv"
    RewardMatrix(csv_path)
    with csv_path.open("r", encoding="utf-8", newline="") as fp:
        rows = list(csv.reader(fp))
    assert "rogue_agent" in rows[0]
    idx = rows[0].index("rogue_agent")
    with csv_path.open("w", encoding="utf-8", newline="") as fp:
        csv.writer(fp).writerows(r[:idx] + r[idx + 1:] for r in rows)
    reloaded = RewardMatrix(csv_path)
    assert "rogue_agent" in reloaded.columns and reloaded.weights_for("rogue_agent")["stars_gained"] > 0

    # Vehicle shooting damage must pay clearly LESS than hitting peds or police
    base_hit = {**FOOT, "cops_hit": 0, "veh_hit_events": 0, "veh_damage_dealt": 0.0, "damage_dealt": 0.0}
    m.reset()
    m.evaluate(base_hit, "rogue_agent", 1.0)
    r_veh, _ = m.evaluate({**base_hit, "veh_hit_events": 1, "veh_damage_dealt": 200.0}, "rogue_agent", 1.0)
    m.reset()
    m.evaluate(base_hit, "rogue_agent", 1.0)
    r_ped, _ = m.evaluate({**base_hit, "hit_events": 1, "peds_hit": 1, "damage_dealt": 50.0}, "rogue_agent", 1.0)
    m.reset()
    m.evaluate(base_hit, "rogue_agent", 1.0)
    r_cop, _ = m.evaluate({**base_hit, "cops_hit": 1, "hit_events": 1, "damage_dealt": 50.0}, "rogue_agent", 1.0)
    assert r_cop > r_ped > r_veh > 0.0
    for col in ("shoot_practice", "rogue_agent"):
        w = m.weights_for(col)
        assert w["veh_hit_events"] < w["hit_events"] and w["veh_damage_dealt"] < w["damage_dealt"]


