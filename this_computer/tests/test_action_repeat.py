"""One decision = N back-to-back game ticks; rewards add up; the episode end and the human takeover stop the repeat."""

from __future__ import annotations

import numpy as np

from compute_brain.remote_gtav_env import RemoteGTAVEnv


def _env(n: int, script: list) -> tuple[RemoteGTAVEnv, list]:
    env = object.__new__(RemoteGTAVEnv)
    env.action_repeat = n
    calls: list = []
    it = iter(script)

    def once(action, push_frame=True, first=True):  # noqa: ANN001
        calls.append((push_frame, first))
        r, term, info = next(it)
        return "obs", r, term, False, dict(info)

    env._step_once = once  # type: ignore[method-assign]
    return env, calls


def test_a_decision_runs_n_ticks_and_adds_the_rewards() -> None:
    env, calls = _env(3, [(1.0, False, {}), (2.0, False, {}), (4.0, False, {})])
    obs, r, term, trunc, info = env.step(np.zeros(5, np.float32))
    assert r == 7.0 and not term and len(calls) == 3
    assert calls == [(False, True), (False, False), (True, False)]  # only the last tick enters the frame stack


def test_the_repeat_stops_when_the_episode_ends_or_the_human_takes_over() -> None:
    env, calls = _env(3, [(1.0, False, {}), (-500.0, True, {})])
    env._frames = __import__("collections").deque(maxlen=4)
    env._last_frame = np.zeros((84, 160), np.uint8)
    env._stacked_obs = lambda: "stack"  # type: ignore[method-assign]
    _, r, term, _, _ = env.step(np.zeros(5, np.float32))
    assert term and r == -499.0 and len(calls) == 2
    env2, calls2 = _env(3, [(0.5, False, {"human": True})])
    env2.step(np.zeros(5, np.float32))
    assert len(calls2) == 1
    env3, calls3 = _env(1, [(1.0, False, {})])
    env3.step(np.zeros(5, np.float32))
    assert len(calls3) == 1
