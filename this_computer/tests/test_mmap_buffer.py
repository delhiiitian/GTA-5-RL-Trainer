"""The replay buffer lives in files: same sampling API, survives a restart, no big RAM allocation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from gymnasium import spaces

from compute_brain.mmap_buffer import MmapDictReplayBuffer
from compute_brain.multi_policy import ModeAgent, _SpaceStubEnv, _mmap_dir, _new_sac

OBS = spaces.Dict({"image": spaces.Box(0, 255, (4, 84, 160), np.uint8), "vec": spaces.Box(-5, 5, (29,), np.float32)})
ACT = spaces.Box(-1, 1, (5,), np.float32)


def _o(v: int) -> dict:
    return {"image": np.full((4, 84, 160), v, np.uint8), "vec": np.full((29,), v / 10.0, np.float32)}


def test_buffer_is_stored_in_files_and_continues_after_restart(tmp_path: Path) -> None:
    d = _mmap_dir(tmp_path, "driving")
    model = _new_sac(_SpaceStubEnv(OBS, ACT), "cpu", 200, 8, 4, 10, d)
    rb = model.replay_buffer
    assert isinstance(rb, MmapDictReplayBuffer) and rb.resumed is False
    a = ModeAgent("driving", model, 10, 1, 1, 8)
    for i in range(40):
        a.store(_o(i % 7), _o((i + 1) % 7), np.full(5, 0.25, np.float32), float(i), False, False)
    a.maybe_train()  # a normal SAC update samples from the memory-mapped files
    a.save(tmp_path, include_replay=True)
    assert (d / "meta.json").exists() and (d / "obs_image.dat").stat().st_size == 200 * 4 * 84 * 160
    del a, model, rb
    model2 = _new_sac(_SpaceStubEnv(OBS, ACT), "cpu", 200, 8, 4, 10, d)
    rb2 = model2.replay_buffer
    assert rb2.resumed and rb2.size() == 40 and float(rb2.rewards[39, 0]) == 39.0
    assert int(rb2.observations["image"][3, 0, 0, 0, 0]) == 3
