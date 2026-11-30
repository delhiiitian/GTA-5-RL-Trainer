"""Two picture modes: grey (default) and colour, chosen in the trainer's .env; the Game PC follows by itself."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np
import pytest
from gymnasium import spaces

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "game_computer") not in sys.path:
    sys.path.append(str(ROOT / "game_computer"))

from compute_brain.config import Settings  # noqa: E402
from compute_brain.multi_policy import _new_sac, _SpaceStubEnv
from compute_brain.remote_gtav_env import HIST_DIM, HIST_STEPS, VEC_OBS_DIM, RemoteGTAVEnv
from game_connector.rl_server import RLBridgeServer, TelemetryListener
from shared.frame_profiles import PROFILES, get_profile, profile_from_settings
from shared.rl_protocol import RLAction, pack_action, pack_observation, unpack_action, unpack_observation
from shared.telemetry_schema import TELE_DIM


def test_profiles_from_the_settings_file(tmp_path: Path, monkeypatch) -> None:
    assert profile_from_settings(False, "") is PROFILES["fast"] and profile_from_settings(False, "").channels == 1
    q = profile_from_settings(True, "")
    assert (q.height, q.width, q.channels, q.stack) == (128, 224, 3, 3)
    big = profile_from_settings(True, "320x320")
    assert (big.height, big.width, big.channels) == (320, 320, 3) and big.max_buffer < q.max_buffer  # bigger picture, smaller buffer
    assert profile_from_settings(False, "180 x 320").channels == 1
    with pytest.raises(ValueError):
        get_profile("banana")
    env_file = tmp_path / ".env"
    env_file.write_text("FRAME_COLOR=1\nFRAME_SIZE=180x320\n", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    s = Settings()
    assert s.frame_color is True and s.frame_size == "180x320"
    env_file.write_text("GAME_HOST=auto\n", encoding="utf-8")
    assert Settings().frame_color is False  # grey is the default


def test_protocol_carries_colour_frames_and_the_wanted_picture() -> None:
    rgb = np.random.default_rng(0).integers(0, 255, (128, 224, 3), dtype=np.uint8)
    obs = unpack_observation(pack_observation(rgb, 1.5, terminated=True, truncated=False, info={"a": 1}))
    assert obs.frame.shape == (128, 224, 3) and np.array_equal(obs.frame, rgb) and obs.terminated is True and obs.truncated is False
    grey = unpack_observation(pack_observation(np.zeros((84, 160), np.uint8), 0.0, terminated=True))
    assert grey.frame.shape == (84, 160) and grey.terminated is True  # a grey packet still decodes as before
    a = unpack_action(pack_action(RLAction(throttle_brake=0.3, hold_sec=1.0, frame_req=(128, 224, 3))))
    assert a.frame_req == (128, 224, 3) and abs(a.hold_sec - 1.0) < 1e-6
    assert unpack_action(pack_action(RLAction())).frame_req == (0, 0, 0)  # no request: the older, shorter packet


class _SwitchableGrabber:
    def __init__(self) -> None:
        self.height, self.width, self.color = 84, 160, False
        self.switched: list[tuple[int, int, bool]] = []

    @property
    def frame_shape(self) -> tuple[int, ...]:
        return (self.height, self.width, 3) if self.color else (self.height, self.width)

    def set_format(self, height: int, width: int, color: bool) -> None:
        self.height, self.width, self.color = height, width, color
        self.switched.append((height, width, color))

    def grab_gray(self) -> np.ndarray:
        return np.full(self.frame_shape, 90, np.uint8)

    def close(self) -> None:
        pass


class _Act:
    def __getattr__(self, name):  # any actuator call is a no-op
        return lambda *a, **k: None


def _server(grabber):
    server = RLBridgeServer(host="127.0.0.1", port=0, transport="tcp", step_tick_sec=0.0, reset_reverse_sec=0.0,
                            reset_forward_sec=0.0, recovery_timeout_sec=5.0, grabber=grabber, actuator=_Act(),
                            telemetry=TelemetryListener(host="127.0.0.1", port=0))
    ready = threading.Event()
    threading.Thread(target=server.serve_forever, kwargs={"ready_event": ready}, daemon=True).start()
    assert ready.wait(timeout=3.0)
    return server


def test_colour_mode_switches_the_game_pc_by_itself_and_grey_stays_the_default() -> None:
    grab = _SwitchableGrabber()
    server = _server(grab)
    env = RemoteGTAVEnv(host="127.0.0.1", port=server.bound_port, transport="tcp", frame_profile="quality")
    try:
        obs, _ = env.reset()
        assert grab.switched and grab.switched[-1] == (128, 224, True)  # the trainer asked, the Game PC followed
        assert obs["image"].shape == (9, 128, 224) and obs["image"].dtype == np.uint8  # 3 RGB frames
        assert env.observation_space["image"].shape == (9, 128, 224)
        obs, *_ = env.step(np.zeros(6, np.float32))
        assert obs["image"].shape == (9, 128, 224)
    finally:
        env.close()
    # grey (the default): same server goes back to 84x160 grey when a grey trainer connects
    env2 = RemoteGTAVEnv(host="127.0.0.1", port=server.bound_port, transport="tcp", frame_profile="fast")
    try:
        obs, _ = env2.reset()
        assert grab.switched[-1] == (84, 160, False) and obs["image"].shape == (4, 84, 160)
    finally:
        env2.close()
    plain = RemoteGTAVEnv(host="127.0.0.1", port=1)  # no profile given: exactly the old grey layout
    assert plain.observation_space["image"].shape == (4, 84, 160) and plain._frame_req == (0, 0, 0)


def test_a_wrong_picture_gives_a_clear_error() -> None:
    env = RemoteGTAVEnv(host="127.0.0.1", port=1, frame_profile="quality")
    with pytest.raises(RuntimeError, match="same --frame-profile|expects"):
        env._check_frame(np.zeros((84, 160), np.uint8))


def test_networks_and_pretrained_branch_work_on_colour() -> None:
    pytest.importorskip("torchvision")
    obs_space = spaces.Dict({
        "image": spaces.Box(0, 255, (9, 128, 224), np.uint8),
        "vec": spaces.Box(-2, 2, (VEC_OBS_DIM,), np.float32),
        "tele": spaces.Box(-30, 30, (TELE_DIM,), np.float32),
        "hist": spaces.Box(-5, 5, (HIST_STEPS, HIST_DIM), np.float32),
    })
    model = _new_sac(_SpaceStubEnv(obs_space, spaces.Box(-1, 1, (6,), np.float32)), "cpu", 40, 8, 6, 10, None, "resnet18", 3)
    assert model.actor.features_extractor.frame_channels == 3
    obs = {"image": np.zeros((1, 9, 128, 224), np.uint8), "vec": np.zeros((1, VEC_OBS_DIM), np.float32),
           "hist": np.zeros((1, HIST_STEPS, HIST_DIM), np.float32)}
    action, _ = model.predict(obs, deterministic=True)
    assert action.shape == (1, 6)
