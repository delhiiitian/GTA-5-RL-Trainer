"""Custom SB3 feature extractor: Nature-CNN + DrQ random-shift augmentation + telemetry MLP.

* Image branch (`image_net`) has the same layout as SB3's NatureCNN so old CNN weights can be
  transferred (see `train_rl.transfer_cnn_weights`).
* Random-shift augmentation is only applied while the module is in training mode, i.e. during
  gradient updates (SB3 puts the policy in eval mode while collecting rollouts).
* If the observation space is a Dict with a `vec` key, a small MLP embeds the telemetry vector
  (speed, heading, road distance, objective one-hot, ...) and is concatenated to the image features.
"""

from __future__ import annotations

import gymnasium as gym
import torch
import torch.nn.functional as F
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor, NatureCNN
from torch import nn


def random_shift(x: torch.Tensor, pad: int) -> torch.Tensor:
    """DrQ-style random shift: replicate-pad by `pad` px, then take a random crop per sample."""
    if pad <= 0:
        return x
    n, _, h, w = x.shape
    x = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    hp, wp = h + 2 * pad, w + 2 * pad
    ys = torch.linspace(-1.0 + 1.0 / hp, 1.0 - 1.0 / hp, hp, device=x.device, dtype=x.dtype)[:h]
    xs = torch.linspace(-1.0 + 1.0 / wp, 1.0 - 1.0 / wp, wp, device=x.device, dtype=x.dtype)[:w]
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(0).repeat(n, 1, 1, 1)
    sx = torch.randint(0, 2 * pad + 1, (n, 1, 1), device=x.device, dtype=x.dtype) * (2.0 / wp)
    sy = torch.randint(0, 2 * pad + 1, (n, 1, 1), device=x.device, dtype=x.dtype) * (2.0 / hp)
    grid = grid + torch.stack([sx, sy], dim=-1)
    return F.grid_sample(x, grid, mode="nearest", padding_mode="zeros", align_corners=False)


def _build_pretrained_resnet18() -> tuple[nn.Module, nn.Module]:
    """ResNet-18 up to layer3 (256 channels), ImageNet weights, frozen; plus a small trainable head. If the weights
    cannot be loaded (no cache, no network) it says so and falls back to random frozen features (still a valid network)."""
    import torchvision

    try:
        net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    except Exception as exc:  # pragma: no cover - depends on the machine
        print(f"[VISION] ImageNet weights not available ({str(exc)[:80]}); the ResNet branch starts from random weights", flush=True)
        net = torchvision.models.resnet18(weights=None)
    backbone = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1, net.layer2, net.layer3)
    for prm in backbone.parameters():
        prm.requires_grad = False
    return backbone, nn.Sequential(nn.Linear(256, 128), nn.ReLU())


class GTAFeaturesExtractor(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space: gym.spaces.Space,
        features_dim: int = 512,
        vec_features_dim: int = 64,
        shift_pad: int = 4,
        role: str = "both",
        tele_features_dim: int = 64,
        vec_dropout: float = 0.25,
        shortcut_dropout: float = 0.70,
        tele_dropout: float = 0.25,
        game_dims: int = 29,
        vision: str = "cnn",
        hist_features_dim: int = 64,
        frame_channels: int = 1,
    ) -> None:
        self.has_vec = isinstance(observation_space, gym.spaces.Dict)
        img_space = observation_space["image"] if self.has_vec else observation_space
        # PRIVILEGED information: the full telemetry array ("tele") is only given to the CRITIC. The actor (the part that
        # plays) sees pixels + the vector only, so the finished agent does not depend on the game's data.
        self.role = role
        self.use_tele = bool(self.has_vec and "tele" in observation_space.spaces and role in ("critic", "both"))
        # long-range MEMORY: the last K decisions (action, speed, hold, interrupt, reward ...) are part of the observation and a
        # GRU reads them, so the agent can remember "I am running to that car" for tens of seconds without a recurrent replay buffer
        self.has_hist = bool(self.has_vec and "hist" in observation_space.spaces)
        self.has_rwd = bool(self.has_vec and "rwd" in observation_space.spaces)  # per-group reward of the last decision (what paid / what cost)
        self.vision = vision if vision in ("cnn", "resnet18") else "cnn"
        self.frame_channels = 3 if int(frame_channels) == 3 else 1
        pre_dim = 128 if self.vision == "resnet18" else 0
        total = (features_dim + (vec_features_dim if self.has_vec else 0) + (tele_features_dim if self.use_tele else 0)
                 + (hist_features_dim if self.has_hist else 0) + (32 if self.has_rwd else 0) + pre_dim)
        super().__init__(observation_space, total)
        self.shift_pad = int(shift_pad)
        self.vec_dropout = float(vec_dropout) if role == "actor" else 0.0
        # Dropout on autoregressive shortcuts (last_action, hist, rwd) forces the actor to rely on pixels + current state instead
        # of copying its own previous action; critic tele_dropout prevents distinguishing demo rows (tele=0) from live transitions.
        self.shortcut_dropout = float(shortcut_dropout) if role == "actor" else 0.0
        self.tele_dropout = float(tele_dropout) if role == "critic" else 0.0
        self.game_dims = int(game_dims)
        self.image_net = NatureCNN(img_space, features_dim=features_dim)
        self.img_norm = nn.LayerNorm(features_dim)
        if self.has_vec:
            vec_dim = int(observation_space["vec"].shape[0])
            self.vec_net = nn.Sequential(nn.Linear(vec_dim, vec_features_dim), nn.ReLU(), nn.LayerNorm(vec_features_dim))
        if self.use_tele:
            self.tele_net = nn.Sequential(nn.Linear(int(observation_space["tele"].shape[0]), tele_features_dim), nn.ReLU(), nn.LayerNorm(tele_features_dim))
        if self.has_hist:
            self.hist_net = nn.GRU(int(observation_space["hist"].shape[1]), hist_features_dim, batch_first=True)
            self.hist_norm = nn.LayerNorm(hist_features_dim)
        if self.has_rwd:
            self.rwd_net = nn.Sequential(nn.Linear(int(observation_space["rwd"].shape[0]), 32), nn.ReLU(), nn.LayerNorm(32))
        if self.vision == "resnet18":
            self.pre_backbone, self.pre_head = _build_pretrained_resnet18()

    def _pretrained(self, img: torch.Tensor) -> torch.Tensor:
        """Frozen ImageNet ResNet-18 (first three stages) on the NEWEST frame (RGB if the profile is colour, else grey x3)."""
        if self.frame_channels == 3:
            x = img[:, -3:, :, :]  # the newest frame, real RGB
        else:
            x = img[:, -1:, :, :].repeat(1, 3, 1, 1)  # grey repeated to 3 channels
        mean = x.new_tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
        std = x.new_tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
        x = (x - mean) / std
        with torch.no_grad():
            self.pre_backbone.eval()
            if x.is_cuda:
                with torch.autocast("cuda", dtype=torch.float16):
                    f = self.pre_backbone(x)
            else:
                f = self.pre_backbone(x)
            f = f.float().mean(dim=(2, 3))
        return self.pre_head(f)

    def forward(self, observations):  # type: ignore[override]
        img = observations["image"] if self.has_vec else observations
        if self.training and self.shift_pad > 0:
            img = random_shift(img, self.shift_pad)
        feats = self.img_norm(self.image_net(img))
        if self.has_vec:
            vec = observations["vec"]
            if self.training:
                if self.vec_dropout > 0.0:
                    # modality dropout: hide the game-derived inputs for a share of the samples so the actor also works from pixels alone
                    keep = (torch.rand(vec.shape[0], 1, device=vec.device) >= self.vec_dropout).to(vec.dtype)
                    vec = torch.cat([vec[:, : self.game_dims] * keep, vec[:, self.game_dims:]], dim=1)
                if self.shortcut_dropout > 0.0 and vec.shape[1] > self.game_dims + 32:
                    # Also drop previous_action (trailing slots after the 32 activity one-hot slots) so actor cannot copy last_steer/last_throttle
                    act_start = vec.shape[1] - 6
                    keep_la = (torch.rand(vec.shape[0], 1, device=vec.device) >= self.shortcut_dropout).to(vec.dtype)
                    vec = torch.cat([vec[:, :act_start], vec[:, act_start:] * keep_la], dim=1)
            parts = [feats, self.vec_net(vec)]
            if self.use_tele:
                tele = observations["tele"]
                if self.training and self.tele_dropout > 0.0:
                    keep_t = (torch.rand(tele.shape[0], 1, device=tele.device) >= self.tele_dropout).to(tele.dtype)
                    tele = tele * keep_t
                parts.append(self.tele_net(tele))
            if self.has_hist:
                hist = observations["hist"]
                if self.training and self.shortcut_dropout > 0.0:
                    keep_h = (torch.rand(hist.shape[0], 1, 1, device=hist.device) >= self.shortcut_dropout).to(hist.dtype)
                    hist = hist * keep_h
                _, h = self.hist_net(hist)
                parts.append(self.hist_norm(h[-1]))
            if self.has_rwd:
                rwd = observations["rwd"]
                if self.training:
                    rwd_drop = max(self.shortcut_dropout, 0.80) if self.role == "actor" else 0.50
                    keep_r = (torch.rand(rwd.shape[0], 1, device=rwd.device) >= rwd_drop).to(rwd.dtype)
                    rwd = rwd * keep_r
                parts.append(self.rwd_net(rwd))
            if self.vision == "resnet18":
                parts.append(self._pretrained(img))
            feats = torch.cat(parts, dim=1)
        return feats


from stable_baselines3.sac.policies import MultiInputPolicy as _SacMultiInputPolicy  # noqa: E402


class AsymmetricSACPolicy(_SacMultiInputPolicy):
    """SAC whose actor never sees the privileged telemetry array while the critic does (faster learning, no dependency)."""

    def make_actor(self, features_extractor=None):  # type: ignore[override]
        self.features_extractor_kwargs["role"] = "actor"
        try:
            return super().make_actor(features_extractor)
        finally:
            self.features_extractor_kwargs["role"] = "critic"

    def make_critic(self, features_extractor=None):  # type: ignore[override]
        self.features_extractor_kwargs["role"] = "critic"
        return super().make_critic(features_extractor)
