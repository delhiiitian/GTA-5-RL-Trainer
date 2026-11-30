"""Picture profiles: how big (and how coloured) the frames the Game PC sends are. BOTH PCs must use the same profile.

    fast     84 x 160  grey    4 frames   the original small setup (default; cheapest, works with every older checkpoint)
    quality  128 x 224 colour  3 frames   people / police lights / the crosshair are readable; the pretrained vision branch gets real RGB
    hd       180 x 320 colour  2 frames   a person at 20 m is ~15 px tall; heaviest (aim at heads, read signs)
    HxW[xC]  custom, e.g. 320x320x3 (3 frames)

Cost per replay step (obs + next obs) and the buffer size that keeps one agent's on-disk replay near 4 GB:
    fast ~108 KB (20 000 steps) | quality ~516 KB (8 000) | hd ~691 KB (6 000)
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FrameProfile:
    name: str
    height: int
    width: int
    channels: int
    stack: int
    shift_pad: int  # DrQ random-shift pixels that suit this resolution
    max_buffer: int  # replay steps that fit ~4 GB of disk for ONE agent

    @property
    def image_shape(self) -> tuple[int, int, int]:
        """What the networks see: (stack * channels, height, width)."""
        return (self.stack * self.channels, self.height, self.width)

    @property
    def bytes_per_step(self) -> int:
        return 2 * self.stack * self.channels * self.height * self.width  # observation + next observation


PROFILES: dict[str, FrameProfile] = {
    "fast": FrameProfile("fast", 84, 160, 1, 4, 4, 20000),
    "quality": FrameProfile("quality", 128, 224, 3, 3, 6, 8000),
    "hd": FrameProfile("hd", 180, 320, 3, 2, 8, 6000),
}


def get_profile(spec: str | None) -> FrameProfile:
    """'fast' / 'quality' / 'hd' or a custom 'HxW' / 'HxWxC' (3 stacked frames, colour unless C=1)."""
    s = (spec or "fast").strip().lower()
    if s in PROFILES:
        return PROFILES[s]
    try:
        parts = [int(p) for p in s.split("x")]
        h, w = parts[0], parts[1]
        c = parts[2] if len(parts) > 2 else 3
        if not (32 <= h <= 1080 and 32 <= w <= 1920 and c in (1, 3)):
            raise ValueError
    except (ValueError, IndexError):
        raise ValueError(f"unknown frame profile {spec!r}: use fast, quality, hd or HxW[xC] such as 320x320x3") from None
    stack = 3 if c == 3 else 4
    step = 2 * stack * c * h * w
    return FrameProfile(f"{h}x{w}x{c}", h, w, c, stack, max(4, round(min(h, w) / 20)), max(2000, min(20000, int(4 * 2**30 / step))))


def profile_from_settings(color: bool = False, size: str = "") -> FrameProfile:
    """The picture mode chosen in the trainer's .env file.

    FRAME_COLOR=0 (default): grey 84x160, 4 frames.   FRAME_COLOR=1: colour 128x224, 3 frames.
    FRAME_SIZE=HxW (optional) sets another resolution for the chosen mode, e.g. 180x320 or 320x320."""
    size = (size or "").strip().lower().replace(" ", "")
    if not size:
        return PROFILES["quality" if color else "fast"]
    return get_profile(f"{size}x{3 if color else 1}")
