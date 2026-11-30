"""OBS-ready Pygame live preview window with toggleable AI Goal/Subtitle HUD."""

from __future__ import annotations

import io
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pygame
from PIL import Image


@dataclass
class HUDState:
    """Thread-safe snapshot rendered onto the OBS preview window."""

    goal: str = "Connecting to Game Laptop..."
    speech: str = ""
    speech_expires_at: float = 0.0
    observation: str = ""
    active_keys: list[str] = field(default_factory=list)
    boxes: list[tuple[str, float, float, float, float, float, bool]] = field(default_factory=list)
    road_mask: Optional[np.ndarray] = None
    wall_mask: Optional[np.ndarray] = None
    road_path_points: list[tuple[float, float]] = field(default_factory=list)
    road_left_edge: float = 0.25
    road_right_edge: float = 0.75
    feet_on_road: bool = False
    road_offset: float = 0.0
    latency_ms: float = 0.0
    fps: float = 0.0
    paused: bool = False
    muted: bool = False
    show_hud: bool = True


class StreamHUD:
    """Displays incoming Game Laptop frames + AI streamer overlay for OBS Window Capture."""

    def __init__(self, width: int = 1280, height: int = 720, show_hud: bool = True) -> None:
        self.width = width
        self.height = height
        self.state = HUDState(show_hud=show_hud)
        self._lock = threading.Lock()
        self._latest_surface: Optional[pygame.Surface] = None
        self._screen: Optional[pygame.Surface] = None
        self._font_lg: Optional[pygame.font.Font] = None
        self._font_sm: Optional[pygame.font.Font] = None

    def start(self) -> None:
        pygame.init()
        pygame.display.set_caption("GTA 5 AI Streamer - OBS Capture Window (P=Pause, H=HUD, N=New Idea, M=Mute)")
        self._screen = pygame.display.set_mode((self.width, self.height), pygame.RESIZABLE)
        self._font_lg = pygame.font.SysFont("segoeui", 22, bold=True)
        self._font_sm = pygame.font.SysFont("segoeui", 17)

    def update_frame(self, jpeg_bytes: bytes, latency_ms: float, fps: float) -> None:
        """Decode incoming JPEG bytes into a pygame Surface."""
        img = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
        surf = pygame.image.frombuffer(img.tobytes(), img.size, "RGB")
        with self._lock:
            self._latest_surface = surf
            self.state.latency_ms = latency_ms
            self.state.fps = fps

    def update_ai(
        self,
        goal: str,
        observation: str,
        speech: str,
        keys: list[str],
        boxes: Optional[list[tuple[str, float, float, float, float, float, bool]]] = None,
        road_offset: float = 0.0,
        road_mask: Optional[np.ndarray] = None,
        wall_mask: Optional[np.ndarray] = None,
        road_path_points: Optional[list[tuple[float, float]]] = None,
        road_left_edge: float = 0.25,
        road_right_edge: float = 0.75,
        feet_on_road: bool = False,
    ) -> None:
        with self._lock:
            self.state.goal = goal
            self.state.observation = observation
            if speech:
                self.state.speech = speech
                self.state.speech_expires_at = time.monotonic() + 6.5
            self.state.active_keys = keys
            if boxes is not None:
                self.state.boxes = boxes
            self.state.road_offset = road_offset
            self.state.road_mask = road_mask
            self.state.wall_mask = wall_mask
            if road_path_points is not None:
                self.state.road_path_points = road_path_points
            self.state.road_left_edge = road_left_edge
            self.state.road_right_edge = road_right_edge
            self.state.feet_on_road = feet_on_road

    def pump_events(self) -> dict[str, bool]:
        """Process window events and return user hotkey triggers."""
        actions = {"quit": False, "toggle_pause": False, "new_idea": False, "toggle_mute": False}
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                actions["quit"] = True
            elif event.type == pygame.VIDEORESIZE:
                self.width, self.height = event.w, event.h
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    actions["quit"] = True
                elif event.key == pygame.K_p:
                    actions["toggle_pause"] = True
                elif event.key == pygame.K_h:
                    with self._lock:
                        self.state.show_hud = not self.state.show_hud
                elif event.key == pygame.K_n:
                    actions["new_idea"] = True
                elif event.key == pygame.K_m:
                    actions["toggle_mute"] = True
        return actions

    def render(self) -> None:
        """Draw the latest game frame and optional AI HUD overlay."""
        if self._screen is None:
            return
        with self._lock:
            surf = self._latest_surface
            st = HUDState(
                goal=self.state.goal,
                speech=self.state.speech if time.monotonic() <= self.state.speech_expires_at else "",
                speech_expires_at=self.state.speech_expires_at,
                observation=self.state.observation,
                active_keys=list(self.state.active_keys),
                boxes=list(self.state.boxes),
                road_mask=self.state.road_mask,
                wall_mask=self.state.wall_mask,
                road_path_points=list(self.state.road_path_points),
                road_left_edge=self.state.road_left_edge,
                road_right_edge=self.state.road_right_edge,
                feet_on_road=self.state.feet_on_road,
                road_offset=self.state.road_offset,
                latency_ms=self.state.latency_ms,
                fps=self.state.fps,
                paused=self.state.paused,
                muted=self.state.muted,
                show_hud=self.state.show_hud,
            )

        self._screen.fill((14, 16, 22))
        if surf is not None:
            if surf.get_size() != (self.width, self.height):
                scaled = pygame.transform.smoothscale(surf, (self.width, self.height))
                self._screen.blit(scaled, (0, 0))
            else:
                self._screen.blit(surf, (0, 0))

        if st.show_hud and self._font_lg and self._font_sm:
            # Draw SegFormer detected road (green) and wall/building (red) overlays
            if st.road_mask is not None or st.wall_mask is not None:
                ref = st.road_mask if st.road_mask is not None else st.wall_mask
                mh, mw = ref.shape  # type: ignore[union-attr]
                rgba = np.zeros((mh, mw, 4), dtype=np.uint8)
                if st.wall_mask is not None:
                    rgba[st.wall_mask] = (230, 60, 60, 52)
                if st.road_mask is not None:
                    rgba[st.road_mask] = (40, 225, 120, 82)
                mask_surf = pygame.image.frombuffer(rgba.tobytes(), (mw, mh), "RGBA")
                mask_scaled = pygame.transform.scale(mask_surf, (self.width, self.height))
                self._screen.blit(mask_scaled, (0, 0))

            # Draw live YOLO bounding boxes
            for label, conf, x1, y1, x2, y2, is_own in st.boxes:
                rx1, ry1 = int(x1 * self.width), int(y1 * self.height)
                rw, rh = max(4, int((x2 - x1) * self.width)), max(4, int((y2 - y1) * self.height))
                color = (130, 130, 130) if is_own else ((255, 80, 80) if 0.28 <= 0.5 * (x1 + x2) <= 0.72 and y2 >= 0.50 else (70, 230, 120))
                pygame.draw.rect(self._screen, color, (rx1, ry1, rw, rh), 2)
                tag = "own" if is_own else f"{label} {conf:.0%}"
                self._screen.blit(self._font_sm.render(tag, True, color), (rx1 + 2, max(46, ry1 - 20)))

            # Draw road patch left/right edge markers (yellow) so centering inside the patch is visible
            if st.road_right_edge > st.road_left_edge + 0.05:
                lx = int(st.road_left_edge * self.width)
                rx = int(st.road_right_edge * self.width)
                y_top, y_bot = int(0.56 * self.height), int(0.86 * self.height)
                pygame.draw.line(self._screen, (255, 220, 40), (lx, y_top), (lx, y_bot), 3)
                pygame.draw.line(self._screen, (255, 220, 40), (rx, y_top), (rx, y_bot), 3)

            # Draw PLAYER feet dot (green when on road, red when off road) and road centerline path
            player_pt = (int(0.50 * self.width), int(0.84 * self.height))
            player_color = (60, 255, 130) if st.feet_on_road else (255, 70, 70)
            if st.road_path_points:
                pts = [player_pt] + [(int(px * self.width), int(py * self.height)) for px, py in st.road_path_points]
                pygame.draw.lines(self._screen, (0, 235, 255), False, pts, 4)
                for pt in pts[1:]:
                    pygame.draw.circle(self._screen, (0, 235, 255), pt, 6)
            else:
                rx = int((0.5 + st.road_offset * 0.35) * self.width)
                ry = int(0.60 * self.height)
                pygame.draw.circle(self._screen, (80, 210, 255), (max(10, min(self.width - 10, rx)), ry), 8, 2)

            pygame.draw.circle(self._screen, (255, 255, 255), player_pt, 11)
            pygame.draw.circle(self._screen, player_color, player_pt, 8)
            self._screen.blit(self._font_sm.render("PLAYER", True, (255, 255, 255)), (player_pt[0] - 26, player_pt[1] + 14))

            # Top status pill
            top_bar = pygame.Surface((self.width, 44), pygame.SRCALPHA)
            top_bar.fill((10, 12, 18, 175))
            self._screen.blit(top_bar, (0, 0))
            status_tag = "PAUSED" if st.paused else "LIVE AI"
            mute_tag = " | MUTED" if st.muted else ""
            keys_str = "+".join(st.active_keys) if st.active_keys else "idle"
            top_text = (
                f"[{status_tag}{mute_tag}]  Goal: {st.goal[:78]}   |   "
                f"Keys: {keys_str}   |   {st.fps:.0f} FPS ({st.latency_ms:.0f}ms)"
            )
            self._screen.blit(self._font_sm.render(top_text, True, (240, 244, 250)), (14, 11))

            # Bottom subtitle bar for stream viewers
            if st.speech:
                bot_bar = pygame.Surface((self.width, 52), pygame.SRCALPHA)
                bot_bar.fill((10, 12, 18, 185))
                self._screen.blit(bot_bar, (0, self.height - 52))
                sub = self._font_lg.render(f'AI: "{st.speech[:105]}"', True, (255, 225, 130))
                self._screen.blit(sub, (18, self.height - 40))

        pygame.display.flip()

    def close(self) -> None:
        pygame.quit()
