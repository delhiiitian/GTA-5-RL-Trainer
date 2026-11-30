"""Configuration loader for the Compute Laptop AI Brain."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Agent Mode: "walk_road" (TwinLiteNet+YOLO on-foot road runner RL), "drive", or "vlm"
    agent_mode: Literal["walk_road", "drive", "vlm"] = "walk_road"
    yolo_model_path: str = "models/yolo11n_320.onnx"
    seg_model_path: str = "models/segformer_road_256x448.onnx"

    # Picture the agent sees. Grey is the default (fast, small). FRAME_COLOR=1 switches the whole system to COLOUR: the Game PC
    # follows automatically, nothing else to edit. FRAME_SIZE=HxW (optional) picks another resolution for the chosen mode
    # (grey default 84x160, colour default 128x224; e.g. 180x320 or 320x320). Changing it converts older checkpoints automatically.
    frame_color: bool = False
    frame_size: str = ""

    # Game Laptop network link
    game_host: str = "auto"
    game_port: int = 8765
    auth_token: str = "change-me-gta-secret"

    # Local Vision-Language Model (Ollama)
    ollama_url: str = "http://127.0.0.1:11434"
    vision_model: str = "qwen2.5vl:3b"
    vision_max_width: int = 384
    ollama_num_ctx: int = 3072
    decision_interval_sec: float = 0.2
    temperature: float = 0.85
    mouse_sensitivity_mult: float = 1.4

    # Natural Offline Speech (Kokoro-82M)
    tts_backend: Literal["kokoro_onnx", "pyttsx3", "none"] = "kokoro_onnx"
    kokoro_model_path: str = "models/kokoro-v1.0.onnx"
    kokoro_voices_path: str = "models/voices-v1.0.bin"
    tts_voice: str = "am_michael"
    tts_speed: float = 1.06
    tts_output_device: Optional[str] = None

    # Incoming Game Audio Playback
    game_audio_enabled: bool = True
    game_audio_device: Optional[str] = None

    # Streamer Persona & Anti-Repetition
    stream_persona: str = (
        "energetic, witty, curious live-streamer playing GTA 5 who improvises weird challenges and reacts naturally"
    )
    goal_max_seconds: float = 60.0
    anti_repeat_window: int = 12

    # OBS Preview Window
    show_hud: bool = True
    hud_width: int = 1280
    hud_height: int = 720
