"""Local Ollama Vision-Language Model brain for fast parallel GTA 5 planning."""

from __future__ import annotations

import base64
import io
import json
import logging
from dataclasses import dataclass
from typing import Literal, Optional

import httpx
from PIL import Image

from compute_brain.gta_context import GTA5_WORLD_AND_CONTROLS
from compute_brain.memory_novelty import NoveltyEngine
from compute_brain.rl_learner import OnlineRLPolicy, VisualState
from shared.protocol import ALLOWED_KEYS, ControlCommand

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = f"""You play GTA 5 live on stream. Look at the frame, pick or track ONE visible activity objective, steer smoothly, and output ONLY valid JSON:
{GTA5_WORLD_AND_CONTROLS}
JSON keys:
{{"observation":"short scene note","location_type":"wall_corner|house_yard|jungle_hills|sidewalk|road|in_vehicle","player_facing":"back_visible|facing_camera|sideways|in_vehicle","objective":"visible activity","objective_status":"active|completed|failed","outcome_reason":"","blocked":false,"threat":false,"keys_hold":["w"],"keys_tap":[],"mouse_dx":0,"mouse_dy":0,"speech":"short story line"}}"""


@dataclass
class AIDecision:
    """Parsed activity decision from the local VLM."""

    observation: str
    location_type: str
    player_facing: str
    objective: str
    objective_status: Literal["active", "completed", "failed"]
    outcome_reason: str
    blocked: bool
    threat: bool
    command: ControlCommand
    speech: str


def _shrink_for_vlm(jpeg_bytes: bytes, max_width: int) -> str:
    img = Image.open(io.BytesIO(jpeg_bytes))
    if img.width > max_width:
        new_h = max(1, int(img.height * (max_width / img.width)))
        img = img.resize((max_width, new_h), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=60)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _extract_json(text: str) -> dict[str, object]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        cleaned = "\n".join(line for line in lines if not line.strip().startswith("```")).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


class VisionBrain:
    """Async Ollama VLM planner designed to run in parallel with a 5-10Hz reflex controller."""

    def __init__(
        self,
        ollama_url: str,
        model: str,
        persona: str,
        vision_max_width: int = 384,
        num_ctx: int = 3072,
        temperature: float = 0.75,
        mouse_sensitivity_mult: float = 1.3,
    ) -> None:
        self.ollama_url = ollama_url.rstrip("/")
        self.model = model
        self.persona = persona
        self.vision_max_width = vision_max_width
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.mouse_sensitivity_mult = mouse_sensitivity_mult
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=10.0))

    async def decide(
        self,
        jpeg_bytes: bytes,
        novelty: NoveltyEngine,
        rl_policy: OnlineRLPolicy,
        visual_state: VisualState,
        seq: int,
    ) -> Optional[AIDecision]:
        """Analyze the latest frame + active objective without blocking continuous movement."""
        ctx = novelty.build_prompt_context()
        rl_ctx = rl_policy.build_rl_context(visual_state)
        b64_img = _shrink_for_vlm(jpeg_bytes, self.vision_max_width)

        if ctx["has_locked_objective"]:
            obj_line = f"ACTIVE OBJECTIVE (step {ctx['objective_steps']}): {ctx['current_objective']} -> mark active/completed/failed."
        else:
            obj_line = f"NO OBJECTIVE YET -> pick a concrete visible objective (avoid {ctx['recent_objectives']})."

        user_prompt = (
            f"{obj_line}\n"
            f"{rl_ctx}\n"
            f"Recent: {ctx['recent_memory']}\n"
            f"Avoid repeating speech: {ctx['recent_spoken_lines']}\n"
            f"Stall={ctx['stall_warning']}"
        )

        payload = {
            "model": self.model,
            "stream": False,
            "format": "json",
            "keep_alive": "15m",
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": self.temperature,
                "repeat_penalty": 1.15,
                "num_predict": 140,
            },
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt, "images": [b64_img]},
            ],
        }

        try:
            resp = await self._client.post(f"{self.ollama_url}/api/chat", json=payload)
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            data = _extract_json(content)
        except httpx.HTTPStatusError as exc:
            logger.warning("Ollama HTTP %s: %s", exc.response.status_code, exc.response.text[:300])
            return None
        except Exception as exc:
            logger.warning("Ollama inference failed (%s: %r)", type(exc).__name__, exc)
            return None

        raw_hold = [str(k).lower() for k in (data.get("keys_hold") or []) if str(k).lower() in ALLOWED_KEYS]
        raw_tap = [str(k).lower() for k in (data.get("keys_tap") or []) if str(k).lower() in ALLOWED_KEYS]
        mouse_click = data.get("mouse_click")
        if mouse_click not in ("left", "right"):
            mouse_click = None

        location_type = str(data.get("location_type", "unknown") or "unknown").lower()
        if location_type not in ("wall_corner", "house_yard", "jungle_hills", "sidewalk", "road", "in_vehicle"):
            location_type = "unknown"

        player_facing = str(data.get("player_facing", "back_visible") or "back_visible").lower()
        if player_facing not in ("back_visible", "facing_camera", "sideways", "in_vehicle"):
            player_facing = "back_visible"

        blocked = bool(data.get("blocked", False)) or location_type == "wall_corner"
        threat = bool(data.get("threat", False))
        raw_dx = int(round(int(data.get("mouse_dx", 0) or 0) * self.mouse_sensitivity_mult))
        raw_dy = int(round(int(data.get("mouse_dy", 0) or 0) * self.mouse_sensitivity_mult))

        if threat:
            raw_hold = ["w"] if location_type == "in_vehicle" else ["w", "shift"]
        elif player_facing == "facing_camera" and location_type != "in_vehicle":
            raw_hold = []
            raw_tap = []
            raw_dx = 1200 if abs(raw_dx) < 800 else raw_dx
        elif blocked and location_type != "in_vehicle" and ("w" in raw_hold or "s" in raw_hold):
            raw_hold = []
            if abs(raw_dx) < 300:
                raw_dx = 550 if raw_dx >= 0 else -550

        cmd = ControlCommand(
            seq=seq,
            keys_hold=raw_hold,
            keys_tap=raw_tap,
            mouse_dx=max(-1450, min(1450, raw_dx)),
            mouse_dy=max(-450, min(450, raw_dy)),
            mouse_click=mouse_click,
            duration_sec=0.6,
        )
        cmd = rl_policy.sanitize_on_foot(cmd, location_type)

        obj_status = str(data.get("objective_status", "active") or "active").lower()
        if obj_status not in ("active", "completed", "failed"):
            obj_status = "active"

        speech = str(data.get("speech", "") or "").strip()
        if novelty.is_repetitive_speech(speech):
            speech = ""

        return AIDecision(
            observation=str(data.get("observation", "Looking ahead."))[:140],
            location_type=location_type,
            player_facing=player_facing,
            objective=str(data.get("objective", "") or "").strip()[:140],
            objective_status=obj_status,  # type: ignore[arg-type]
            outcome_reason=str(data.get("outcome_reason", "") or "").strip()[:140],
            blocked=blocked,
            threat=threat,
            command=cmd,
            speech=speech,
        )

    async def close(self) -> None:
        await self._client.aclose()
