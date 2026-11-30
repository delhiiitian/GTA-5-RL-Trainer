"""FastAPI WebSocket server that runs on the Game Laptop alongside GTA 5."""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
from contextlib import asynccontextmanager
from typing import Optional

import uvicorn
from fastapi import FastAPI, Query, WebSocket, WebSocketDisconnect
from pydantic import ValidationError

from game_connector.audio_capture import LoopbackAudioCapturer
from game_connector.capture import ScreenCapturer
from game_connector.input_driver import InputDriver
from shared.protocol import ControlCommand, pack_audio, pack_frame

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("game_connector")


class ConnectorRuntime:
    """Holds shared hardware capture and input instances for the server."""

    def __init__(
        self,
        auth_token: str,
        fps: int,
        width: int,
        height: int,
        quality: int,
        enable_audio: bool,
        window_title: str,
    ) -> None:
        self.auth_token = auth_token
        self.fps = max(1, min(30, fps))
        self.capturer = ScreenCapturer(
            window_title=window_title,
            target_width=width,
            target_height=height,
            jpeg_quality=quality,
        )
        self.driver = InputDriver(watchdog_sec=3.0)
        self.audio = LoopbackAudioCapturer() if enable_audio else None

    def check_token(self, token: Optional[str]) -> bool:
        if not self.auth_token:
            return True
        return token == self.auth_token


def create_app(runtime: ConnectorRuntime) -> FastAPI:
    """Create the FastAPI application bound to the given runtime."""

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if runtime.audio is not None:
            runtime.audio.start()
        try:
            yield
        finally:
            runtime.driver.close()
            runtime.capturer.close()
            if runtime.audio is not None:
                runtime.audio.close()

    app = FastAPI(title="GTA5 Game Laptop Connector", lifespan=lifespan)

    @app.get("/health")
    async def health() -> dict[str, object]:
        return {
            "status": "ok",
            "fps": runtime.fps,
            "audio_available": bool(runtime.audio and runtime.audio.available),
            "held_keys": sorted(runtime.driver.held_keys),
        }

    @app.websocket("/ws/video")
    async def ws_video(websocket: WebSocket, token: Optional[str] = Query(default=None)) -> None:
        if not runtime.check_token(token):
            await websocket.close(code=4401, reason="Unauthorized")
            return
        await websocket.accept()
        logger.info("Compute Laptop connected to /ws/video from %s", websocket.client)
        interval = 1.0 / runtime.fps
        try:
            while True:
                t0 = asyncio.get_running_loop().time()
                ts, w, h, jpeg = await asyncio.to_thread(runtime.capturer.grab_jpeg)
                await websocket.send_bytes(pack_frame(ts, w, h, jpeg))
                elapsed = asyncio.get_running_loop().time() - t0
                await asyncio.sleep(max(0.002, interval - elapsed))
        except WebSocketDisconnect:
            logger.info("Video client disconnected")
        except Exception as exc:
            logger.warning("Video stream ended: %s", exc)

    @app.websocket("/ws/control")
    async def ws_control(websocket: WebSocket, token: Optional[str] = Query(default=None)) -> None:
        if not runtime.check_token(token):
            await websocket.close(code=4401, reason="Unauthorized")
            return
        await websocket.accept()
        logger.info("Compute Laptop connected to /ws/control from %s", websocket.client)
        try:
            while True:
                raw = await websocket.receive_text()
                try:
                    cmd = ControlCommand.model_validate_json(raw)
                except ValidationError as exc:
                    await websocket.send_json({"ok": False, "error": str(exc)})
                    continue
                await asyncio.to_thread(runtime.driver.apply, cmd)
                await websocket.send_json({"ok": True, "seq": cmd.seq})
        except WebSocketDisconnect:
            logger.info("Control client disconnected — releasing all keys.")
            runtime.driver.release_all()
        except Exception as exc:
            logger.warning("Control socket closed (%s) — releasing all keys.", exc)
            runtime.driver.release_all()

    @app.websocket("/ws/audio")
    async def ws_audio(websocket: WebSocket, token: Optional[str] = Query(default=None)) -> None:
        if not runtime.check_token(token):
            await websocket.close(code=4401, reason="Unauthorized")
            return
        await websocket.accept()
        if runtime.audio is None or not runtime.audio.available:
            await websocket.close(code=1000, reason="Game audio loopback unavailable")
            return
        logger.info("Compute Laptop connected to /ws/audio")
        try:
            while True:
                chunk = await asyncio.to_thread(runtime.audio.get_chunk, 0.25)
                if chunk is None:
                    continue
                ts, sr, ch, pcm = chunk
                await websocket.send_bytes(pack_audio(ts, sr, ch, pcm))
        except WebSocketDisconnect:
            logger.info("Audio client disconnected")
        except Exception as exc:
            logger.warning("Audio stream ended: %s", exc)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GTA 5 Game Laptop Connector")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=int(os.getenv("GAME_PORT", "8765")))
    parser.add_argument("--token", default=os.getenv("AUTH_TOKEN", "change-me-gta-secret"))
    parser.add_argument("--fps", type=int, default=18)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--quality", type=int, default=75)
    parser.add_argument("--window", default="Grand Theft Auto V")
    parser.add_argument("--no-audio", action="store_true")
    args = parser.parse_args()

    runtime = ConnectorRuntime(
        auth_token=args.token,
        fps=args.fps,
        width=args.width,
        height=args.height,
        quality=args.quality,
        enable_audio=not args.no_audio,
        window_title=args.window,
    )
    app = create_app(runtime)
    logger.info("Starting Game Laptop Connector on %s:%d (FPS=%d, %dx%d)", args.host, args.port, args.fps, args.width, args.height)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
