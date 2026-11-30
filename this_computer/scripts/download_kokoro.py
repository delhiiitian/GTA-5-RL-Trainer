"""Download Kokoro-82M ONNX model and voice pack for natural offline speech."""

from __future__ import annotations

from pathlib import Path

import httpx

MODEL_URLS = [
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/kokoro-v1.0.onnx",
]
VOICES_URLS = [
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/voices-v1.0.bin",
]


def download_first_valid(urls: list[str], dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"Already exists: {dest}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    with httpx.Client(follow_redirects=True, timeout=60.0) as client:
        for url in urls:
            print(f"Trying {url} ...")
            try:
                with client.stream("GET", url) as resp:
                    if resp.status_code != 200:
                        print(f"  HTTP {resp.status_code}, trying next...")
                        continue
                    total = int(resp.headers.get("content-length", 0))
                    downloaded = 0
                    with tmp.open("wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                            fh.write(chunk)
                            downloaded += len(chunk)
                            if total:
                                pct = (downloaded / total) * 100
                                print(f"\r  {dest.name}: {pct:5.1f}% ({downloaded // (1024*1024)} MB)", end="", flush=True)
                    print()
                tmp.replace(dest)
                print(f"Saved {dest}")
                return
            except Exception as exc:
                print(f"  Error: {exc}")
                if tmp.exists():
                    tmp.unlink()

    raise RuntimeError(f"Could not download {dest.name} from any known release URL.")


def main() -> None:
    models_dir = Path("models")
    download_first_valid(MODEL_URLS, models_dir / "kokoro-v1.0.onnx")
    download_first_valid(VOICES_URLS, models_dir / "voices-v1.0.bin")
    print("Kokoro-82M natural voice assets are ready.")


if __name__ == "__main__":
    main()
