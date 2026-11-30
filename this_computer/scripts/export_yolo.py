"""Export YOLO11n to a fast 320x320 ONNX model under models/yolo11n_320.onnx."""

from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO


def main() -> None:
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / "yolo11n_320.onnx"
    if target.exists():
        print(f"Already exists: {target}")
        return

    pt_path = models_dir / "yolo11n.pt"
    model = YOLO(str(pt_path))
    exported = Path(model.export(format="onnx", imgsz=320, simplify=False, dynamic=False))
    exported.replace(target)
    print(f"Exported {target} ({target.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
