"""Export SegFormer-B0 Cityscapes road segmentation model to 16:9 (256x448) ONNX."""

from __future__ import annotations

from pathlib import Path

import torch
from transformers import SegformerForSemanticSegmentation


def main() -> None:
    models_dir = Path("models")
    models_dir.mkdir(parents=True, exist_ok=True)
    target = models_dir / "segformer_road_256x448.onnx"
    if target.exists():
        print(f"Already exists: {target}")
        return

    model_id = "nvidia/segformer-b0-finetuned-cityscapes-512-1024"
    print(f"Loading {model_id}...")
    model = SegformerForSemanticSegmentation.from_pretrained(model_id)
    model.eval()

    dummy = torch.randn(1, 3, 256, 448)
    torch.onnx.export(
        model,
        dummy,
        str(target),
        input_names=["pixel_values"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    print(f"Exported {target} ({target.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
