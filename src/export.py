"""Export a local sentence-transformers folder to fp32 ONNX (mean pooling + unit length).

HF_HUB_OFFLINE=1 .venv/bin/python src/export.py SOURCE_FOLDER TARGET_FOLDER
Same graph as dec2026/scripts/export_onnx.py, stopped before quantization.
"""

import os

os.environ["HF_HUB_OFFLINE"] = "1"

import shutil
import sys
from pathlib import Path

import torch
from transformers import AutoModel


class MeanPooled(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask):
        hidden = self.model(input_ids=input_ids, attention_mask=attention_mask)[0]
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        return torch.nn.functional.normalize(pooled, dim=-1)


def export(source: Path, target: Path) -> None:
    torch.manual_seed(42)
    # float32 is explicit: some checkpoints are stored in half precision.
    model = MeanPooled(AutoModel.from_pretrained(
        source, add_pooling_layer=False, attn_implementation="eager", dtype=torch.float32)).eval()
    ids = torch.randint(5, 1000, (2, 16))
    target.mkdir(parents=True, exist_ok=True)
    axes = {0: "batch", 1: "tokens"}
    with torch.inference_mode():
        torch.onnx.export(
            model, (ids, torch.ones_like(ids)), str(target / "model.onnx"),
            input_names=["input_ids", "attention_mask"], output_names=["embedding"],
            dynamic_axes={"input_ids": axes, "attention_mask": axes, "embedding": {0: "batch"}},
            opset_version=18, dynamo=False)
    shutil.copyfile(source / "tokenizer.json", target / "tokenizer.json")


if __name__ == "__main__":
    source, target = map(Path, sys.argv[1:3])
    export(source, target)
    print(f"{target}/model.onnx: {(target / 'model.onnx').stat().st_size / 1e6:.1f} MB")
