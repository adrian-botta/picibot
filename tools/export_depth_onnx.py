"""Export Depth Anything V2 (Small by default) from Hugging Face to ONNX for the Pi.

Needs torch + transformers, so it's easiest to run once on a laptop and copy
the .onnx file to the Pi's models/ folder:

    pip install torch transformers onnx
    python tools/export_depth_onnx.py              # -> models/depth_anything_v2_small.onnx

The export takes any input size, so DEPTH_INPUT_WIDTH in picibot.py can change
without re-exporting.
"""
import argparse
import os

import torch
from transformers import AutoModelForDepthEstimation

parser = argparse.ArgumentParser()
parser.add_argument("--model", default="depth-anything/Depth-Anything-V2-Small-hf")
parser.add_argument("--out", default="models/depth_anything_v2_small.onnx")
args = parser.parse_args()

model = AutoModelForDepthEstimation.from_pretrained(args.model).eval()
dummy = torch.randn(1, 3, 224, 308)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
torch.onnx.export(
    model, (dummy,), args.out,
    input_names=["pixel_values"], output_names=["predicted_depth"],
    dynamic_axes={"pixel_values": {2: "height", 3: "width"},
                  "predicted_depth": {1: "height", 2: "width"}},
    opset_version=17, dynamo=False,
)
print(f"Wrote {args.out}")
