import argparse
import json
import os
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

# Add parent directory to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.dataset import CLASSES, IDX_TO_CLASS, get_transforms
from src.model import get_model


def predict_pytorch(
    model_path: str,
    image_paths: List[str],
    device: str = "cpu",
    image_size: int = 224,
) -> List[Tuple[str, str, float]]:
    """Run inference using PyTorch checkpoint."""
    checkpoint = torch.load(model_path, map_location="cpu")
    arch = checkpoint.get("arch", "mobilenet_v3_large")
    num_classes = checkpoint.get("num_classes", len(CLASSES))

    model = get_model(arch=arch, num_classes=num_classes, pretrained=False, export_mode=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    dev = torch.device(device)
    model.to(dev)
    model.eval()

    _, eval_transform = get_transforms(image_size=image_size)

    results = []
    with torch.no_grad():
        for path in image_paths:
            with Image.open(path) as img:
                img_t = eval_transform(img.convert("RGB")).unsqueeze(0).to(dev)
                probs = model(img_t).cpu().numpy()[0]
                pred_idx = int(np.argmax(probs))
                pred_class = IDX_TO_CLASS[pred_idx]
                confidence = float(probs[pred_idx])
                results.append((path, pred_class, confidence))
    return results


def predict_onnx(
    onnx_path: str,
    image_paths: List[str],
    image_size: int = 224,
) -> List[Tuple[str, str, float]]:
    """Run inference using ONNX Runtime."""
    import onnx
    import onnxruntime as ort

    # Read metadata if present
    onnx_model = onnx.load(onnx_path)
    classes = CLASSES
    for prop in onnx_model.metadata_props:
        if prop.key == "gofku_meta":
            meta = json.loads(prop.value)
            classes = meta.get("classes", CLASSES)

    ort_session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    input_name = ort_session.get_inputs()[0].name

    _, eval_transform = get_transforms(image_size=image_size)

    results = []
    for path in image_paths:
        with Image.open(path) as img:
            img_t = eval_transform(img.convert("RGB")).unsqueeze(0).numpy()
            out = ort_session.run(None, {input_name: img_t})[0][0]
            # If model didn't include softmax, apply it
            if np.sum(out) > 1.05 or np.any(out < 0):
                exp = np.exp(out - np.max(out))
                probs = exp / np.sum(exp)
            else:
                probs = out

            pred_idx = int(np.argmax(probs))
            pred_class = classes[pred_idx]
            confidence = float(probs[pred_idx])
            results.append((path, pred_class, confidence))
    return results


def main():
    parser = argparse.ArgumentParser(description="Run inference using trained Gofku classifier (.pt or .onnx)")
    parser.add_argument("images", nargs="+", help="Path(s) to image files to classify")
    parser.add_argument("--model", type=str, default="models/gofku_classifier.onnx", help="Path to .onnx or .pt file")
    parser.add_argument("--device", type=str, default="cpu", help="Device for PyTorch inference (cpu/mps/cuda)")
    parser.add_argument("--image-size", type=int, default=224, help="Input image size")

    args = parser.parse_args()

    paths = []
    for p in args.images:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for f in sorted(files):
                    if not f.startswith(".") and os.path.splitext(f)[1].lower() in {".png", ".jpg", ".jpeg"}:
                        paths.append(os.path.join(root, f))
        elif os.path.exists(p):
            paths.append(p)
        else:
            print(f"Warning: image path '{p}' not found.")

    if not paths:
        print("No valid images found to predict.")
        return

    is_onnx = args.model.endswith(".onnx")
    if is_onnx:
        print(f"Running ONNX inference with: {args.model}")
        results = predict_onnx(args.model, paths, image_size=args.image_size)
    else:
        print(f"Running PyTorch inference with: {args.model}")
        results = predict_pytorch(args.model, paths, device=args.device, image_size=args.image_size)

    print("\nInference Results:")
    print("-" * 60)
    for path, pred_class, conf in results:
        print(f"{path} -> {pred_class.upper()} ({conf * 100:.2f}%)")
    print("-" * 60)


if __name__ == "__main__":
    main()

