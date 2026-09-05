import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

# Add parent directory to path so script can run from root or src/
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.model import get_model


def export_to_onnx(
    checkpoint_path: str,
    output_path: str = "models/gofku_classifier.onnx",
    image_size: int = 224,
    with_softmax: bool = True,
    opset_version: int = 17,
) -> str:
    """Export a trained PyTorch checkpoint to ONNX format and verify numerical parity."""
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint '{checkpoint_path}' does not exist.")

    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")

    arch = checkpoint.get("arch", "mobilenet_v3_large")
    num_classes = checkpoint.get("num_classes", 2)
    classes = checkpoint.get("classes", ["gofret", "haku"])
    class_to_idx = checkpoint.get("class_to_idx", {"gofret": 0, "haku": 1})

    print(f"Instantiating model (arch: {arch}, num_classes: {num_classes}, with_softmax: {with_softmax})")
    model = get_model(arch=arch, num_classes=num_classes, pretrained=False, export_mode=with_softmax)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    dummy_input = torch.randn(1, 3, image_size, image_size, dtype=torch.float32)

    print(f"Exporting ONNX model to: {output_path} (opset {opset_version})")
    export_kwargs = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["output"],
        "dynamic_axes": {
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    }
    import inspect
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        **export_kwargs,
    )

    # Validate ONNX structure
    import onnx
    import onnxruntime as ort

    onnx_model = onnx.load(output_path)
    onnx.checker.check_model(onnx_model)

    # Attach metadata for downstream consumers
    metadata = {
        "classes": classes,
        "class_to_idx": class_to_idx,
        "input_size": [3, image_size, image_size],
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "with_softmax": with_softmax,
    }

    meta = onnx_model.metadata_props.add()
    meta.key = "gofku_meta"
    meta.value = json.dumps(metadata)
    onnx.save(onnx_model, output_path)
    print("Attached classification metadata to ONNX model.")

    # Numerical verification with ONNX Runtime
    print("Verifying numerical parity with ONNX Runtime...")
    with torch.no_grad():
        torch_out = model(dummy_input).numpy()

    ort_session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
    ort_out = ort_session.run(None, ort_inputs)[0]

    max_diff = np.max(np.abs(torch_out - ort_out))
    print(f"Max absolute discrepancy between PyTorch and ONNX Runtime: {max_diff:.6e}")
    if np.allclose(torch_out, ort_out, atol=1e-4):
        print("Verification SUCCESS: PyTorch and ONNX Runtime outputs match within tolerance.")
    else:
        print("Warning: Discrepancy between PyTorch and ONNX Runtime exceeds tolerance.")

    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"ONNX model saved successfully: {output_path} ({file_size_mb:.2f} MB)")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Export PyTorch Cat Classifier to ONNX")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_model.pt",
        help="Path to trained .pt checkpoint",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="models/gofku_classifier.onnx",
        help="Output path for .onnx file",
    )
    parser.add_argument(
        "--image-size",
        type=int,
        default=224,
        help="Input image size (default: 224)",
    )
    parser.add_argument(
        "--raw-logits",
        action="store_true",
        help="Export raw logits instead of Softmax probabilities",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=17,
        help="ONNX opset version (default: 17)",
    )

    args = parser.parse_args()
    export_to_onnx(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        image_size=args.image_size,
        with_softmax=not args.raw_logits,
        opset_version=args.opset,
    )


if __name__ == "__main__":
    main()
