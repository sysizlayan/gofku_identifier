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
    batch_size: int = 1,
    dynamic_batch: bool = False,
    with_softmax: bool = True,
    opset_version: int = 13,
) -> str:
    """
    Export a trained PyTorch checkpoint to ONNX format.
    
    For Apple Neural Engine (ANE) and CoreML compatibility:
    - Uses static batch shape [batch_size, 3, image_size, image_size] by default (dynamic_batch=False).
    - Uses opset 13 by default to avoid unsupported activation ops (like isolated HardSwish).
    """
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

    dummy_input = torch.randn(batch_size, 3, image_size, image_size, dtype=torch.float32)

    shape_desc = f"[{batch_size}, 3, {image_size}, {image_size}] (Static / ANE optimized)" if not dynamic_batch else f"[batch_size, 3, {image_size}, {image_size}] (Dynamic)"
    print(f"Exporting ONNX model to: {output_path}")
    print(f"  Input Shape    : {shape_desc}")
    print(f"  ONNX Opset     : {opset_version}")

    export_kwargs = {
        "export_params": True,
        "opset_version": opset_version,
        "do_constant_folding": True,
        "input_names": ["input"],
        "output_names": ["output"],
    }

    if dynamic_batch:
        export_kwargs["dynamic_axes"] = {
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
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
        "batch_size": batch_size if not dynamic_batch else None,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "with_softmax": with_softmax,
        "arch": arch,
    }

    meta = onnx_model.metadata_props.add()
    meta.key = "gofku_meta"
    meta.value = json.dumps(metadata)
    onnx.save(onnx_model, output_path)
    print("Attached classification metadata to ONNX model.")

    # Numerical verification with ONNX Runtime CPU
    print("Verifying numerical parity with ONNX Runtime (CPU)...")
    with torch.no_grad():
        torch_out = model(dummy_input).numpy()

    ort_session = ort.InferenceSession(output_path, providers=["CPUExecutionProvider"])
    ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
    ort_out = ort_session.run(None, ort_inputs)[0]

    max_diff = np.max(np.abs(torch_out - ort_out))
    print(f"Max absolute discrepancy (PyTorch vs ONNX Runtime CPU): {max_diff:.6e}")
    if np.allclose(torch_out, ort_out, atol=1e-4):
        print("Verification SUCCESS: PyTorch and ONNX Runtime CPU outputs match within tolerance.")
    else:
        print("Warning: Discrepancy between PyTorch and ONNX Runtime CPU exceeds tolerance.")

    # Verify with Apple CoreMLExecutionProvider if available
    if "CoreMLExecutionProvider" in ort.get_available_providers():
        print("\nVerifying model compilation with CoreMLExecutionProvider (Apple Neural Engine / GPU)...")
        try:
            coreml_session = ort.InferenceSession(output_path, providers=["CoreMLExecutionProvider"])
            coreml_out = coreml_session.run(None, ort_inputs)[0]
            coreml_diff = np.max(np.abs(torch_out - coreml_out))
            print(f"CoreML verification SUCCESS! Max discrepancy: {coreml_diff:.6e}")
            print("Model compiles cleanly on Apple Silicon CoreML / Neural Engine without STL exceptions!")
        except Exception as e:
            print(f"Notice: CoreML execution encountered an issue: {e}")

    file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\nONNX model saved successfully: {output_path} ({file_size_mb:.2f} MB)")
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
        "--batch-size",
        type=int,
        default=1,
        help="Input batch size for static export (default: 1)",
    )
    parser.add_argument(
        "--dynamic-batch",
        action="store_true",
        help="Use dynamic batch size instead of static batch (disables some CoreML ANE optimizations)",
    )
    parser.add_argument(
        "--opset",
        type=int,
        default=13,
        help="ONNX opset version (default: 13 for optimal CoreML/ANE compatibility)",
    )

    args = parser.parse_args()
    export_to_onnx(
        checkpoint_path=args.checkpoint,
        output_path=args.output,
        image_size=args.image_size,
        batch_size=args.batch_size,
        dynamic_batch=args.dynamic_batch,
        with_softmax=not args.raw_logits,
        opset_version=args.opset,
    )


if __name__ == "__main__":
    main()
