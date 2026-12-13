# Gofku Identifier 🐱🐱

A high-performance binary image classifier designed to distinguish between **Gofret** and **Haku** from camera crops and photos. Built with PyTorch with native Apple Silicon (`mps`) GPU acceleration and exportable to ONNX for seamless integration into real-time detection and identity pipelines.

---

## Features

- **Apple Silicon Acceleration**: Automatically utilizes Metal Performance Shaders (`mps`) on macOS.
- **Incremental Dataset Splitting**: 90% train / 10% test stratified split stored in `dataset_splits.json`. Existing split assignments are never altered or reshuffled when new photos are added.
- **Class Imbalance Handling**: Dynamic class weighting in `CrossEntropyLoss` to balance Gofret (~417 images) and Haku (~818 images).
- **Resume & Fine-Tuning**:
  - `--resume`: Continue interrupted training from exact optimizer and scheduler state.
  - `--fine-tune`: Continue training when new photos are collected, adapting existing weights with a customized learning rate.
- **ONNX Export & Verification**: Direct export to `.onnx` with dynamic batch size, embedded classification metadata, and automated numerical parity validation against PyTorch.
- **Flexible Inference**: CLI tool (`src/predict.py`) to test predictions on images using either PyTorch (`.pt`) or ONNX Runtime (`.onnx`).

---

## Directory Structure

```
gofku_identifier/
├── dataset/
│   ├── gofret/                # Gofret images
│   └── haku/                  # Haku images
├── dataset_splits.json        # Persistent 90/10 train-test assignment
├── checkpoints/               # Saved PyTorch checkpoints (best_model.pt, last_checkpoint.pt)
├── models/                    # Exported ONNX models (gofku_classifier.onnx)
├── src/
│   ├── dataset.py             # Dataset loader, augmentations & split sync
│   ├── model.py               # Backbone architecture (MobileNetV3, ResNet)
│   ├── train.py               # Main training script (MPS, checkpointing, evaluation)
│   ├── export_onnx.py         # ONNX exporter with numerical parity check
│   └── predict.py             # Inference runner for .pt and .onnx models
├── requirements.txt           # Python dependencies
└── README.md
```

---

## Quick Start

### 1. Setup Environment (Apple Silicon)

On macOS with Apple Silicon, use Python 3.12:

```bash
# Create virtual environment with Python 3.12
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

Verify MPS availability:
```bash
python -c "import torch; print('MPS Available:', torch.backends.mps.is_available())"
```

---

### 2. Prepare / Inspect Splits

You do **not** need to touch or move images in `dataset/`. The script automatically handles dataset synchronization:

```bash
# Sync dataset files to dataset_splits.json without training
python src/train.py --sync-only
```

This scans `dataset/gofret` and `dataset/haku`, assigns 90% to training and 10% to testing (stratified per class), and records them in `dataset_splits.json`.

---

### 3. Training the Model

Train on Apple Silicon MPS with automatic ONNX export:

```bash
python src/train.py --epochs 15 --batch-size 32 --lr 1e-3 --export-onnx
```

#### Training Options & Flags:
| Argument | Default | Description |
|---|---|---|
| `--arch` | `mobilenet_v3_large` | Model backbone (`mobilenet_v3_large`, `mobilenet_v3_small`, `resnet18`, etc.) |
| `--epochs` | `15` | Total training epochs |
| `--batch-size` | `32` | Batch size |
| `--lr` | `0.001` | Initial learning rate |
| `--train-ratio` | `0.9` | Train / test split ratio (90% train, 10% test) |
| `--device` | `mps` | Target device (`mps`, `cuda`, or `cpu`) |
| `--export-onnx` | `False` | Export best checkpoint to ONNX upon training completion |
| `--resume` | `None` | Path to checkpoint to resume training from (e.g. `checkpoints/last_checkpoint.pt`) |
| `--fine-tune` | `None` | Path to checkpoint to continue training from with newly added images |

---

### 4. Adding New Pictures & Continuing Training

When you take more pictures of Gofret or Haku:

1. Drop new images directly into `dataset/gofret/` or `dataset/haku/`.
2. Run training with `--fine-tune`:

```bash
# Automatically detects new images, assigns them 90/10, keeps previous splits intact, and continues training
python src/train.py --fine-tune checkpoints/best_model.pt --epochs 10 --lr 1e-4 --export-onnx
```

Existing train and test assignments are **never altered**, preventing test data leakage. Only new images are partitioned 90/10 and added to `dataset_splits.json`.

---

### 5. Exporting to ONNX (Apple Neural Engine / CoreML Optimized)

You can export manually at any time using `src/export_onnx.py`:

```bash
# Static batch size 1 (optimized for Apple Neural Engine / CoreML in real-time camera pipelines):
python src/export_onnx.py --checkpoint checkpoints/best_model.pt --output models/gofku_classifier.onnx

# Or with dynamic batch if explicitly needed:
python src/export_onnx.py --checkpoint checkpoints/best_model.pt --dynamic-batch
```

The exported ONNX model:
- Uses static batch `[1, 3, 224, 224]` by default to allow Apple's `CoreMLExecutionProvider` (E5RT) to compile directly onto the **Apple Neural Engine (ANE)** without "unbounded dimension" STL exceptions.
- Uses opset 13 by default for 100% CoreML operator compatibility (decomposes isolated non-native activations into CoreML primitives).
- Directly outputs Softmax probabilities `[1, 2]` (`0: gofret`, `1: haku`).
- Embeds metadata (`classes`, `input_size`, `mean`, `std`, `arch`) in the ONNX file.
- Automatically verifies numerical parity with CPU and tests compilation with `CoreMLExecutionProvider` during export.

---

### 6. Recommended Models for Apple Neural Engine (ANE)

| Architecture | ANE Compatibility | Latency on Apple Silicon | Accuracy | Notes |
|---|---|---|---|---|
| **ResNet18** (`--arch resnet18`) | **100% (Single Partition)** | **Fastest on ANE** | **98-99%** | **Top Recommendation**: Standard 2D convs + ReLU map 1:1 to ANE hardware MACs. |
| **MobileNetV2** (`--arch mobilenet_v2`) | **100% (Single Partition)** | Extremely Fast | **97-99%** | Lightweight (~3.5M params), native inverted residuals with ReLU6. |
| **MobileNetV3** (`--arch mobilenet_v3_large`) | **100% (with Opset 13)** | Very Fast | **98-99%** | Lightweight; opset 13 decomposes HardSwish for CoreML support. |

---

### 7. Testing Predictions

Run quick predictions on any image or folder using either the PyTorch checkpoint or the exported ONNX model:

```bash
# Using ONNX model:
python src/predict.py dataset/gofret/gofret_20260904_210822_505_0.png --model models/gofku_classifier.onnx

# Using PyTorch checkpoint:
python src/predict.py dataset/haku/haku_20260904_210822_505_0.png --model checkpoints/best_model.pt
```
