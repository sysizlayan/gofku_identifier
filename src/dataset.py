import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
CLASSES = ["gofret", "haku"]
CLASS_TO_IDX = {name: idx for idx, name in enumerate(CLASSES)}
IDX_TO_CLASS = {idx: name for idx, name in enumerate(CLASSES)}


def find_image_files(directory: str) -> List[str]:
    """Find all valid image files in a directory recursively, excluding hidden files."""
    images = []
    dir_path = Path(directory)
    if not dir_path.exists():
        return images

    for root, _, files in os.walk(directory):
        for file in sorted(files):
            if file.startswith("."):
                continue
            ext = os.path.splitext(file)[1].lower()
            if ext in VALID_EXTENSIONS:
                # Store path normalized with forward slashes
                rel_path = os.path.relpath(os.path.join(root, file))
                images.append(rel_path.replace("\\", "/"))
    return sorted(images)


def sync_splits(
    dataset_dir: str = "dataset",
    splits_file: str = "dataset_splits.json",
    train_ratio: float = 0.9,
    seed: int = 42,
) -> Dict:
    """
    Sync dataset files with dataset_splits.json.
    
    Guarantees:
    1. Existing split assignments are NEVER shuffled or reassigned, preserving history.
    2. Any newly added pictures are assigned to train/test in accordance with train_ratio (default 90/10).
    3. Missing files are cleaned up.
    """
    existing_splits = None
    if os.path.exists(splits_file):
        try:
            with open(splits_file, "r", encoding="utf-8") as f:
                existing_splits = json.load(f)
        except Exception as e:
            print(f"Warning: Could not read existing {splits_file}: {e}. Re-creating.")

    # Track already assigned paths
    known_paths = set()
    train_samples = []
    test_samples = []

    if existing_splits and "train" in existing_splits and "test" in existing_splits:
        for item in existing_splits["train"]:
            if os.path.exists(item["path"]):
                train_samples.append(item)
                known_paths.add(item["path"])
            else:
                print(f"Notice: removing missing train image {item['path']}")

        for item in existing_splits["test"]:
            if os.path.exists(item["path"]):
                test_samples.append(item)
                known_paths.add(item["path"])
            else:
                print(f"Notice: removing missing test image {item['path']}")

    # Scan current dataset directory for each class
    new_samples_by_class = {cls_name: [] for cls_name in CLASSES}
    for cls_name in CLASSES:
        cls_dir = os.path.join(dataset_dir, cls_name)
        disk_images = find_image_files(cls_dir)
        for img_path in disk_images:
            if img_path not in known_paths:
                new_samples_by_class[cls_name].append(img_path)

    # Deterministically partition newly discovered images
    rng = random.Random(seed)
    total_new = sum(len(v) for v in new_samples_by_class.values())

    if total_new > 0:
        print(f"Found {total_new} new image(s) to add to dataset splits:")
        for cls_name, paths in new_samples_by_class.items():
            if not paths:
                continue
            rng.shuffle(paths)
            label = CLASS_TO_IDX[cls_name]
            num_total = len(paths)
            num_train = int(round(num_total * train_ratio))
            # If train_ratio > 0 but round gave 0, give at least 1 to train if >= 1
            if num_train == 0 and num_total > 0 and train_ratio >= 0.5:
                num_train = 1
            # If test would be empty when there are multiple images and ratio < 1.0
            if num_train == num_total and num_total >= 10 and train_ratio < 1.0:
                num_train = num_total - 1

            new_train_paths = paths[:num_train]
            new_test_paths = paths[num_train:]

            for p in new_train_paths:
                train_samples.append({"path": p, "label": label, "class_name": cls_name})
            for p in new_test_paths:
                test_samples.append({"path": p, "label": label, "class_name": cls_name})

            print(
                f"  - [{cls_name}]: {num_total} new images -> {len(new_train_paths)} train, {len(new_test_paths)} test"
            )

    # Sort paths for stable json output
    train_samples.sort(key=lambda x: x["path"])
    test_samples.sort(key=lambda x: x["path"])

    splits_data = {
        "metadata": {
            "last_updated": datetime.now().isoformat(),
            "train_ratio": train_ratio,
            "classes": CLASSES,
            "class_to_idx": CLASS_TO_IDX,
            "counts": {
                "total": len(train_samples) + len(test_samples),
                "train": len(train_samples),
                "test": len(test_samples),
                "train_by_class": {
                    cls_name: sum(1 for s in train_samples if s["label"] == idx)
                    for cls_name, idx in CLASS_TO_IDX.items()
                },
                "test_by_class": {
                    cls_name: sum(1 for s in test_samples if s["label"] == idx)
                    for cls_name, idx in CLASS_TO_IDX.items()
                },
            },
        },
        "train": train_samples,
        "test": test_samples,
    }

    with open(splits_file, "w", encoding="utf-8") as f:
        json.dump(splits_data, f, indent=2)

    return splits_data


def compute_class_weights(samples: List[Dict], num_classes: int = 2) -> torch.Tensor:
    """
    Compute inverse-frequency class weights for CrossEntropyLoss to mitigate class imbalance.
    weight_c = total_samples / (num_classes * count_c)
    """
    counts = [0] * num_classes
    for s in samples:
        counts[s["label"]] += 1

    total = sum(counts)
    weights = []
    for c in counts:
        if c > 0:
            weights.append(total / (num_classes * c))
        else:
            weights.append(1.0)
    return torch.tensor(weights, dtype=torch.float32)


def get_balanced_sampler(samples: List[Dict], num_classes: int = 2) -> WeightedRandomSampler:
    """
    Create a WeightedRandomSampler that samples each class with equal probability (50/50 for binary),
    mitigating batch-level majority class bias.
    """
    counts = [0] * num_classes
    for s in samples:
        counts[s["label"]] += 1

    class_weights = [1.0 / c if c > 0 else 0.0 for c in counts]
    sample_weights = [class_weights[s["label"]] for s in samples]
    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(samples),
        replacement=True,
    )
    return sampler


def get_transforms(image_size: int = 224) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return (train_transform, eval_transform)."""
    imagenet_mean = [0.485, 0.456, 0.406]
    imagenet_std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((image_size + 32, image_size + 32)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=imagenet_mean, std=imagenet_std),
    ])

    return train_transform, eval_transform


class CatDataset(Dataset):
    """PyTorch Dataset loading samples from split definitions."""

    def __init__(self, samples: List[Dict], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int, str]:
        item = self.samples[idx]
        img_path = item["path"]
        label = item["label"]

        try:
            with Image.open(img_path) as img:
                img = img.convert("RGB")
                if self.transform is not None:
                    img = self.transform(img)
                return img, label, img_path
        except Exception as e:
            raise RuntimeError(f"Error loading image '{img_path}': {e}")

