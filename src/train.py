import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

# Add parent directory to sys.path
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.dataset import (
    CLASSES,
    CLASS_TO_IDX,
    CatDataset,
    compute_class_weights,
    get_balanced_sampler,
    get_transforms,
    sync_splits,
)
from src.model import SUPPORTED_ARCHITECTURES, get_model


def get_default_device() -> torch.device:
    """Select the best available accelerator (MPS for Apple Silicon, CUDA, or CPU)."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def calculate_metrics(
    all_preds: torch.Tensor, all_targets: torch.Tensor
) -> Dict[str, float]:
    """Calculate accuracy, balanced accuracy, and per-class precision, recall, and F1."""
    acc = (all_preds == all_targets).float().mean().item() * 100.0

    metrics = {"accuracy": acc}
    recalls = []
    f1s = []
    for idx, name in enumerate(CLASSES):
        tp = ((all_preds == idx) & (all_targets == idx)).sum().item()
        fp = ((all_preds == idx) & (all_targets != idx)).sum().item()
        fn = ((all_preds != idx) & (all_targets == idx)).sum().item()

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )

        metrics[f"{name}_precision"] = precision * 100.0
        metrics[f"{name}_recall"] = recall * 100.0
        metrics[f"{name}_f1"] = f1 * 100.0
        recalls.append(recall * 100.0)
        f1s.append(f1 * 100.0)

    metrics["balanced_accuracy"] = sum(recalls) / len(recalls)
    metrics["macro_f1"] = sum(f1s) / len(f1s)
    return metrics


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> Tuple[float, float]:
    """Execute one training epoch."""
    model.train()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Train]", leave=False)
    for images, targets, _ in pbar:
        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = torch.argmax(outputs, dim=1)
        all_preds.append(preds.cpu())
        all_targets.append(targets.cpu())

        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    total_samples = len(loader.dataset)
    epoch_loss = running_loss / total_samples
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    epoch_acc = (all_preds == all_targets).float().mean().item() * 100.0

    return epoch_loss, epoch_acc


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int,
    total_epochs: int,
) -> Tuple[float, Dict[str, float]]:
    """Evaluate model on validation / test set."""
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_targets = []

    pbar = tqdm(loader, desc=f"Epoch {epoch}/{total_epochs} [Val]", leave=False)
    with torch.no_grad():
        for images, targets, _ in pbar:
            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * images.size(0)
            preds = torch.argmax(outputs, dim=1)
            all_preds.append(preds.cpu())
            all_targets.append(targets.cpu())

    total_samples = len(loader.dataset)
    eval_loss = running_loss / total_samples
    all_preds = torch.cat(all_preds)
    all_targets = torch.cat(all_targets)
    metrics = calculate_metrics(all_preds, all_targets)

    return eval_loss, metrics


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    epoch: int,
    arch: str,
    val_loss: float,
    val_acc: float,
    metrics: Dict[str, float],
):
    """Save full training checkpoint for resuming or inference."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {
        "epoch": epoch,
        "arch": arch,
        "num_classes": len(CLASSES),
        "classes": CLASSES,
        "class_to_idx": CLASS_TO_IDX,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "metrics": metrics,
    }
    torch.save(state, path)


def train(args):
    # Determine compute device
    if args.device:
        device = torch.device(args.device)
    else:
        device = get_default_device()

    print("=" * 60)
    print(f"Gofku Identifier - Binary Cat Classifier Training")
    print(f"Target Device       : {device.type.upper()} ({device})")
    print(f"Dataset Folder      : {args.data_dir}")
    print(f"Splits File         : {args.splits_file}")
    print(f"Model Architecture  : {args.arch}")
    print(f"Batch Size          : {args.batch_size}")
    print(f"Initial LR          : {args.lr}")
    print(f"Target Epochs       : {args.epochs}")
    print("=" * 60)

    # Synchronize dataset splits (preserves past splits and assigns new pictures 90/10)
    splits = sync_splits(
        dataset_dir=args.data_dir,
        splits_file=args.splits_file,
        train_ratio=args.train_ratio,
        seed=args.seed,
    )

    counts = splits["metadata"]["counts"]
    print(
        f"Dataset Split Summary:\n"
        f"  Total Images : {counts['total']}\n"
        f"  Train Set    : {counts['train']} ({counts['train_by_class']})\n"
        f"  Test Set     : {counts['test']} ({counts['test_by_class']})"
    )

    if args.sync_only:
        print("Sync complete (--sync-only specified). Exiting without training.")
        return

    if counts["train"] == 0 or counts["test"] == 0:
        raise ValueError("Train or test set is empty. Please check your dataset directory.")

    # Data loaders
    train_transform, eval_transform = get_transforms(image_size=args.image_size)
    train_dataset = CatDataset(splits["train"], transform=train_transform)
    test_dataset = CatDataset(splits["test"], transform=eval_transform)

    if not args.no_balanced_sampler:
        train_sampler = get_balanced_sampler(splits["train"], num_classes=len(CLASSES))
        train_shuffle = False
        print("Batch Balancing     : WeightedRandomSampler (equal 50/50 Gofret vs Haku per mini-batch)")
    else:
        train_sampler = None
        train_shuffle = True
        print("Batch Balancing     : Standard uniform random shuffle (unbalanced batches)")

    # On Apple Silicon MPS, pin_memory=False avoids unnecessary warnings/overhead
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=train_shuffle,
        sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=False,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=False,
    )

    # Class-weighted loss
    # When WeightedRandomSampler is active, batches already contain a 50/50 distribution.
    # If standard sampling is used, class_weights are enabled by default.
    if args.use_class_weights or (args.no_balanced_sampler and not args.no_class_weights):
        class_weights = compute_class_weights(splits["train"], num_classes=len(CLASSES)).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights)
        print(f"Loss Function       : CrossEntropyLoss with class weights: {dict(zip(CLASSES, [round(w, 3) for w in class_weights.tolist()]))}")
    else:
        criterion = nn.CrossEntropyLoss()
        print("Loss Function       : Standard CrossEntropyLoss (mini-batches balanced by sampler)")

    # Model instantiation
    arch = args.arch
    start_epoch = 1
    best_val_acc = 0.0
    best_balanced_acc = 0.0
    best_val_loss = float("inf")

    model = get_model(arch=arch, num_classes=len(CLASSES), pretrained=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=1e-6
    )

    # Check for resume or fine-tune
    if args.resume:
        if not os.path.exists(args.resume):
            raise FileNotFoundError(f"Resume checkpoint '{args.resume}' not found.")
        print(f"Resuming exact state from checkpoint: {args.resume}")
        chk = torch.load(args.resume, map_location=device)
        arch = chk.get("arch", arch)
        model = get_model(arch=arch, num_classes=len(CLASSES), pretrained=False)
        model.load_state_dict(chk["model_state_dict"])
        optimizer.load_state_dict(chk["optimizer_state_dict"])
        if chk.get("scheduler_state_dict") and scheduler:
            scheduler.load_state_dict(chk["scheduler_state_dict"])
        start_epoch = chk["epoch"] + 1
        best_val_acc = chk.get("val_acc", 0.0)
        best_balanced_acc = chk.get("metrics", {}).get("balanced_accuracy", best_val_acc)
        best_val_loss = chk.get("val_loss", float("inf"))
        print(f"Resuming at epoch {start_epoch} (best previous val acc: {best_val_acc:.2f}%, balanced acc: {best_balanced_acc:.2f}%)")

    elif args.fine_tune:
        if not os.path.exists(args.fine_tune):
            raise FileNotFoundError(f"Fine-tune checkpoint '{args.fine_tune}' not found.")
        print(f"Fine-tuning from prior weights: {args.fine_tune}")
        chk = torch.load(args.fine_tune, map_location=device)
        arch = chk.get("arch", arch)
        model = get_model(arch=arch, num_classes=len(CLASSES), pretrained=False)
        model.load_state_dict(chk["model_state_dict"])
        print(f"Loaded weights successfully. Starting new training run with lr={args.lr}")

    model = model.to(device)

    best_model_path = os.path.join(args.checkpoint_dir, "best_model.pt")
    last_model_path = os.path.join(args.checkpoint_dir, "last_checkpoint.pt")

    print(f"\nStarting training on {device} for {args.epochs - start_epoch + 1} epoch(s)...")
    print("-" * 60)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epoch=epoch,
            total_epochs=args.epochs,
        )

        val_loss, metrics = evaluate(
            model=model,
            loader=test_loader,
            criterion=criterion,
            device=device,
            epoch=epoch,
            total_epochs=args.epochs,
        )

        scheduler.step()
        elapsed = time.time() - t0

        val_acc = metrics["accuracy"]
        balanced_acc = metrics["balanced_accuracy"]
        gofret_rec = metrics["gofret_recall"]
        haku_rec = metrics["haku_recall"]
        gofret_f1 = metrics["gofret_f1"]
        haku_f1 = metrics["haku_f1"]

        # Track best model by balanced accuracy to ensure fair recognition across both cats
        is_best = balanced_acc > best_balanced_acc or (
            balanced_acc == best_balanced_acc and val_loss < best_val_loss
        )
        status_marker = "★ [BEST]" if is_best else ""

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.1f}% | "
            f"Test BalAcc: {balanced_acc:.1f}%, Acc: {val_acc:.1f}% | "
            f"Gofret (Rec: {gofret_rec:.1f}%, F1: {gofret_f1:.1f}%) | "
            f"Haku (Rec: {haku_rec:.1f}%, F1: {haku_f1:.1f}%) {status_marker}"
        )

        # Save last checkpoint
        save_checkpoint(
            path=last_model_path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            epoch=epoch,
            arch=arch,
            val_loss=val_loss,
            val_acc=val_acc,
            metrics=metrics,
        )

        # Save best model
        if is_best:
            best_balanced_acc = balanced_acc
            best_val_acc = val_acc
            best_val_loss = val_loss
            save_checkpoint(
                path=best_model_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch=epoch,
                arch=arch,
                val_loss=val_loss,
                val_acc=val_acc,
                metrics=metrics,
            )

    print("-" * 60)
    print(f"Training Complete! Best Test Balanced Accuracy: {best_balanced_acc:.2f}% (Raw Acc: {best_val_acc:.2f}%)")
    print(f"Best model checkpoint saved at: {best_model_path}")

    # Export to ONNX if requested
    if args.export_onnx:
        print("\nExporting best model to ONNX...")
        from src.export_onnx import export_to_onnx

        export_to_onnx(
            checkpoint_path=best_model_path,
            output_path=args.onnx_output,
            image_size=args.image_size,
            dynamic_batch=args.dynamic_batch,
            with_softmax=True,
        )


def main():
    parser = argparse.ArgumentParser(description="Train Gofret vs Haku Binary Classifier on Apple Silicon")
    parser.add_argument("--data-dir", type=str, default="dataset", help="Path to dataset directory")
    parser.add_argument("--splits-file", type=str, default="dataset_splits.json", help="Path to split JSON file")
    parser.add_argument("--train-ratio", type=float, default=0.9, help="Ratio for training split (default: 0.9)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for data split partitioning")
    parser.add_argument(
        "--arch",
        type=str,
        default="mobilenet_v3_large",
        choices=list(SUPPORTED_ARCHITECTURES.keys()),
        help="Model architecture (default: mobilenet_v3_large)",
    )
    parser.add_argument("--epochs", type=int, default=15, help="Total number of epochs to train")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for training and evaluation")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay for optimizer")
    parser.add_argument("--image-size", type=int, default=224, help="Image resolution for model input")
    parser.add_argument("--num-workers", type=int, default=0, help="Number of DataLoader worker processes (default: 0)")
    parser.add_argument("--device", type=str, default=None, help="Device to use ('mps', 'cuda', 'cpu')")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume training from")
    parser.add_argument(
        "--fine-tune",
        type=str,
        default=None,
        help="Path to checkpoint to continue training from with new data (resets optimizer)",
    )
    parser.add_argument("--export-onnx", action="store_true", help="Automatically export best model to ONNX after training")
    parser.add_argument("--onnx-output", type=str, default="models/gofku_classifier.onnx", help="Path for exported ONNX file")
    parser.add_argument(
        "--dynamic-batch",
        action="store_true",
        help="Use dynamic batch size for ONNX export (default: static batch size 1 for Apple Neural Engine / CoreML)",
    )
    parser.add_argument("--no-class-weights", action="store_true", help="Disable class imbalance loss weighting")
    parser.add_argument(
        "--no-balanced-sampler",
        action="store_true",
        help="Disable WeightedRandomSampler and use standard uniform random shuffle",
    )
    parser.add_argument(
        "--use-class-weights",
        action="store_true",
        help="Explicitly apply class weights to loss even when balanced sampler is active",
    )
    parser.add_argument("--sync-only", action="store_true", help="Only sync splits JSON without running training")

    args = parser.parse_args()
    train(args)


if __name__ == "__main__":
    main()
