"""
Training pipeline for the Imagined-Speech EEG Module.

Executes end-to-end supervised training with real-time validation tracking,
learning rate scheduling, model checkpointing, loss/accuracy curve visualization,
and automatic post-training test evaluation.
"""

import argparse
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from config import (
    DEFAULT_DATA_DIR,
    DEFAULT_CACHE_DIR,
    DEFAULT_MODEL_DIR,
    DEFAULT_RESULTS_DIR,
    DEFAULT_MODEL_PATH,
    BATCH_SIZE,
    LEARNING_RATE,
    WEIGHT_DECAY,
    EPOCHS,
    RANDOM_SEED,
    INCLUDE_REST
)
from dataset import get_dataloaders
from model import build_model, save_checkpoint, load_checkpoint
from evaluate import run_evaluation


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Sets random seeds for reproducible experiments."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device
) -> Tuple[float, float]:
    """Runs a single training epoch."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for signals, targets in dataloader:
        signals = signals.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        outputs = model(signals)
        loss = criterion(outputs, targets)
        loss.backward()

        # Gradient clipping for stable training
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        running_loss += loss.item() * len(targets)
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += len(targets)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def validate_one_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    criterion: nn.Module,
    device: torch.device
) -> Tuple[float, float]:
    """Runs a validation epoch."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for signals, targets in dataloader:
            signals = signals.to(device)
            targets = targets.to(device)

            outputs = model(signals)
            loss = criterion(outputs, targets)

            running_loss += loss.item() * len(targets)
            preds = outputs.argmax(dim=1)
            correct += (preds == targets).sum().item()
            total += len(targets)

    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Path
) -> None:
    """Plots and saves loss and accuracy history curves."""
    epochs = range(1, len(history['train_loss']) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    # Loss curve
    ax1.plot(epochs, history['train_loss'], 'b-', label='Train Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r--', label='Val Loss', linewidth=2)
    ax1.set_title('Training & Validation Loss', fontsize=13)
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel('Cross-Entropy Loss', fontsize=11)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)

    # Accuracy curve
    train_acc_pct = [acc * 100 for acc in history['train_acc']]
    val_acc_pct = [acc * 100 for acc in history['val_acc']]
    ax2.plot(epochs, train_acc_pct, 'b-', label='Train Accuracy', linewidth=2)
    ax2.plot(epochs, val_acc_pct, 'r--', label='Val Accuracy', linewidth=2)
    ax2.set_title('Training & Validation Accuracy (%)', fontsize=13)
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel('Accuracy (%)', fontsize=11)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()
    print(f"Saved training history curves to: {save_path}")


def train_speech_decoder(
    model_name: str = "DeepEEGNet",
    epochs: int = EPOCHS,
    batch_size: int = BATCH_SIZE,
    learning_rate: float = LEARNING_RATE,
    weight_decay: float = WEIGHT_DECAY,
    include_rest: bool = INCLUDE_REST,
    raw_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    model_save_path: Optional[Path] = None,
    results_dir: Optional[Path] = None,
    seed: int = RANDOM_SEED
) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Main training routine.
    """
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_save_path = Path(model_save_path or DEFAULT_MODEL_PATH)
    results_dir = Path(results_dir or DEFAULT_RESULTS_DIR)
    results_dir.mkdir(parents=True, exist_ok=True)
    model_save_path.parent.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 68)
    print(f"  STARTING IMAGINED-SPEECH EEG TRAINING PIPELINE")
    print("=" * 68)
    print(f"Model Architecture  : {model_name}")
    print(f"Include REST Class  : {include_rest}")
    print(f"Device              : {device}")
    print(f"Epochs              : {epochs}")
    print(f"Batch Size          : {batch_size}")
    print(f"Initial LR          : {learning_rate}")
    print(f"Model Checkpoint    : {model_save_path}")
    print("=" * 68)

    # 1. Load data
    train_loader, val_loader, test_loader, class_map = get_dataloaders(
        raw_dir=raw_dir,
        cache_dir=cache_dir,
        include_rest=include_rest,
        batch_size=batch_size
    )

    num_classes = len(class_map)
    print(f"\nLoaded dataset with {num_classes} classes:")
    for cid, cname in sorted(class_map.items()):
        print(f"  Class {cid}: {cname}")

    # 2. Build model dynamically sized to num_classes
    model = build_model(model_name=model_name, num_classes=num_classes).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Instantiated {model_name} with {param_count:,} trainable parameters.")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }

    best_val_loss = float('inf')
    best_val_acc = 0.0
    best_epoch = 0

    t_start = time.time()
    print("\nTraining Progress:")
    print(f"{'Epoch':<8} {'Train Loss':<14} {'Train Acc':<14} {'Val Loss':<14} {'Val Acc':<14} {'LR':<10}")
    print("-" * 74)

    for epoch in range(1, epochs + 1):
        t_epoch = time.time()
        current_lr = optimizer.param_groups[0]['lr']

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate_one_epoch(model, val_loader, criterion, device)
        scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        # Checkpoint if validation loss improves or acc improves with reasonable loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch
            save_checkpoint(
                path=model_save_path,
                model=model,
                model_name=model_name,
                class_map=class_map,
                extra_metadata={
                    'best_epoch': best_epoch,
                    'best_val_loss': best_val_loss,
                    'best_val_acc': best_val_acc,
                    'include_rest': include_rest
                }
            )
            saved_marker = " * BEST"
        else:
            saved_marker = ""

        print(
            f"{epoch:<8d} {train_loss:<14.4f} {train_acc*100:<13.2f}% "
            f"{val_loss:<14.4f} {val_acc*100:<13.2f}% {current_lr:<10.6f}{saved_marker}"
        )

    total_time = time.time() - t_start
    print("-" * 74)
    print(f"Training completed in {total_time:.2f}s ({total_time/epochs:.2f}s/epoch)")
    print(f"Best Validation Loss: {best_val_loss:.4f} (Acc: {best_val_acc*100:.2f}%) at Epoch {best_epoch}")

    # Plot training curves
    curves_path = results_dir / "training_curves.png"
    plot_training_curves(history, curves_path)

    # 3. Load best saved model for evaluation on test set
    print(f"\nLoading best checkpoint from epoch {best_epoch} for test evaluation...")
    best_model, _ = load_checkpoint(model_save_path, device=device)

    # 4. Run test set evaluation
    test_results = run_evaluation(
        model=best_model,
        test_loader=test_loader,
        class_map=class_map,
        device=device,
        output_dir=results_dir,
        split_name="Test"
    )

    return best_model, test_results


def main():
    parser = argparse.ArgumentParser(description="Train Imagined-Speech EEG Classifier")
    parser.add_argument("--model", type=str, default="DeepEEGNet", choices=["DeepEEGNet", "EEGNet"], help="Model architecture")
    parser.add_argument("--epochs", type=int, default=EPOCHS, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate")
    parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY, help="Weight decay")
    parser.add_argument("--include-rest", action="store_true", help="Include REST class (9 classes total)")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR), help="Path to raw EEGIS dataset")
    parser.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR), help="Path to data cache directory")
    parser.add_argument("--output-model", type=str, default=str(DEFAULT_MODEL_PATH), help="Path to save best model checkpoint")
    parser.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR), help="Path to save results")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help="Random seed")
    args = parser.parse_args()

    train_speech_decoder(
        model_name=args.model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        include_rest=args.include_rest,
        raw_dir=Path(args.data_dir),
        cache_dir=Path(args.cache_dir),
        model_save_path=Path(args.output_model),
        results_dir=Path(args.results_dir),
        seed=args.seed
    )


if __name__ == "__main__":
    main()
