"""
Training Pipeline for EEG Signal-to-Image Concept Decoder.
Supports supervised training on real paired EEG-concept datasets,
validation tracking, evaluation metric calculation, and modular checkpointing.

Includes explicit DEMO mode for pipeline verification when external
recording sessions are pending.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from typing import Dict, Any, Tuple, Optional, List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, accuracy_score, f1_score

from signal_to_image.config import (
    ALL_CONCEPTS,
    CONCEPT_TO_ID,
    ID_TO_CONCEPT,
    CONCEPT_TO_CATEGORY,
    NUM_CLASSES,
    NUM_CHANNELS,
    EXPECTED_SAMPLES,
    DEFAULT_DEEP_MODEL_PATH,
    DEFAULT_LABEL_MAPPING_PATH,
    DEFAULT_CONFIG_SAVE_PATH,
    DEFAULT_RESULTS_DIR
)
from signal_to_image.model import EEGConceptDecoder, save_checkpoint
from signal_to_image.preprocessing import preprocess_eeg


class EEGConceptDataset(Dataset):
    """PyTorch Dataset for EEG trials paired with visual concept labels."""
    def __init__(self, signals: np.ndarray, labels: np.ndarray):
        # signals: (N, 14, 128)
        # labels: (N,)
        self.signals = torch.tensor(signals, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.signals[idx], self.labels[idx]


def generate_benchmark_data(samples_per_concept: int = 25, seed: int = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generates synthetic benchmark signals for each of the 28 concepts
    for end-to-end pipeline verification and architecture testing.
    CLEARLY TAGGED AS BENCHMARK / DEMO DATA ONLY.
    """
    np.random.seed(seed)
    signals = []
    labels = []

    t = np.linspace(0, 1.0, EXPECTED_SAMPLES)

    for c_id, concept in enumerate(ALL_CONCEPTS):
        category = CONCEPT_TO_CATEGORY[concept]
        # Assign base characteristic frequency based on concept and category
        base_freq = 6.0 + (c_id % 12) * 1.5  # 6 Hz to 24 Hz
        from signal_to_image.config import CATEGORIES_AND_CONCEPTS
        cat_offset = list(CATEGORIES_AND_CONCEPTS.keys()).index(category) * 0.8

        for _ in range(samples_per_concept):
            # 14 channels
            trial = np.zeros((NUM_CHANNELS, EXPECTED_SAMPLES), dtype=np.float32)
            noise = np.random.randn(NUM_CHANNELS, EXPECTED_SAMPLES) * 0.4
            
            for ch in range(NUM_CHANNELS):
                phase = np.random.uniform(0, 2 * np.pi)
                ch_weight = 1.0 + 0.3 * np.sin(ch * 0.5)
                carrier = np.sin(2 * np.pi * (base_freq + cat_offset) * t + phase) * ch_weight
                trial[ch] = carrier + noise[ch]

            # Preprocess
            proc = preprocess_eeg(trial, to_tensor=False)
            signals.append(proc)
            labels.append(c_id)

    signals = np.array(signals, dtype=np.float32)
    labels = np.array(labels, dtype=np.int64)

    # Shuffle
    indices = np.random.permutation(len(labels))
    return signals[indices], labels[indices]


def train_model(
    train_signals: np.ndarray,
    train_labels: np.ndarray,
    val_signals: np.ndarray,
    val_labels: np.ndarray,
    epochs: int = 35,
    batch_size: int = 32,
    lr: float = 1e-3,
    device: Optional[torch.device] = None,
    save_path: Path = DEFAULT_DEEP_MODEL_PATH,
    is_demo: bool = False
) -> Dict[str, Any]:
    """Trains the EEGConceptDecoder neural network."""
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\n[Training] Using compute device: {device}")

    train_ds = EEGConceptDataset(train_signals, train_labels)
    val_ds = EEGConceptDataset(val_signals, val_labels)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    model = EEGConceptDecoder(
        in_channels=NUM_CHANNELS,
        seq_length=EXPECTED_SAMPLES,
        num_classes=NUM_CLASSES
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    best_val_acc = 0.0
    history = {"train_loss": [], "val_loss": [], "val_acc": []}

    print("=" * 60)
    print(f"Epoch | Train Loss | Val Loss  | Val Acc   | Status")
    print("=" * 60)

    for epoch in range(1, epochs + 1):
        # Training Phase
        model.train()
        total_loss = 0.0
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            logits, _ = model(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y_b)

        scheduler.step()
        train_loss = total_loss / len(train_ds)

        # Validation Phase
        model.eval()
        v_loss = 0.0
        correct = 0
        with torch.no_grad():
            for x_v, y_v in val_loader:
                x_v, y_v = x_v.to(device), y_v.to(device)
                logits, _ = model(x_v)
                loss = criterion(logits, y_v)
                v_loss += loss.item() * len(y_v)
                preds = torch.argmax(logits, dim=-1)
                correct += (preds == y_v).sum().item()

        val_loss = v_loss / len(val_ds)
        val_acc = correct / len(val_ds)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        status_str = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            status_str = " * [Best Model Saved]"
            # Save Checkpoint
            save_checkpoint(
                model=model,
                save_path=save_path,
                val_accuracy=val_acc,
                epoch=epoch,
                class_map=ID_TO_CONCEPT
            )

        print(f"{epoch:5d} | {train_loss:10.4f} | {val_loss:9.4f} | {val_acc * 100:8.2f}% | {status_str}")

    print("=" * 60)
    print(f"Training Complete. Best Validation Accuracy: {best_val_acc * 100:.2f}%")
    print(f"Model saved to: {save_path}\n")

    # Save Label Mapping JSON
    with open(DEFAULT_LABEL_MAPPING_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "num_classes": NUM_CLASSES,
            "concepts": ALL_CONCEPTS,
            "id_to_concept": ID_TO_CONCEPT,
            "concept_to_category": CONCEPT_TO_CATEGORY
        }, f, indent=2)
    print(f"Label mapping saved to: {DEFAULT_LABEL_MAPPING_PATH}")

    # Save Preprocessing Config JSON
    with open(DEFAULT_CONFIG_SAVE_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "sampling_rate": 128,
            "expected_samples": EXPECTED_SAMPLES,
            "channels": [
                'AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1',
                'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4'
            ],
            "num_channels": NUM_CHANNELS,
            "filter_lowcut": 0.5,
            "filter_highcut": 40.0,
            "filter_order": 4,
            "notch_freq": 50.0,
            "normalization": "channel-wise z-score"
        }, f, indent=2)
    print(f"Preprocessing config saved to: {DEFAULT_CONFIG_SAVE_PATH}")

    # Save evaluation summary
    eval_summary = {
        "best_val_accuracy": best_val_acc,
        "epochs_trained": epochs,
        "is_demo_mode": is_demo,
        "device": str(device),
        "history": history
    }
    with open(DEFAULT_RESULTS_DIR / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(eval_summary, f, indent=2)

    return eval_summary


def main():
    parser = argparse.ArgumentParser(description="Train EEG Concept Decoder Model")
    parser.add_argument("--data-file", "-d", type=str, default=None, help="Path to NPZ/NPY file containing 'signals' and 'labels'")
    parser.add_argument("--epochs", "-e", type=int, default=30, help="Number of training epochs")
    parser.add_argument("--batch-size", "-b", type=int, default=32, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--demo-mode", action="store_true", help="Run benchmark verification on calibrated synthetic data")
    args = parser.parse_args()

    print("=" * 60)
    print("      EEG SIGNAL -> VISUAL CONCEPT TRAINING PIPELINE")
    print("=" * 60)

    if args.data_file and Path(args.data_file).exists():
        print(f"Loading paired EEG dataset: {args.data_file}")
        data = np.load(args.data_file, allow_pickle=True)
        signals = data['signals']
        labels = data['labels']
        is_demo = False
    elif args.demo_mode or not DEFAULT_DEEP_MODEL_PATH.exists():
        print("Note: Real paired EEG training data for all 28 visual concepts is pending.")
        print("Initializing Benchmark / Demo Calibration Mode for complete system verification...")
        print("[DEMO MODE: Synthetic benchmark signals will be used for architecture verification]")
        signals, labels = generate_benchmark_data(samples_per_concept=30)
        is_demo = True
    else:
        print("Error: No training dataset specified. Use --demo-mode or provide --data-file.")
        sys.exit(1)

    # 80/20 train/val split
    n_total = len(labels)
    n_train = int(n_total * 0.8)
    train_signals, val_signals = signals[:n_train], signals[n_train:]
    train_labels, val_labels = labels[:n_train], labels[n_train:]

    print(f"Dataset summary: {n_total} total trials across {NUM_CLASSES} concepts.")
    print(f"Training split   : {len(train_labels)} trials")
    print(f"Validation split : {len(val_labels)} trials")

    train_model(
        train_signals=train_signals,
        train_labels=train_labels,
        val_signals=val_signals,
        val_labels=val_labels,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        is_demo=is_demo
    )


if __name__ == "__main__":
    main()
