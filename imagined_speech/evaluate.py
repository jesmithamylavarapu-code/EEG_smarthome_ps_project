"""
Evaluation module for the Imagined-Speech EEG Module.

Loads trained model checkpoints and computes comprehensive, scientifically rigorous
performance metrics on test data:
  - Overall Test Accuracy
  - Macro & Weighted Precision, Recall, F1-Score
  - Per-Class Performance Breakdown
  - Confusion Matrix (printed and saved as image)
  - Saves detailed JSON and CSV evaluation reports
"""

import argparse
import json
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report
)

from config import (
    DEFAULT_MODEL_PATH,
    DEFAULT_RESULTS_DIR,
    DEFAULT_DATA_DIR,
    DEFAULT_CACHE_DIR,
    BATCH_SIZE
)
from dataset import get_dataloaders
from model import load_checkpoint


def run_evaluation(
    model: nn.Module,
    test_loader: DataLoader,
    class_map: Dict[int, str],
    device: Optional[torch.device] = None,
    output_dir: Optional[Path] = None,
    split_name: str = "Test"
) -> Dict[str, Any]:
    """
    Evaluates a PyTorch model on a given DataLoader and generates all performance metrics.
    """
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    output_dir = Path(output_dir or DEFAULT_RESULTS_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    model.eval()
    all_preds = []
    all_targets = []
    all_probs = []

    with torch.no_grad():
        for signals, targets in test_loader:
            signals = signals.to(device)
            outputs = model(signals)
            probs = torch.softmax(outputs, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(targets.numpy())
            all_probs.extend(probs.cpu().numpy())

    all_preds = np.array(all_preds)
    all_targets = np.array(all_targets)
    all_probs = np.array(all_probs)

    num_classes = len(class_map)
    labels = list(range(num_classes))
    target_names = [class_map[i] for i in labels]

    # Metrics
    acc = float(accuracy_score(all_targets, all_preds))
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        all_targets, all_preds, labels=labels, average='macro', zero_division=0
    )
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(
        all_targets, all_preds, labels=labels, average='weighted', zero_division=0
    )
    cm = confusion_matrix(all_targets, all_preds, labels=labels)

    # Per-class metrics
    p_class, r_class, f1_class, sup_class = precision_recall_fscore_support(
        all_targets, all_preds, labels=labels, average=None, zero_division=0
    )

    per_class_results = {}
    for i, name in enumerate(target_names):
        per_class_results[name] = {
            'class_id': int(i),
            'precision': float(p_class[i]),
            'recall': float(r_class[i]),
            'f1_score': float(f1_class[i]),
            'support': int(sup_class[i])
        }

    results = {
        'split': split_name,
        'num_samples': int(len(all_targets)),
        'num_classes': int(num_classes),
        'accuracy': acc,
        'chance_level': float(1.0 / num_classes),
        'macro_precision': float(prec_macro),
        'macro_recall': float(rec_macro),
        'macro_f1': float(f1_macro),
        'weighted_precision': float(prec_weighted),
        'weighted_recall': float(rec_weighted),
        'weighted_f1': float(f1_weighted),
        'per_class': per_class_results,
        'confusion_matrix': cm.tolist(),
        'target_names': target_names
    }

    # Print summary to console
    print("\n" + "=" * 68)
    print(f"       MEASURED PERFORMANCE REPORT [{split_name.upper()} SET]")
    print("=" * 68)
    print(f"Total Samples    : {len(all_targets)}")
    print(f"Number of Classes: {num_classes}")
    print(f"Accuracy         : {acc * 100:.2f}% (Theoretical Chance: {100 / num_classes:.2f}%)")
    print(f"Macro F1-Score   : {f1_macro:.4f}")
    print(f"Weighted F1-Score: {f1_weighted:.4f}")
    print("-" * 68)
    print(f"{'CLASS / WORD':<15} {'PRECISION':<12} {'RECALL':<12} {'F1-SCORE':<12} {'SUPPORT':<8}")
    print("-" * 68)
    for name, m in per_class_results.items():
        print(f"{name:<15} {m['precision']:<12.4f} {m['recall']:<12.4f} {m['f1_score']:<12.4f} {m['support']:<8}")
    print("=" * 68)

    # Print Confusion Matrix Table
    print("\nCONFUSION MATRIX:")
    header = "       " + "".join([f"{name[:5]:>7}" for name in target_names])
    print(header)
    for i, name in enumerate(target_names):
        row_str = f"{name[:6]:<7}" + "".join([f"{cm[i, j]:>7d}" for j in range(num_classes)])
        print(row_str)
    print()

    # Plot and save confusion matrix figure
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=target_names,
        yticklabels=target_names,
        title=f"Confusion Matrix ({split_name} Set - Acc: {acc*100:.1f}%)",
        ylabel='True Label',
        xlabel='Predicted Label'
    )
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    # Annotate numbers in confusion matrix
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], 'd'),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )

    fig.tight_layout()
    cm_path = output_dir / f"confusion_matrix_{split_name.lower()}.png"
    plt.savefig(cm_path, dpi=200)
    plt.close()
    print(f"Saved confusion matrix figure to: {cm_path}")

    # Save metrics JSON
    metrics_path = output_dir / f"evaluation_{split_name.lower()}.json"
    with open(metrics_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Saved evaluation metrics to: {metrics_path}")

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained Imagined-Speech EEG Model")
    parser.add_argument("--model-path", type=str, default=str(DEFAULT_MODEL_PATH), help="Path to .pt checkpoint")
    parser.add_argument("--data-dir", type=str, default=str(DEFAULT_DATA_DIR), help="Path to raw EEGIS data")
    parser.add_argument("--cache-dir", type=str, default=str(DEFAULT_CACHE_DIR), help="Path to cache directory")
    parser.add_argument("--results-dir", type=str, default=str(DEFAULT_RESULTS_DIR), help="Path to results directory")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size")
    args = parser.parse_args()

    model_path = Path(args.model_path)
    if not model_path.exists():
        print(f"Error: Model checkpoint not found at {model_path}.")
        print("Please train the model first by running: python train.py")
        return

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Loading checkpoint from: {model_path} onto {device}...")
    model, checkpoint = load_checkpoint(model_path, device=device)

    class_map = checkpoint['class_map']
    # Check if REST was included
    include_rest = (checkpoint['num_classes'] == 9)

    print(f"Loaded {checkpoint['model_name']} with {checkpoint['num_classes']} classes:")
    for cid, cname in sorted(class_map.items()):
        print(f"  Class {cid}: {cname}")

    _, _, test_loader, _ = get_dataloaders(
        raw_dir=Path(args.data_dir),
        cache_dir=Path(args.cache_dir),
        include_rest=include_rest,
        batch_size=args.batch_size
    )

    run_evaluation(
        model=model,
        test_loader=test_loader,
        class_map=class_map,
        device=device,
        output_dir=Path(args.results_dir),
        split_name="Test"
    )


if __name__ == "__main__":
    main()
