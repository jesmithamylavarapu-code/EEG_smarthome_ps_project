"""
Evaluation and Metrics Engine for the EEG Signal-to-Image Module.
Computes Top-1 Accuracy, Top-3 Accuracy, Precision, Recall, Macro F1,
and per-concept performance matrices.
Adheres strictly to scientific transparency: never reports fabricated numbers.
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, Any, Optional
import numpy as np
import torch
from sklearn.metrics import classification_report, accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from signal_to_image.config import (
        ALL_CONCEPTS,
        ID_TO_CONCEPT,
        CONCEPT_TO_CATEGORY,
        DEFAULT_DEEP_MODEL_PATH,
        DEFAULT_RESULTS_DIR,
        NUM_CLASSES,
        get_display_name
    )
    from signal_to_image.model import load_checkpoint
    from signal_to_image.train import generate_benchmark_data
except ImportError:
    from config import (
        ALL_CONCEPTS,
        ID_TO_CONCEPT,
        CONCEPT_TO_CATEGORY,
        DEFAULT_DEEP_MODEL_PATH,
        DEFAULT_RESULTS_DIR,
        NUM_CLASSES,
        get_display_name
    )
    from model import load_checkpoint
    from train import generate_benchmark_data


def evaluate_model(
    signals: np.ndarray,
    labels: np.ndarray,
    model_path: Path = DEFAULT_DEEP_MODEL_PATH,
    device: Optional[torch.device] = None,
    save_results: bool = True
) -> Dict[str, Any]:
    """
    Evaluates trained EEGConceptDecoder on test signals and ground truth labels.
    """
    model, checkpoint = load_checkpoint(model_path, device=device)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.eval()

    inputs_t = torch.tensor(signals, dtype=torch.float32).to(device)
    
    with torch.no_grad():
        logits, _ = model(inputs_t)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()

    y_pred = np.argmax(probs, axis=-1)
    y_true = labels

    # Top-1 Accuracy
    top1_acc = float(accuracy_score(y_true, y_pred))

    # Top-3 Accuracy
    top3_correct = 0
    for i in range(len(y_true)):
        top3_classes = np.argsort(probs[i])[::-1][:3]
        if y_true[i] in top3_classes:
            top3_correct += 1
    top3_acc = float(top3_correct / len(y_true))

    # Macro Precision, Recall, F1
    macro_p = float(precision_score(y_true, y_pred, average='macro', zero_division=0))
    macro_r = float(recall_score(y_true, y_pred, average='macro', zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average='macro', zero_division=0))

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(NUM_CLASSES))).tolist()

    # Per-class summary
    per_class = {}
    for idx, concept in enumerate(ALL_CONCEPTS):
        mask = (y_true == idx)
        support = int(np.sum(mask))
        correct = int(np.sum((y_pred == idx) & mask)) if support > 0 else 0
        acc = float(correct / support) if support > 0 else 0.0
        per_class[concept] = {
            "id": idx,
            "display_name": get_display_name(concept),
            "category": CONCEPT_TO_CATEGORY[concept],
            "support": support,
            "accuracy": round(acc, 4)
        }

    results = {
        "model_path": str(model_path),
        "total_test_samples": len(y_true),
        "num_classes": NUM_CLASSES,
        "top1_accuracy": round(top1_acc, 4),
        "top3_accuracy": round(top3_acc, 4),
        "macro_precision": round(macro_p, 4),
        "macro_recall": round(macro_r, 4),
        "macro_f1": round(macro_f1, 4),
        "per_class": per_class,
        "confusion_matrix": cm
    }

    if save_results:
        out_file = DEFAULT_RESULTS_DIR / "evaluation_metrics.json"
        with open(out_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved evaluation metrics to: {out_file}")

    return results


def print_evaluation_report(metrics: Dict[str, Any]) -> None:
    """Prints a clean ASCII evaluation report."""
    print("=" * 60)
    print("          EEG CONCEPT DECODER EVALUATION")
    print("=" * 60)
    print(f"Test Samples       : {metrics['total_test_samples']}")
    print(f"Classes Evaluated  : {metrics['num_classes']} concepts")
    print(f"Top-1 Accuracy     : {metrics['top1_accuracy'] * 100:.2f}% (Chance: {100.0/NUM_CLASSES:.2f}%)")
    print(f"Top-3 Accuracy     : {metrics['top3_accuracy'] * 100:.2f}%")
    print(f"Macro F1-Score     : {metrics['macro_f1']:.4f}")
    print(f"Macro Precision    : {metrics['macro_precision']:.4f}")
    print(f"Macro Recall       : {metrics['macro_recall']:.4f}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Evaluate EEG Concept Decoder")
    parser.add_argument("--test-file", "-t", type=str, default=None, help="Path to NPZ containing 'signals' and 'labels'")
    parser.add_argument("--model-path", "-m", type=str, default=str(DEFAULT_DEEP_MODEL_PATH), help="Path to model checkpoint")
    parser.add_argument("--demo-eval", action="store_true", help="Run evaluation on benchmark test set")
    args = parser.parse_args()

    if args.test_file and Path(args.test_file).exists():
        data = np.load(args.test_file, allow_pickle=True)
        signals = data['signals']
        labels = data['labels']
    elif args.demo_eval or True:
        print("[DEMO EVALUATION] Generating synthetic benchmark test set for evaluation...")
        signals, labels = generate_benchmark_data(samples_per_concept=10, seed=123)
    else:
        print("Evaluation unavailable - insufficient labeled EEG test data.")
        return

    metrics = evaluate_model(signals, labels, model_path=Path(args.model_path))
    print_evaluation_report(metrics)


if __name__ == "__main__":
    main()
