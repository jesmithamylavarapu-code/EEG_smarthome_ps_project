import os
import glob
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    f1_score,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

from preprocess import load_and_preprocess
from model1_baseline import run_baseline_model
from model2_eegtcnet import train_model2
from model3_pyraconvtnet import train_pyraconvtnet


def evaluate_torch_model(model, X_test, y_test, device="cpu"):
    model.eval()
    tensor_x = torch.tensor(X_test[:, np.newaxis, :, :], dtype=torch.float32).to(device)
    with torch.no_grad():
        logits = model(tensor_x)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        preds = torch.argmax(logits, dim=1).cpu().numpy()

    acc = accuracy_score(y_test, preds)
    bacc = balanced_accuracy_score(y_test, preds)
    auc = roc_auc_score(y_test, probs)
    f1 = f1_score(y_test, preds, zero_division=0)
    cm = confusion_matrix(y_test, preds)
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    return {
        "Accuracy": acc,
        "Balanced_Acc": bacc,
        "ROC_AUC": auc,
        "F1_Score": f1,
        "Sensitivity": sensitivity,
        "Specificity": specificity
    }


def main():
    # 1. Locate dataset file
    mat_path = "Data/sample_subject.mat"
    if not os.path.exists(mat_path):
        mat_path = "data/sample_subject.mat"
    if not os.path.exists(mat_path):
        mats = glob.glob("Data/*.mat") + glob.glob("data/*.mat")
        if not mats:
            print("ERROR: No .mat files found in 'Data/' directory!")
            return
        mat_path = mats[0]

    print("=" * 75)
    print("      FORMAL MULTI-MODEL PERFORMANCE EVALUATION & BENCHMARKING")
    print("=" * 75)
    print(f"Loading Dataset: {mat_path}\n")

    X, y, _, _ = load_and_preprocess(mat_path)

    # 2. Stratified Train/Test Split (80% Train, 20% Holdout Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    print(f"Dataset Split: Train = {len(y_train)} trials, Test = {len(y_test)} trials")
    print(f"Test Class Balance: Targets = {np.sum(y_test == 1)}, Non-Targets = {np.sum(y_test == 0)}\n")

    results = {}

    # --- 3. Evaluate Model 1: xDAWN + sLDA ---
    print("--> Training & Evaluating Model 1 (Classical: xDAWN + sLDA)...")
    m1_pipeline = run_baseline_model(X_train, y_train)
    m1_probs = m1_pipeline.predict_proba(X_test)[:, 1]
    m1_preds = m1_pipeline.predict(X_test)

    cm1 = confusion_matrix(y_test, m1_preds)
    tn, fp, fn, tp = cm1.ravel()
    results["Model 1: xDAWN + sLDA"] = {
        "Accuracy": accuracy_score(y_test, m1_preds),
        "Balanced_Acc": balanced_accuracy_score(y_test, m1_preds),
        "ROC_AUC": roc_auc_score(y_test, m1_probs),
        "F1_Score": f1_score(y_test, m1_preds, zero_division=0),
        "Sensitivity": tp / (tp + fn) if (tp + fn) > 0 else 0.0,
        "Specificity": tn / (tn + fp) if (tn + fp) > 0 else 0.0
    }

    # --- 4. Evaluate Model 2: EEG-TCNet + LSTM ---
    print("\n--> Training & Evaluating Model 2 (Base Paper: EEG-TCNet + LSTM)...")
    m2_net = train_model2(X_train, y_train, epochs=15)
    results["Model 2: EEG-TCNet + LSTM"] = evaluate_torch_model(m2_net, X_test, y_test)

    # --- 5. Evaluate Model 3: PyraConvTNet (Proposed) ---
    print("\n--> Training & Evaluating Model 3 (Proposed: PyraConvTNet)...")
    m3_net = train_pyraconvtnet(X_train, y_train, epochs=15)
    results["Model 3: PyraConvTNet"] = evaluate_torch_model(m3_net, X_test, y_test)

    # --- 6. Print Benchmark Summary Table ---
    print("\n" + "=" * 90)
    print("                  FINAL COMPARATIVE TEST-SET BENCHMARK METRICS")
    print("=" * 90)
    header = f"{'Model Architecture':<32} | {'Balanced Acc':<13} | {'ROC-AUC':<10} | {'Sensitivity':<12} | {'F1-Score':<10}"
    print(header)
    print("-" * 90)

    for m_name, m_metrics in results.items():
        row = (
            f"{m_name:<32} | "
            f"{m_metrics['Balanced_Acc']:<13.3f} | "
            f"{m_metrics['ROC_AUC']:<10.3f} | "
            f"{m_metrics['Sensitivity']:<12.3f} | "
            f"{m_metrics['F1_Score']:<10.3f}"
        )
        print(row)

    print("=" * 90 + "\n")


if __name__ == "__main__":
    main()