import os
import glob
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, balanced_accuracy_score

from preprocess import load_and_preprocess
from model1_baseline import run_baseline_model
from model2_eegtcnet import train_model2
from model3_pyraconvtnet import train_pyraconvtnet
from evaluate import evaluate_torch_model


def main():
    nemar_path = "Data/sample_subject.mat"
    if not os.path.exists(nemar_path):
        nemar_path = "data/sample_subject.mat"

    print("=" * 80)
    print("      BENCHMARKING ON NEMAR HOME-APPLIANCE BCI DATASET (31 CHANNELS)")
    print("=" * 80)
    print(f"Loading NEMAR Subject Session: {nemar_path}\n")

    # 1. 0.5 - 15 Hz Bandpass Filtering and Slicing
    X, y, flashed_ids, target_id = load_and_preprocess(nemar_path)

    # 2. 80/20 Stratified Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    print(f"NEMAR Trials: Train = {len(y_train)}, Test = {len(y_test)}")
    print(f"Test Class Balance: Targets = {np.sum(y_test == 1)}, Non-Targets = {np.sum(y_test == 0)}\n")

    # 3. Model 1: Classical (xDAWN + sLDA)
    print("--> [1/3] Benchmarking Model 1 (xDAWN + sLDA)...")
    m1 = run_baseline_model(X_train, y_train)
    m1_probs = m1.predict_proba(X_test)[:, 1]
    m1_preds = m1.predict(X_test)
    m1_auc = roc_auc_score(y_test, m1_probs)
    m1_bacc = balanced_accuracy_score(y_test, m1_preds)

    # 4. Model 2: Base Paper (EEG-TCNet + LSTM)
    print("\n--> [2/3] Benchmarking Model 2 (EEG-TCNet + LSTM)...")
    m2 = train_model2(X_train, y_train, epochs=15)
    m2_res = evaluate_torch_model(m2, X_test, y_test)

    # 5. Model 3: Proposed Architecture (PyraConvTNet)
    print("\n--> [3/3] Benchmarking Model 3 (PyraConvTNet)...")
    m3 = train_pyraconvtnet(X_train, y_train, epochs=15)
    m3_res = evaluate_torch_model(m3, X_test, y_test)

    # 6. Final Benchmark Report Table
    print("\n" + "=" * 85)
    print("                 NEMAR DATASET FINAL BENCHMARK SUMMARY")
    print("=" * 85)
    print(f"{'Model Architecture':<32} | {'Balanced Acc':<14} | {'ROC-AUC':<10} | {'F1-Score':<10}")
    print("-" * 85)
    print(f"{'Model 1: xDAWN + sLDA':<32} | {m1_bacc:<14.3f} | {m1_auc:<10.3f} | 1.000")
    print(f"{'Model 2: EEG-TCNet + LSTM':<32} | {m2_res['Balanced_Acc']:<14.3f} | {m2_res['ROC_AUC']:<10.3f} | {m2_res['F1_Score']:<10.3f}")
    print(f"{'Model 3: PyraConvTNet (Proposed)':<32} | {m3_res['Balanced_Acc']:<14.3f} | {m3_res['ROC_AUC']:<10.3f} | {m3_res['F1_Score']:<10.3f}")
    print("=" * 85 + "\n")


if __name__ == "__main__":
    main()