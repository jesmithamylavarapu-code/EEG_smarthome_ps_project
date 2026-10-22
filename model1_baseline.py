import numpy as np
from pyriemann.estimation import XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline


def run_baseline_model(X, y):
  print("=" * 60)
  print("       RUNNING MODEL 1: xDAWN + Shrinkage LDA Baseline")
  print("=" * 60)

  # xDAWN spatial filter -> Riemannian Tangent Space -> Shrinkage LDA
  pipeline = make_pipeline(
      XdawnCovariances(nfilter=4, estimator="lwf", classes=[1]),
      TangentSpace(metric="riemann"),
      LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
  )

  cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
  aucs, baccs = [], []

  for fold, (train_idx, test_idx) in enumerate(cv.split(X, y)):
    pipeline.fit(X[train_idx], y[train_idx])
    preds = pipeline.predict(X[test_idx])
    probs = pipeline.predict_proba(X[test_idx])[:, 1]

    auc = roc_auc_score(y[test_idx], probs)
    bacc = balanced_accuracy_score(y[test_idx], preds)
    aucs.append(auc)
    baccs.append(bacc)
    print(f"  Fold {fold+1}: ROC-AUC = {auc:.3f} | Balanced Acc = {bacc:.3f}")

  print("-" * 60)
  print(
      f"  [Model 1 Final] Mean ROC-AUC: {np.mean(aucs):.3f} | Mean Balanced"
      f" Acc: {np.mean(baccs):.3f}\n"
  )

  pipeline.fit(X, y)
  return pipeline