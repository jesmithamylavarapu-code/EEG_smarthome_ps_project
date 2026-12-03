"""
P300 Smart Home EEG Preprocessing, Model Training, Evaluation, and Inference Pipeline.

Reuses the existing NeuroHome P300 preprocessing parameters (preprocess.py:
0.5 - 15.0 Hz 4th-order Butterworth bandpass, -100 ms to +700 ms epoch window,
pre-stimulus baseline correction, 125 Hz resampling to 100 timepoints) and
model architectures:
  - Model 1: xDAWN + Riemannian Tangent Space + Shrinkage LDA (model1_baseline.py)
  - Model 2: EEG-TCNet + LSTM (model2_eegtcnet.py)
  - Model 3: PyraConvTNet (model3_pyraconvtnet.py - primary Smart Home P300 model)

Scientific Note on Multi-Appliance Prediction:
  In a P300 oddball Smart Home BCI, the EEG classifier is a binary Target-vs-NonTarget
  ERP detector evaluated across stimulus-locked flashes for each candidate appliance
  (1=TV, 2=Door Lock, 3=Electric Light, 4=Bluetooth Speaker, 5=AC, 6=HELP).
  The winning appliance is selected by aggregating the model's P(Target | epoch)
  across flashes for each appliance ID, without ever reading ground-truth target
  delimiters (trigger 11/12) during inference.
"""

from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from pyriemann.estimation import XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import butter, filtfilt, resample, sosfiltfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.pipeline import make_pipeline
from torch.utils.data import DataLoader, TensorDataset

from model2_eegtcnet import EEGTCNetLSTM
from model3_pyraconvtnet import PyraConvTNet
from p300_eeg_loader import (
    APPLIANCE_ID_TO_KEY,
    APPLIANCE_KEY_TO_INFO,
    CANONICAL_31_CHANNELS,
    COMMON_24_CHANNELS,
    LoadedEEGRecording,
    adapt_channels_to_common_24,
)
from preprocess import bandpass_filter, load_and_preprocess

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIVE_APP_DIR = MODELS_DIR / "five_appliance"
FIVE_APP_CONFIG_PATH = FIVE_APP_DIR / "config.json"

FIVE_APP_ID_TO_KEY: Dict[int, str] = {
    0: "ac",
    1: "speaker",
    2: "door",
    3: "light",
    4: "tv",
}

PYRACONVTNET_PATH = MODELS_DIR / "p300_pyraconvtnet.pt"
EEGTCNET_PATH = MODELS_DIR / "p300_eegtcnet.pt"
XDAWN_PATH = MODELS_DIR / "p300_xdawn_slda.pkl"
LABEL_MAPPING_PATH = MODELS_DIR / "p300_label_mapping.json"
EVAL_METRICS_PATH = MODELS_DIR / "p300_eval_metrics.json"

TARGET_EPOCHS_SAMPLES = 100  # 0.8s @ 125 Hz (-100ms to +700ms)
PRE_SEC = 0.1
POST_SEC = 0.7

# Cached inference model
_MODEL_CACHE: Dict[str, Any] = {}


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
    acc = float(accuracy_score(y_true, y_pred))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) > 1 else 0.0
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Non-Target", "P300 Target"],
        output_dict=True,
        zero_division=0,
    )
    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bacc, 4),
        "roc_auc": round(auc, 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "per_class": {
            "Non-Target": {
                "precision": round(float(report["Non-Target"]["precision"]), 4),
                "recall": round(float(report["Non-Target"]["recall"]), 4),
                "f1_score": round(float(report["Non-Target"]["f1-score"]), 4),
                "support": int(report["Non-Target"]["support"]),
            },
            "P300 Target": {
                "precision": round(float(report["P300 Target"]["precision"]), 4),
                "recall": round(float(report["P300 Target"]["recall"]), 4),
                "f1_score": round(float(report["P300 Target"]["f1-score"]), 4),
                "support": int(report["P300 Target"]["support"]),
            },
        },
        "confusion_matrix": cm,
    }


def _train_torch_classifier(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 30,
    batch_size: int = 32,
    lr: float = 1e-3,
) -> Tuple[nn.Module, Dict[str, Any]]:
    set_seed(42)
    train_ds = TensorDataset(
        torch.tensor(X_train[:, np.newaxis, :, :], dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    n_pos = max(1, int(np.sum(y_train == 1)))
    n_neg = max(1, int(np.sum(y_train == 0)))
    weights = torch.tensor([1.0, float(n_neg / n_pos)], dtype=torch.float32)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_bacc = -1.0
    best_val_loss = float("inf")
    best_state = None

    x_val_t = torch.tensor(X_val[:, np.newaxis, :, :], dtype=torch.float32)
    y_val_t = torch.tensor(y_val, dtype=torch.long)

    for _ in range(epochs):
        model.train()
        for bx, by in train_loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(x_val_t)
            val_loss = float(criterion(val_logits, y_val_t).item())
            val_preds = torch.argmax(val_logits, dim=1).numpy()
            val_bacc = float(balanced_accuracy_score(y_val, val_preds))

        if val_bacc > best_val_bacc or (val_bacc == best_val_bacc and val_loss < best_val_loss):
            best_val_bacc = val_bacc
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    def _eval_split(X_s: np.ndarray, y_s: np.ndarray) -> Dict[str, Any]:
        model.eval()
        with torch.no_grad():
            logits = model(torch.tensor(X_s[:, np.newaxis, :, :], dtype=torch.float32))
            probs = torch.softmax(logits, dim=1)[:, 1].numpy()
            preds = torch.argmax(logits, dim=1).numpy()
        return _compute_classification_metrics(y_s, preds, probs)

    return model, {
        "train": _eval_split(X_train, y_train),
        "validation": _eval_split(X_val, y_val),
    }


def train_and_save_p300_models(
    mat_path: Optional[Path] = None,
    epochs: int = 30,
) -> Dict[str, Any]:
    """
    Trains Model 1 (xDAWN+sLDA), Model 2 (EEG-TCNet+LSTM), and Model 3 (PyraConvTNet)
    using a strictly chronological, gap-isolated 60/20/20 Train/Val/Test split on
    Data/sample_subject.mat to prevent epoch-overlap leakage, evaluates all metrics,
    and saves checkpoints to models/.
    """
    if mat_path is None:
        mat_path = ROOT_DIR / "Data" / "sample_subject.mat"
    if not mat_path.exists():
        raise FileNotFoundError(f"Primary P300 Smart Home dataset not found: {mat_path}")

    X, y, flashed_ids, target_id = load_and_preprocess(str(mat_path))
    n = len(y)
    # Chronological block split with 1-trial gap to prevent 87.5-sample boundary overlap
    tr_end = int(0.60 * n)
    va_start = tr_end + 1
    va_end = int(0.80 * n)
    te_start = va_end + 1

    X_train, y_train = X[:tr_end], y[:tr_end]
    X_val, y_val = X[va_start:va_end], y[va_start:va_end]
    X_test, y_test = X[te_start:], y[te_start:]

    # 1. Model 1: xDAWN + Riemannian Tangent Space + Shrinkage LDA
    m1_pipe = make_pipeline(
        XdawnCovariances(nfilter=4, estimator="lwf", classes=[1]),
        TangentSpace(metric="riemann"),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    )
    m1_pipe.fit(X_train, y_train)
    m1_metrics = {
        "train": _compute_classification_metrics(y_train, m1_pipe.predict(X_train), m1_pipe.predict_proba(X_train)[:, 1]),
        "validation": _compute_classification_metrics(y_val, m1_pipe.predict(X_val), m1_pipe.predict_proba(X_val)[:, 1]),
        "test": _compute_classification_metrics(y_test, m1_pipe.predict(X_test), m1_pipe.predict_proba(X_test)[:, 1]),
    }
    with open(XDAWN_PATH, "wb") as f:
        pickle.dump(m1_pipe, f)

    # 2. Model 2: EEG-TCNet + LSTM
    m2_model, m2_metrics = _train_torch_classifier(
        EEGTCNetLSTM(n_channels=X.shape[1], n_classes=2),
        X_train, y_train, X_val, y_val, epochs=epochs,
    )
    m2_model.eval()
    with torch.no_grad():
        m2_logits = m2_model(torch.tensor(X_test[:, np.newaxis, :, :], dtype=torch.float32))
        m2_probs = torch.softmax(m2_logits, dim=1)[:, 1].numpy()
        m2_preds = torch.argmax(m2_logits, dim=1).numpy()
    m2_metrics["test"] = _compute_classification_metrics(y_test, m2_preds, m2_probs)
    torch.save({
        "model_state_dict": m2_model.state_dict(),
        "n_channels": int(X.shape[1]),
        "n_classes": 2,
        "sfreq_resampled": 125.0,
        "epoch_samples": TARGET_EPOCHS_SAMPLES,
        "bandpass": [0.5, 15.0],
        "canonical_channels": CANONICAL_31_CHANNELS,
    }, EEGTCNET_PATH)

    # 3. Model 3: PyraConvTNet (Primary Smart Home P300 Decoder)
    m3_model, m3_metrics = _train_torch_classifier(
        PyraConvTNet(n_channels=X.shape[1], n_classes=2),
        X_train, y_train, X_val, y_val, epochs=epochs,
    )
    m3_model.eval()
    with torch.no_grad():
        m3_logits = m3_model(torch.tensor(X_test[:, np.newaxis, :, :], dtype=torch.float32))
        m3_probs = torch.softmax(m3_logits, dim=1)[:, 1].numpy()
        m3_preds = torch.argmax(m3_logits, dim=1).numpy()
    m3_metrics["test"] = _compute_classification_metrics(y_test, m3_preds, m3_probs)
    torch.save({
        "model_state_dict": m3_model.state_dict(),
        "n_channels": int(X.shape[1]),
        "n_classes": 2,
        "sfreq_resampled": 125.0,
        "epoch_samples": TARGET_EPOCHS_SAMPLES,
        "bandpass": [0.5, 15.0],
        "canonical_channels": CANONICAL_31_CHANNELS,
    }, PYRACONVTNET_PATH)

    # Save label mapping & evaluation summary
    label_mapping = {
        "erp_classes": {"0": "Non-Target", "1": "P300 Target"},
        "appliance_trigger_map": {str(k): v for k, v in APPLIANCE_ID_TO_KEY.items()},
        "appliance_details": APPLIANCE_KEY_TO_INFO,
        "canonical_channels": CANONICAL_31_CHANNELS,
        "preprocessing": {
            "bandpass_hz": [0.5, 15.0],
            "epoch_window_sec": [-0.1, 0.7],
            "baseline_sec": [-0.1, 0.0],
            "resampled_hz": 125.0,
            "epoch_samples": TARGET_EPOCHS_SAMPLES,
        },
    }
    with open(LABEL_MAPPING_PATH, "w", encoding="utf-8") as f:
        json.dump(label_mapping, f, indent=2)

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "dataset": {
            "source_file": str(mat_path.relative_to(ROOT_DIR)),
            "is_synthetic_benchmark": True,
            "note": (
                "Single-subject synthetic P300 Smart Home recording (generate_data.py) with target_id=3 "
                "(Electric Light). Existing datasets contain no genuine human EEG recordings for AC, TV, "
                "Bluetooth Speaker, or Door Lock."
            ),
            "total_trials": int(n),
            "train_trials": int(len(y_train)),
            "val_trials": int(len(y_val)),
            "test_trials": int(len(y_test)),
            "split_strategy": "Chronological block split (60/20/20) with 1-trial boundary isolation gaps",
        },
        "models": {
            "PyraConvTNet": m3_metrics,
            "EEGTCNetLSTM": m2_metrics,
            "xDAWN_sLDA": m1_metrics,
        },
    }
    with open(EVAL_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    _MODEL_CACHE.clear()
    return summary


def get_p300_model(model_name: str = "pyraconvtnet") -> Any:
    """Loads (and caches) the trained P300 classifier checkpoint from disk."""
    key = model_name.lower().strip()
    if key in _MODEL_CACHE:
        return _MODEL_CACHE[key]

    if key == "pyraconvtnet":
        if not PYRACONVTNET_PATH.exists():
            train_and_save_p300_models()
        ckpt = torch.load(PYRACONVTNET_PATH, map_location="cpu", weights_only=True)
        model = PyraConvTNet(n_channels=ckpt["n_channels"], n_classes=ckpt["n_classes"])
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _MODEL_CACHE[key] = model
        return model

    if key == "eegtcnet":
        if not EEGTCNET_PATH.exists():
            train_and_save_p300_models()
        ckpt = torch.load(EEGTCNET_PATH, map_location="cpu", weights_only=True)
        model = EEGTCNetLSTM(n_channels=ckpt["n_channels"], n_classes=ckpt["n_classes"])
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        _MODEL_CACHE[key] = model
        return model

    if key == "xdawn":
        if not XDAWN_PATH.exists():
            train_and_save_p300_models()
        with open(XDAWN_PATH, "rb") as f:
            pipe = pickle.load(f)
        _MODEL_CACHE[key] = pipe
        return pipe

    if key == "five_appliance":
        if not FIVE_APP_CONFIG_PATH.exists():
            raise FileNotFoundError(f"Five-appliance model config not found: {FIVE_APP_CONFIG_PATH}")
        cfg = json.loads(FIVE_APP_CONFIG_PATH.read_text(encoding="utf-8"))
        ckpt_path = FIVE_APP_DIR / cfg["model_checkpoint"]
        with open(ckpt_path, "rb") as f:
            pipe = pickle.load(f)
        _MODEL_CACHE[key] = (pipe, cfg)
        return _MODEL_CACHE[key]

    raise ValueError(f"Unknown P300 model '{model_name}'. Choose from: five_appliance, pyraconvtnet, eegtcnet, xdawn")


def preprocess_loaded_recording(loaded: LoadedEEGRecording) -> Tuple[np.ndarray, List[int], List[int]]:
    """
    Applies the exact P300 training preprocessing pipeline to a LoadedEEGRecording:
      1. Zero-phase 4th-order Butterworth bandpass filter (0.5 - 15.0 Hz)
      2. Stimulus-locked epoch extraction (-100 ms to +700 ms)
      3. Pre-stimulus baseline correction (-100 ms to 0 ms)
      4. Resampling to 125 Hz (100 timepoints per epoch)

    Returns:
      X_epochs: shape (N_epochs, 31, 100)
      flashed_appliance_ids: list of appliance IDs (1..6) for each valid epoch
      valid_sample_indices: list of sample indices for each valid epoch
    """
    fs = float(loaded.sfreq)
    filtered = bandpass_filter(loaded.signals_uv, lowcut=0.5, highcut=15.0, fs=fs, order=4)

    pre_samples = int(round(PRE_SEC * fs))
    post_samples = int(round(POST_SEC * fs))
    n_total = filtered.shape[1]

    epochs: List[np.ndarray] = []
    flashed_ids: List[int] = []
    valid_indices: List[int] = []

    for sample_idx, app_id, _ in loaded.events:
        if sample_idx - pre_samples >= 0 and sample_idx + post_samples <= n_total:
            ep = filtered[:, sample_idx - pre_samples : sample_idx + post_samples]
            if pre_samples > 0:
                baseline = np.mean(ep[:, :pre_samples], axis=1, keepdims=True)
                ep = ep - baseline
            ep_resampled = resample(ep, TARGET_EPOCHS_SAMPLES, axis=1)
            epochs.append(ep_resampled)
            flashed_ids.append(app_id)
            valid_indices.append(sample_idx)

    if not epochs:
        return np.empty((0, len(CANONICAL_31_CHANNELS), TARGET_EPOCHS_SAMPLES), dtype=np.float32), [], []

    return np.asarray(epochs, dtype=np.float32), flashed_ids, valid_indices


def _predict_five_appliance_upload(
    loaded: LoadedEEGRecording,
    confidence_threshold: float,
) -> Dict[str, Any]:
    """
    Preprocesses an uploaded EEG recording onto COMMON_24_CHANNELS matching
    five_appliance_pipeline.py (0.5-15 Hz bandpass, [-100ms, +700ms] epochs,
    baseline correction, 125 Hz resample, per-epoch/per-channel Z-score + +/-6s clip)
    and classifies into the 5 smart home appliances via the retrained 69-subject model.
    """
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    metadata = loaded.to_metadata_dict()

    # Reject recordings lacking stimulus markers or belonging to incompatible tasks (e.g. P300 speller)
    stim_markers = [(idx, code, lbl) for idx, code, lbl in loaded.raw_markers if 1 <= code <= 6]
    if not stim_markers:
        unmapped_preview = ", ".join(loaded.unmapped_annotations[:6])
        reason = (
            f"Incompatible EEG paradigm: found non-appliance event markers ({unmapped_preview}), "
            "such as a P300 character speller, rather than Smart Home oddball stimulus markers."
            if unmapped_preview
            else "Inconclusive EEG paradigm: no stimulus-locked oddball event markers (1–6) were detected in this recording."
        )
        return {
            "status": "INCONCLUSIVE",
            "is_inconclusive": True,
            "is_safe": False,
            "safety_status": "PARADIGM_INCOMPATIBLE",
            "predicted_class": "INCONCLUSIVE",
            "target": None,
            "appliance_name": None,
            "confidence": 0.0,
            "confidence_percent": "0.0%",
            "confidence_is_calibrated": False,
            "confidence_note": "No valid oddball stimulus epochs extracted.",
            "model_name": "Five-Appliance xDAWN + sLDA (69-Subject)",
            "timestamp": now_str,
            "filename": loaded.filename,
            "metadata": metadata,
            "message": reason,
        }

    # Adapt channels anatomically onto the 24 common channels used during 5-class training
    sig_24, _, adapt_24_method = adapt_channels_to_common_24(
        loaded.raw_signals_uv,
        loaded.original_ch_names,
        loaded.sfreq,
    )
    metadata["adapted_num_channels"] = 24
    metadata["channel_adaptation"] = adapt_24_method

    fs = float(loaded.sfreq)
    sos = butter(4, [0.5 / (0.5 * fs), 15.0 / (0.5 * fs)], btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos, sig_24.astype(np.float64), axis=1)

    # Respect 11/12/13 block boundaries when present (matching five_appliance_pipeline.py)
    t11 = [idx for idx, code, _ in loaded.raw_markers if code == 11]
    t12 = [idx for idx, code, _ in loaded.raw_markers if code == 12]
    t13 = [idx for idx, code, _ in loaded.raw_markers if code == 13]
    start_stim = -1
    if t12:
        start_stim = t12[0]
        if t11 and t11[0] > start_stim and (t11[0] - start_stim) < 20:
            start_stim = t11[0]
    end_stim = t13[0] if (t13 and t13[0] > start_stim) else filtered.shape[1]

    pre_samples = int(round(PRE_SEC * fs))
    post_samples = int(round(POST_SEC * fs))
    n_total = filtered.shape[1]

    valid_abs = [
        idx for idx, _, _ in stim_markers
        if idx > start_stim and idx < end_stim and (idx - pre_samples >= 0) and (idx + post_samples <= n_total)
    ]
    if not valid_abs:
        valid_abs = [
            idx for idx, _, _ in stim_markers
            if (idx - pre_samples >= 0) and (idx + post_samples <= n_total)
        ]

    if len(valid_abs) > 10:
        pick_pos = np.linspace(0, len(valid_abs) - 1, 10, dtype=int)
        chosen = [valid_abs[p] for p in pick_pos]
    else:
        chosen = valid_abs

    epochs: List[np.ndarray] = []
    for idx in chosen:
        ep = filtered[:, idx - pre_samples : idx + post_samples]
        if pre_samples > 0:
            ep = ep - np.mean(ep[:, :pre_samples], axis=1, keepdims=True)
        ep_res = resample(ep, TARGET_EPOCHS_SAMPLES, axis=1)
        ch_mean = np.mean(ep_res, axis=1, keepdims=True)
        ch_std = np.std(ep_res, axis=1, keepdims=True)
        if np.any(ch_std < 1e-9):
            continue
        ep_norm = np.clip((ep_res - ch_mean) / ch_std, -6.0, 6.0)
        if np.isnan(ep_norm).any() or np.isinf(ep_norm).any():
            continue
        epochs.append(ep_norm.astype(np.float64))

    if not epochs:
        return {
            "status": "INCONCLUSIVE",
            "is_inconclusive": True,
            "is_safe": False,
            "safety_status": "INSUFFICIENT_EPOCHS",
            "predicted_class": "INCONCLUSIVE",
            "target": None,
            "appliance_name": None,
            "confidence": 0.0,
            "confidence_percent": "0.0%",
            "confidence_is_calibrated": False,
            "confidence_note": "No valid [-100ms, +700ms] epochs available.",
            "model_name": "Five-Appliance xDAWN + sLDA (69-Subject)",
            "timestamp": now_str,
            "filename": loaded.filename,
            "metadata": metadata,
            "message": "Inconclusive recording: no valid non-flat [-100ms, +700ms] EEG epochs found.",
        }

    X_ep = np.asarray(epochs, dtype=np.float64)
    pipe, _ = get_p300_model("five_appliance")
    probs = pipe.predict_proba(X_ep)
    mean_probs = np.mean(probs, axis=0)
    pred_id = int(np.argmax(mean_probs))
    winner_key = FIVE_APP_ID_TO_KEY[pred_id]
    info = APPLIANCE_KEY_TO_INFO[winner_key]
    conf_score = float(mean_probs[pred_id])
    is_above_threshold = (conf_score >= confidence_threshold)

    per_appliance_scores = {
        FIVE_APP_ID_TO_KEY[i]: {
            "class_id": i,
            "name": APPLIANCE_KEY_TO_INFO[FIVE_APP_ID_TO_KEY[i]]["name"],
            "mean_probability": round(float(mean_probs[i]), 4),
        }
        for i in range(5)
    }

    return {
        "status": "PREDICTED",
        "is_inconclusive": False,
        "is_safe": is_above_threshold,
        "safety_status": "AWAITING_CONFIRMATION" if is_above_threshold else "SUPPRESSED_LOW_CONFIDENCE",
        "requires_confirmation": True,
        "target": winner_key,
        "predicted_class": info["name"].upper(),
        "appliance_name": info["name"],
        "display_name": info["display_name"],
        "voice_announcement": info["announcement"],
        "confidence": round(conf_score, 4),
        "confidence_percent": f"{conf_score * 100:.1f}%",
        "confidence_is_calibrated": False,
        "confidence_note": (
            "Uncalibrated multi-class model score averaged across stimulus-locked EEG epochs "
            "(Five-Appliance xDAWN + sLDA trained on 69 subjects)."
        ),
        "model_name": "Five-Appliance xDAWN + sLDA (69-Subject)",
        "timestamp": now_str,
        "filename": loaded.filename,
        "epochs_evaluated": int(len(X_ep)),
        "candidate_scores": per_appliance_scores,
        "metadata": metadata,
        "is_emergency": False,
        "safety_warning": (
            "Safety Notice: Door Lock actuation requires explicit user confirmation."
            if winner_key == "door"
            else (
                f"Low confidence ({conf_score * 100:.1f}% < {confidence_threshold * 100:.0f}% threshold): automated execution blocked."
                if not is_above_threshold
                else None
            )
        ),
        "message": (
            f"Prediction completed: {info['display_name']} "
            f"(uncalibrated score: {conf_score * 100:.1f}% across {len(X_ep)} EEG epochs). "
            "Please confirm the intended appliance action."
        ),
    }


def predict_p300_recording(
    loaded: LoadedEEGRecording,
    model_name: str = "five_appliance",
    confidence_threshold: float = 0.70,
) -> Dict[str, Any]:
    """
    Runs end-to-end P300 preprocessing, feature preparation, and model inference
    on a validated EEG recording, returning structured appliance prediction or
    an honest INCONCLUSIVE result if the EEG paradigm is incompatible.
    """
    if model_name.lower().strip() == "five_appliance":
        return _predict_five_appliance_upload(loaded, confidence_threshold)

    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    metadata = loaded.to_metadata_dict()

    # Step 2b: Paradigm validation (must contain Smart Home stimulus-flash triggers)
    if not loaded.events:
        unmapped_preview = ", ".join(loaded.unmapped_annotations[:6])
        if unmapped_preview:
            reason = (
                f"Incompatible EEG paradigm: found non-appliance event markers ({unmapped_preview}), "
                "such as a P300 character speller or unrelated task, rather than Smart Home appliance flash triggers."
            )
        else:
            reason = (
                "Inconclusive EEG paradigm: no stimulus-locked P300 appliance triggers (1–6 or AC/Light/TV/Speaker/Door) "
                "were detected in this recording. P300 oddball appliance decoding requires stimulus flash markers."
            )
        return {
            "status": "INCONCLUSIVE",
            "is_inconclusive": True,
            "is_safe": False,
            "safety_status": "PARADIGM_INCOMPATIBLE",
            "predicted_class": "INCONCLUSIVE",
            "target": None,
            "appliance_name": None,
            "confidence": 0.0,
            "confidence_percent": "0.0%",
            "confidence_is_calibrated": False,
            "confidence_note": "No valid P300 appliance epochs extracted.",
            "model_name": "PyraConvTNet (P300 ERP Detector)",
            "timestamp": now_str,
            "filename": loaded.filename,
            "metadata": metadata,
            "message": reason,
        }

    # Step 3: Preprocessing & Epoch Extraction
    X_epochs, flashed_ids, _ = preprocess_loaded_recording(loaded)
    distinct_targets = sorted(set(flashed_ids))
    if len(X_epochs) < 2 or len(distinct_targets) < 2:
        return {
            "status": "INCONCLUSIVE",
            "is_inconclusive": True,
            "is_safe": False,
            "safety_status": "INSUFFICIENT_EPOCHS",
            "predicted_class": "INCONCLUSIVE",
            "target": None,
            "appliance_name": None,
            "confidence": 0.0,
            "confidence_percent": "0.0%",
            "confidence_is_calibrated": False,
            "confidence_note": "Fewer than 2 valid epochs or 2 candidate appliance targets after boundary slicing.",
            "model_name": "PyraConvTNet (P300 ERP Detector)",
            "timestamp": now_str,
            "filename": loaded.filename,
            "metadata": metadata,
            "message": (
                f"Inconclusive recording: only {len(X_epochs)} valid epoch(s) across {len(distinct_targets)} "
                "candidate target(s). At least 2 candidate targets with valid [-100ms, +700ms] epochs are required."
            ),
        }

    # Step 4: Actual Trained Model Inference
    model = get_p300_model(model_name)
    if model_name.lower() == "xdawn":
        epoch_probs = model.predict_proba(X_epochs.astype(np.float64))[:, 1]
        model_display = "xDAWN + Shrinkage LDA (P300 ERP)"
    else:
        with torch.no_grad():
            tensor_x = torch.tensor(X_epochs[:, np.newaxis, :, :], dtype=torch.float32)
            logits = model(tensor_x)
            epoch_probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        model_display = (
            "PyraConvTNet (DeepConv + FPN + Transformer)"
            if model_name.lower() == "pyraconvtnet"
            else "EEG-TCNet + LSTM"
        )

    # Step 5: Aggregate P(Target | flash) per flashed appliance candidate
    per_appliance_scores: Dict[str, Dict[str, Any]] = {}
    for aid in distinct_targets:
        key = APPLIANCE_ID_TO_KEY[aid]
        mask = np.array([fid == aid for fid in flashed_ids], dtype=bool)
        probs_k = epoch_probs[mask]
        per_appliance_scores[key] = {
            "appliance_id": aid,
            "name": APPLIANCE_KEY_TO_INFO[key]["name"],
            "trial_count": int(np.sum(mask)),
            "mean_target_probability": round(float(np.mean(probs_k)), 4),
            "sum_target_score": round(float(np.sum(probs_k)), 4),
        }

    # Rank by mean P300 target probability (unbiased by uneven flash counts)
    ranked = sorted(
        per_appliance_scores.items(),
        key=lambda kv: kv[1]["mean_target_probability"],
        reverse=True,
    )
    winner_key, winner_stats = ranked[0]
    best_mean_p = winner_stats["mean_target_probability"]
    second_mean_p = ranked[1][1]["mean_target_probability"] if len(ranked) > 1 else 0.0

    # Relative uncalibrated score across candidate appliances
    total_mean_p = sum(v["mean_target_probability"] for v in per_appliance_scores.values())
    rel_score = float(best_mean_p / total_mean_p) if total_mean_p > 1e-9 else 0.0

    # Check if there is a genuine P300 ERP contrast between winner and non-targets
    erp_margin = best_mean_p - second_mean_p
    if best_mean_p < 0.45 or erp_margin < 0.05:
        return {
            "status": "INCONCLUSIVE",
            "is_inconclusive": True,
            "is_safe": False,
            "safety_status": "NO_CLEAR_P300_RESPONSE",
            "predicted_class": "INCONCLUSIVE",
            "target": None,
            "appliance_name": None,
            "confidence": round(rel_score, 4),
            "confidence_percent": f"{rel_score * 100:.1f}%",
            "confidence_is_calibrated": False,
            "confidence_note": "Uncalibrated normalized model score; no distinct P300 target peak above non-targets.",
            "model_name": model_display,
            "timestamp": now_str,
            "filename": loaded.filename,
            "epochs_evaluated": int(len(X_epochs)),
            "candidate_scores": per_appliance_scores,
            "metadata": metadata,
            "message": (
                f"Inconclusive P300 result: no candidate appliance exhibited a clear Target P300 ERP separation "
                f"(top mean target score={best_mean_p:.2f}, margin={erp_margin:.2f})."
            ),
        }

    # Step 6: Final Prediction & Safety Gate (No automatic hardware actuation!)
    info = APPLIANCE_KEY_TO_INFO[winner_key]
    is_above_threshold = (rel_score >= confidence_threshold)

    return {
        "status": "PREDICTED",
        "is_inconclusive": False,
        "is_safe": is_above_threshold,
        "safety_status": "AWAITING_CONFIRMATION" if is_above_threshold else "SUPPRESSED_LOW_CONFIDENCE",
        "requires_confirmation": True,
        "target": winner_key,
        "predicted_class": info["name"].upper(),
        "appliance_name": info["name"],
        "display_name": info["display_name"],
        "voice_announcement": info["announcement"],
        "confidence": round(rel_score, 4),
        "confidence_percent": f"{rel_score * 100:.1f}%",
        "raw_target_probability": round(best_mean_p, 4),
        "confidence_is_calibrated": False,
        "confidence_note": (
            "Uncalibrated normalized model score computed from mean epoch-level P300 target probabilities "
            "(not a calibrated clinical accuracy guarantee)."
        ),
        "model_name": model_display,
        "timestamp": now_str,
        "filename": loaded.filename,
        "epochs_evaluated": int(len(X_epochs)),
        "candidate_scores": per_appliance_scores,
        "metadata": metadata,
        "is_emergency": (winner_key == "help"),
        "safety_warning": (
            "Safety Notice: Door Lock actuation requires explicit user confirmation."
            if winner_key == "door"
            else (
                f"Low confidence ({rel_score * 100:.1f}% < {confidence_threshold * 100:.0f}% threshold): automated execution blocked."
                if not is_above_threshold
                else None
            )
        ),
        "message": (
            f"Prediction completed: {info['display_name']} "
            f"(uncalibrated score: {rel_score * 100:.1f}% across {len(X_epochs)} P300 epochs). "
            "Please confirm the intended appliance action."
        ),
    }


if __name__ == "__main__":
    summary = train_and_save_p300_models()
    print(json.dumps(summary, indent=2))
