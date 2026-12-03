"""
NeuroHome Five-Appliance EEG Dataset Builder, Preprocessing Pipeline,
Subject-Independent Cross-Validation, Training, and Evaluation Engine.

Dataset source: jml226/Home-Appliance-Control-Dataset
Classes:
  0 = Air Conditioner
  1 = Bluetooth Speaker
  2 = Door Lock
  3 = Electric Light
  4 = Television

Scientific & Anti-Leakage Guarantees:
  - Uses <= 15 participants per appliance (10 AC, 14 BS, 15 DL, 15 EL, 15 TV = 69 total).
  - Aligns all 5 experiments onto the exact 24 common 10-20 EEG channels (no padding/duplication).
  - Applies 0.5-15 Hz zero-phase Butterworth bandpass, [-100ms, +700ms] epoching,
    [-100ms, 0ms] baseline subtraction, 125 Hz resampling (100 samples), and
    per-epoch/per-channel Z-score normalization (eliminating cross-setup gain shortcuts).
  - Enforces strict participant-level splits (StratifiedGroupKFold + held-out unseen subjects).
  - Fits all training-set scalers/transformers on training folds only.
"""

from __future__ import annotations

import json
import pickle
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from pyriemann.estimation import XdawnCovariances
from pyriemann.tangentspace import TangentSpace
from scipy.signal import butter, resample, sosfiltfilt, welch
from sklearn.calibration import CalibratedClassifierCV
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader, TensorDataset

from model2_eegtcnet import EEGTCNetLSTM
from model3_pyraconvtnet import PyraConvTNet

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "datasets" / "home_appliance_control"
MANIFEST_PATH = DATASET_DIR / "selected_participants_manifest.json"
CACHE_DIR = DATASET_DIR / "processed_cache"
SAVE_DIR = ROOT_DIR / "models" / "five_appliance"

APPLIANCE_FOLDERS: Dict[int, str] = {
    0: "AirConditioner",
    1: "BluetoothSpeaker",
    2: "Doorlock",
    3: "ElectricLight",
    4: "TV",
}

FIVE_APPLIANCE_CLASSES: Dict[int, str] = {
    0: "Air Conditioner",
    1: "Bluetooth Speaker",
    2: "Door Lock",
    3: "Electric Light",
    4: "Television",
}

# Exact 24 EEG channels common across all 5 experiments (verified from AirConditioner param.Ch)
COMMON_24_CHANNELS: List[str] = [
    "Fp1", "Fpz", "Fp2", "F7", "F3", "Fz", "F4",
    "FC5", "FC1", "FC2", "FC6",
    "C3", "Cz", "C4",
    "CP5", "CP1", "CP2", "CP6",
    "P3", "Pz", "P4",
    "O1", "Oz", "O2",
]

# Indices of COMMON_24_CHANNELS within the 31-channel montage (BS, DL, EL, TV)
IDX_24_IN_31: List[int] = [
    0, 1, 2, 3, 4, 5, 6, 9, 10, 11, 12, 15, 16, 17, 19, 20, 21, 22, 24, 25, 26, 28, 29, 30
]

FS_ORIGINAL = 500.0
FS_TARGET = 125.0
PRE_SEC = 0.1
POST_SEC = 0.7
EPOCH_POINTS = 100
LOWCUT_HZ = 0.5
HIGHCUT_HZ = 15.0
MAX_BLOCKS_PER_SUBJECT = 30
RANDOM_SEED = 42

_BANDPASS_SOS = butter(4, [LOWCUT_HZ / (0.5 * FS_ORIGINAL), HIGHCUT_HZ / (0.5 * FS_ORIGINAL)], btype="bandpass", output="sos")


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _extract_stimulus_epochs_from_block(
    sig_24: np.ndarray,
    triggers: np.ndarray,
    max_epochs_per_block: Optional[int] = 10,
) -> Tuple[np.ndarray, int, str]:
    """
    Extracts valid [-100ms, +700ms] stimulus-locked epochs from one Testing block
    using actual trigger markers:
      - 11: block start, 12: stimulation start, 13: block end, 1..6: stimulus flashes.
      - Handles AirConditioner Testing blocks where 12 can fire ~2 samples before 11.
    Returns (epochs_array (N, 24, 100), total_valid_flashes_in_block, status_reason).
    """
    n_samples = sig_24.shape[1]
    if n_samples < int(1.0 * FS_ORIGINAL):
        return np.empty((0, len(COMMON_24_CHANNELS), EPOCH_POINTS), dtype=np.float32), 0, "too_short"
    if np.isnan(sig_24).any() or np.isinf(sig_24).any():
        return np.empty((0, len(COMMON_24_CHANNELS), EPOCH_POINTS), dtype=np.float32), 0, "nan_or_inf"

    t11 = np.where(triggers == 11)[0]
    t12 = np.where(triggers == 12)[0]
    t13 = np.where(triggers == 13)[0]
    if len(t12) == 0:
        return np.empty((0, len(COMMON_24_CHANNELS), EPOCH_POINTS), dtype=np.float32), 0, "missing_12"

    start_stim = int(t12[0])
    if len(t11) > 0 and int(t11[0]) > start_stim and (int(t11[0]) - start_stim) < 20:
        start_stim = int(t11[0])

    end_13 = int(t13[0]) if len(t13) > 0 and int(t13[0]) > start_stim else n_samples
    filtered = sosfiltfilt(_BANDPASS_SOS, sig_24.astype(np.float64), axis=1)

    pre_samples = int(round(PRE_SEC * FS_ORIGINAL))   # 50
    post_samples = int(round(POST_SEC * FS_ORIGINAL))  # 350

    stim_region = triggers[start_stim + 1 : end_13]
    rel_indices = np.where((stim_region >= 1) & (stim_region <= 6))[0]

    # Collect all boundary-valid flash indices in the block
    valid_abs_indices = []
    for rel_i in rel_indices:
        idx = start_stim + 1 + int(rel_i)
        if idx - pre_samples >= 0 and idx + post_samples <= n_samples:
            valid_abs_indices.append(idx)

    total_valid_flashes = len(valid_abs_indices)
    if total_valid_flashes == 0:
        return np.empty((0, len(COMMON_24_CHANNELS), EPOCH_POINTS), dtype=np.float32), 0, "no_valid_epochs"

    # Uniformly subsample an equal number of flashes per block (e.g. 10) so 6-class BS (60/block)
    # and 4-class AC/DL/EL/TV (40/block) contribute equal epochs per participant.
    if max_epochs_per_block is not None and total_valid_flashes > max_epochs_per_block:
        pick_pos = np.linspace(0, total_valid_flashes - 1, max_epochs_per_block, dtype=int)
        chosen_indices = [valid_abs_indices[p] for p in pick_pos]
    else:
        chosen_indices = valid_abs_indices

    epochs: List[np.ndarray] = []
    for idx in chosen_indices:
        ep = filtered[:, idx - pre_samples : idx + post_samples]
        baseline = np.mean(ep[:, :pre_samples], axis=1, keepdims=True)
        ep = ep - baseline
        ep_res = resample(ep, EPOCH_POINTS, axis=1)

        # Per-epoch, per-channel Z-score normalization (eliminates cross-experiment gain bias)
        ch_mean = np.mean(ep_res, axis=1, keepdims=True)
        ch_std = np.std(ep_res, axis=1, keepdims=True)
        if np.any(ch_std < 1e-9):
            continue
        ep_norm = np.clip((ep_res - ch_mean) / ch_std, -6.0, 6.0)
        if np.isnan(ep_norm).any() or np.isinf(ep_norm).any():
            continue
        epochs.append(ep_norm.astype(np.float32))

    if not epochs:
        return np.empty((0, len(COMMON_24_CHANNELS), EPOCH_POINTS), dtype=np.float32), total_valid_flashes, "no_valid_epochs"
    return np.asarray(epochs, dtype=np.float32), total_valid_flashes, "ok"


def _load_block_mat(mat_path: Path, class_id: int) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    """Loads sig_vec/sig and trigger/trig from a block .mat file and maps to 24 common channels."""
    try:
        m = sio.loadmat(str(mat_path), squeeze_me=False)
    except Exception as exc:
        return None, None, f"mat_read_error:{exc}"

    sig_key = "sig_vec" if "sig_vec" in m else ("sig" if "sig" in m else None)
    trig_key = "trigger" if "trigger" in m else ("trig" if "trig" in m else None)
    if sig_key is None or trig_key is None:
        return None, None, "missing_sig_or_trig"

    sig = np.asarray(m[sig_key], dtype=np.float64)
    trig = np.asarray(m[trig_key]).squeeze()

    if sig.ndim != 2 or trig.ndim != 1:
        return None, None, "invalid_dims"

    if class_id == 0:
        # AirConditioner has 25 rows; first 24 rows correspond to param.Ch (COMMON_24_CHANNELS)
        if sig.shape[0] < 24:
            return None, None, f"ac_too_few_channels:{sig.shape[0]}"
        sig_24 = sig[:24, :]
    else:
        if sig.shape[0] < 31:
            return None, None, f"too_few_channels:{sig.shape[0]}"
        sig_24 = sig[IDX_24_IN_31, :]

    return sig_24, trig, "ok"


def build_five_appliance_dataset(force_rebuild: bool = False) -> Dict[str, Any]:
    """
    Audits all 69 selected participants' recordings, extracts Target-cue P300 epochs
    (30 blocks per participant), caches the cleaned arrays, and returns complete dataset
    audit statistics + arrays (X, y, groups, file_paths).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_npz = CACHE_DIR / "five_appliance_24ch_target_epochs.npz"
    audit_json = CACHE_DIR / "dataset_audit.json"

    if cache_npz.exists() and audit_json.exists() and not force_rebuild:
        data = np.load(cache_npz, allow_pickle=False)
        audit = json.loads(audit_json.read_text(encoding="utf-8"))
        return {
            "X": data["X"],
            "y": data["y"],
            "groups": data["groups"],
            "block_files": data["block_files"],
            "audit": audit,
        }

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Participant manifest not found: {MANIFEST_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    selected = manifest["selected_participants"]

    all_X: List[np.ndarray] = []
    all_y: List[int] = []
    all_groups: List[str] = []
    all_block_files: List[str] = []

    audit: Dict[str, Any] = {
        "seed": manifest.get("seed", RANDOM_SEED),
        "classes": FIVE_APPLIANCE_CLASSES,
        "common_24_channels": COMMON_24_CHANNELS,
        "per_appliance": {},
        "skipped_blocks": Counter(),
    }

    for class_id, folder in APPLIANCE_FOLDERS.items():
        app_name = FIVE_APPLIANCE_CLASSES[class_id]
        subs = sorted(selected[folder])
        n_files_checked = 0
        n_valid_blocks = 0
        n_total_flashes = 0
        n_epochs = 0
        valid_subs = set()

        for sub in subs:
            sub_dir = DATASET_DIR / folder / sub
            # Use Testing1..30.mat uniformly across all 69 participants
            pattern = "*_Testing[0-9]*.mat"

            # Natural numeric sort by trailing block index
            candidates = list(sub_dir.glob(pattern))
            def _block_num(p: Path) -> int:
                digits = "".join(ch for ch in p.stem.split("ing")[-1] if ch.isdigit())
                return int(digits) if digits else 9999
            candidates = sorted(candidates, key=_block_num)[:MAX_BLOCKS_PER_SUBJECT]

            group_id = f"{folder}_{sub}"
            for fpath in candidates:
                n_files_checked += 1
                sig_24, trig, load_status = _load_block_mat(fpath, class_id)
                if load_status != "ok" or sig_24 is None or trig is None:
                    audit["skipped_blocks"][f"{folder}:{load_status}"] += 1
                    continue

                ep, total_flashes, ep_status = _extract_stimulus_epochs_from_block(sig_24, trig, max_epochs_per_block=10)
                if ep_status != "ok" or len(ep) == 0:
                    audit["skipped_blocks"][f"{folder}:{ep_status}"] += 1
                    continue

                n_valid_blocks += 1
                n_total_flashes += total_flashes
                n_epochs += len(ep)
                valid_subs.add(group_id)
                all_X.append(ep)
                all_y.extend([class_id] * len(ep))
                all_groups.extend([group_id] * len(ep))
                all_block_files.extend([str(fpath.relative_to(DATASET_DIR))] * len(ep))

        audit["per_appliance"][app_name] = {
            "class_id": class_id,
            "folder": folder,
            "selected_participants": len(subs),
            "valid_participants": len(valid_subs),
            "participant_ids": subs,
            "block_files_checked": n_files_checked,
            "valid_block_recordings": n_valid_blocks,
            "total_available_flashes": n_total_flashes,
            "extracted_epochs": n_epochs,
        }

    X = np.concatenate(all_X, axis=0).astype(np.float32)
    y = np.asarray(all_y, dtype=np.int64)
    groups = np.asarray(all_groups)
    block_files = np.asarray(all_block_files)

    audit["total_selected_participants"] = sum(v["selected_participants"] for v in audit["per_appliance"].values())
    audit["total_valid_participants"] = sum(v["valid_participants"] for v in audit["per_appliance"].values())
    audit["total_valid_blocks"] = sum(v["valid_block_recordings"] for v in audit["per_appliance"].values())
    audit["total_epochs"] = int(len(y))
    audit["skipped_blocks"] = dict(audit["skipped_blocks"])

    np.savez_compressed(cache_npz, X=X, y=y, groups=groups, block_files=block_files)
    audit_json.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return {
        "X": X,
        "y": y,
        "groups": groups,
        "block_files": block_files,
        "audit": audit,
    }


def make_subject_independent_holdout(
    y: np.ndarray,
    groups: np.ndarray,
    seed: int = RANDOM_SEED,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, List[str]], Dict[str, List[str]]]:
    """
    Holds out 14 unseen participants (2 AC, 3 BS, 3 DL, 3 EL, 3 TV) strictly at participant level.
    Returns (trainval_mask, test_mask, trainval_subjects_by_class, test_subjects_by_class).
    """
    holdout_counts = {0: 2, 1: 3, 2: 3, 3: 3, 4: 3}
    rng = random.Random(seed)
    test_subs = set()
    trainval_by_cls: Dict[str, List[str]] = {}
    test_by_cls: Dict[str, List[str]] = {}

    for cid, app_name in FIVE_APPLIANCE_CLASSES.items():
        cls_subs = sorted(set(str(g) for g in groups[y == cid]))
        chosen_test = sorted(rng.sample(cls_subs, holdout_counts[cid]))
        chosen_tv = [s for s in cls_subs if s not in chosen_test]
        test_subs.update(chosen_test)
        test_by_cls[app_name] = chosen_test
        trainval_by_cls[app_name] = chosen_tv

    test_mask = np.isin(groups, list(test_subs))
    trainval_mask = ~test_mask
    return trainval_mask, test_mask, trainval_by_cls, test_by_cls


def _fit_channel_stats(X_train: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Fits per-channel mean/std strictly on training data (shape: 1, C, 1)."""
    mean = np.mean(X_train, axis=(0, 2), keepdims=True).astype(np.float32)
    std = (np.std(X_train, axis=(0, 2), keepdims=True) + 1e-6).astype(np.float32)
    return mean, std


def _apply_channel_stats(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((X - mean) / std).astype(np.float32)


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    labels = list(range(5))
    names = [FIVE_APPLIANCE_CLASSES[i] for i in labels]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per_class = {}
    for i, nm in enumerate(names):
        row_sum = int(cm[i].sum())
        cls_acc = float(cm[i, i] / row_sum) if row_sum > 0 else 0.0
        per_class[nm] = {
            "class_id": i,
            "accuracy": round(cls_acc, 4),
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1_score": round(float(f1[i]), 4),
            "support": int(sup[i]),
        }

    return {
        "overall_accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def _compute_block_level_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    block_files: np.ndarray,
) -> Dict[str, Any]:
    """Aggregates epoch softmax probabilities per test block (30 blocks/subject) by mean."""
    by_block: Dict[str, List[int]] = defaultdict(list)
    for idx, bf in enumerate(block_files):
        by_block[str(bf)].append(idx)

    b_true, b_pred = [], []
    for bf, idxs in sorted(by_block.items()):
        mean_prob = np.mean(probs[idxs], axis=0)
        b_pred.append(int(np.argmax(mean_prob)))
        b_true.append(int(y_true[idxs[0]]))

    res = _compute_metrics(np.asarray(b_true), np.asarray(b_pred))
    res["num_blocks"] = len(b_true)
    return res


def _train_torch_5class(
    arch_name: str,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    epochs: int = 15,
    batch_size: int = 128,
    lr: float = 1e-3,
) -> Tuple[nn.Module, np.ndarray, np.ndarray, Dict[str, Any]]:
    set_seed(RANDOM_SEED)
    mean, std = _fit_channel_stats(X_tr)
    X_tr_n = _apply_channel_stats(X_tr, mean, std)
    X_va_n = _apply_channel_stats(X_va, mean, std)

    tr_ds = TensorDataset(
        torch.tensor(X_tr_n[:, np.newaxis, :, :], dtype=torch.float32),
        torch.tensor(y_tr, dtype=torch.long),
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True)

    counts = np.bincount(y_tr, minlength=5).astype(np.float32)
    cls_weights = torch.tensor(np.sum(counts) / (5.0 * np.maximum(counts, 1.0)), dtype=torch.float32)

    if arch_name == "PyraConvTNet":
        model: nn.Module = PyraConvTNet(n_channels=X_tr.shape[1], n_classes=5)
    elif arch_name == "EEGTCNetLSTM":
        model = EEGTCNetLSTM(n_channels=X_tr.shape[1], n_classes=5)
    else:
        raise ValueError(arch_name)

    criterion = nn.CrossEntropyLoss(weight=cls_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    x_va_t = torch.tensor(X_va_n[:, np.newaxis, :, :], dtype=torch.float32)
    y_va_t = torch.tensor(y_va, dtype=torch.long)

    best_f1 = -1.0
    best_loss = float("inf")
    best_state = None
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_macro_f1": []}

    for _ in range(epochs):
        model.train()
        tot_loss = 0.0
        for bx, by in tr_loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            tot_loss += float(loss.item()) * len(by)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            va_logits = model(x_va_t)
            va_loss = float(criterion(va_logits, y_va_t).item())
            va_preds = torch.argmax(va_logits, dim=1).numpy()
            va_acc = float(accuracy_score(y_va, va_preds))
            va_f1 = float(f1_score(y_va, va_preds, average="macro", zero_division=0))

        history["train_loss"].append(round(tot_loss / max(1, len(y_tr)), 4))
        history["val_loss"].append(round(va_loss, 4))
        history["val_acc"].append(round(va_acc, 4))
        history["val_macro_f1"].append(round(va_f1, 4))

        if va_f1 > best_f1 or (va_f1 == best_f1 and va_loss < best_loss):
            best_f1 = va_f1
            best_loss = va_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, mean, std, history


def _predict_torch(model: nn.Module, X: np.ndarray, mean: np.ndarray, std: np.ndarray, batch_size: int = 256) -> np.ndarray:
    X_n = _apply_channel_stats(X, mean, std)
    probs_all = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(X_n), batch_size):
            xb = torch.tensor(X_n[start : start + batch_size, np.newaxis, :, :], dtype=torch.float32)
            logits = model(xb)
            probs_all.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(probs_all, axis=0)


def _fit_xdawn_5class(X_tr: np.ndarray, y_tr: np.ndarray) -> Any:
    pipe = make_pipeline(
        XdawnCovariances(nfilter=3, estimator="lwf"),
        TangentSpace(metric="riemann"),
        StandardScaler(),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
    )
    pipe.fit(X_tr.astype(np.float64), y_tr)
    return pipe


def train_and_evaluate_five_appliance_models(force_rebuild: bool = False, epochs: int = 15) -> Dict[str, Any]:
    t0 = time.time()
    set_seed(RANDOM_SEED)
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    ds = build_five_appliance_dataset(force_rebuild=force_rebuild)
    X, y, groups, block_files, audit = ds["X"], ds["y"], ds["groups"], ds["block_files"], ds["audit"]

    tv_mask, te_mask, tv_subs, te_subs = make_subject_independent_holdout(y, groups, seed=RANDOM_SEED)
    X_tv, y_tv, g_tv = X[tv_mask], y[tv_mask], groups[tv_mask]
    X_te, y_te, g_te, bf_te = X[te_mask], y[te_mask], groups[te_mask], block_files[te_mask]

    print(f"Dataset ready: total_epochs={len(y)}, trainval={len(y_tv)} ({len(set(g_tv))} subs), heldout_test={len(y_te)} ({len(set(g_te))} subs)", flush=True)

    sgkf = StratifiedGroupKFold(n_splits=4)
    cv_results: Dict[str, Any] = {}

    for arch in ("xDAWN_sLDA", "EEGTCNetLSTM", "PyraConvTNet"):
        fold_metrics = []
        oof_preds = np.zeros_like(y_tv)
        oof_probs = np.zeros((len(y_tv), 5), dtype=np.float32)

        for fold_idx, (tr_i, va_i) in enumerate(sgkf.split(X_tv, y_tv, g_tv), start=1):
            X_f_tr, y_f_tr = X_tv[tr_i], y_tv[tr_i]
            X_f_va, y_f_va = X_tv[va_i], y_tv[va_i]
            assert len(set(g_tv[tr_i]) & set(g_tv[va_i])) == 0, "Subject leakage detected!"

            if arch == "xDAWN_sLDA":
                pipe = _fit_xdawn_5class(X_f_tr, y_f_tr)
                va_probs = pipe.predict_proba(X_f_va.astype(np.float64))
            else:
                mdl, m_tr, s_tr, _ = _train_torch_5class(arch, X_f_tr, y_f_tr, X_f_va, y_f_va, epochs=epochs)
                va_probs = _predict_torch(mdl, X_f_va, m_tr, s_tr)

            va_preds = np.argmax(va_probs, axis=1)
            oof_preds[va_i] = va_preds
            oof_probs[va_i] = va_probs
            fm = _compute_metrics(y_f_va, va_preds)
            fm["fold"] = fold_idx
            fm["val_participants"] = len(set(g_tv[va_i]))
            fold_metrics.append(fm)
            print(f"[{arch}] Fold {fold_idx}: acc={fm['overall_accuracy']:.4f}, macro_f1={fm['macro_f1']:.4f}", flush=True)

        cv_agg = _compute_metrics(y_tv, oof_preds)
        cv_results[arch] = {
            "oof_metrics": cv_agg,
            "folds": fold_metrics,
            "mean_fold_accuracy": round(float(np.mean([f["overall_accuracy"] for f in fold_metrics])), 4),
            "std_fold_accuracy": round(float(np.std([f["overall_accuracy"] for f in fold_metrics])), 4),
            "mean_fold_macro_f1": round(float(np.mean([f["macro_f1"] for f in fold_metrics])), 4),
        }

    # Select best architecture strictly by CV macro F1 (never using held-out test set)
    best_arch = max(cv_results.keys(), key=lambda a: cv_results[a]["oof_metrics"]["macro_f1"])
    print(f"Best CV architecture: {best_arch} (OOF macro_f1={cv_results[best_arch]['oof_metrics']['macro_f1']})", flush=True)

    # Train final models on the 55 Train/CV subjects (with an internal subject-grouped validation
    # split for torch early stopping) and evaluate once on the untouched 14-subject test set
    inner_sgkf = StratifiedGroupKFold(n_splits=5)
    inner_tr_i, inner_va_i = next(inner_sgkf.split(X_tv, y_tv, g_tv))

    test_evaluations: Dict[str, Any] = {}

    # 1. xDAWN_sLDA final
    xdawn_final = _fit_xdawn_5class(X_tv, y_tv)
    xdawn_te_probs = xdawn_final.predict_proba(X_te.astype(np.float64))
    xdawn_te_preds = np.argmax(xdawn_te_probs, axis=1)
    test_evaluations["xDAWN_sLDA"] = {
        "epoch_level": _compute_metrics(y_te, xdawn_te_preds),
        "block_level": _compute_block_level_metrics(xdawn_te_probs, y_te, bf_te),
    }
    with open(SAVE_DIR / "xdawn_5class.pkl", "wb") as f:
        pickle.dump(xdawn_final, f)

    # 2. EEGTCNetLSTM final
    tc_model, tc_mean, tc_std, tc_hist = _train_torch_5class(
        "EEGTCNetLSTM", X_tv[inner_tr_i], y_tv[inner_tr_i], X_tv[inner_va_i], y_tv[inner_va_i], epochs=epochs
    )
    tc_te_probs = _predict_torch(tc_model, X_te, tc_mean, tc_std)
    test_evaluations["EEGTCNetLSTM"] = {
        "epoch_level": _compute_metrics(y_te, np.argmax(tc_te_probs, axis=1)),
        "block_level": _compute_block_level_metrics(tc_te_probs, y_te, bf_te),
        "training_history": tc_hist,
    }
    torch.save({
        "arch": "EEGTCNetLSTM",
        "model_state_dict": tc_model.state_dict(),
        "n_channels": len(COMMON_24_CHANNELS),
        "n_classes": 5,
        "channel_mean": tc_mean,
        "channel_std": tc_std,
    }, SAVE_DIR / "eegtcnet_5class.pt")

    # 3. PyraConvTNet final
    pyra_model, pyra_mean, pyra_std, pyra_hist = _train_torch_5class(
        "PyraConvTNet", X_tv[inner_tr_i], y_tv[inner_tr_i], X_tv[inner_va_i], y_tv[inner_va_i], epochs=epochs
    )
    pyra_te_probs = _predict_torch(pyra_model, X_te, pyra_mean, pyra_std)
    test_evaluations["PyraConvTNet"] = {
        "epoch_level": _compute_metrics(y_te, np.argmax(pyra_te_probs, axis=1)),
        "block_level": _compute_block_level_metrics(pyra_te_probs, y_te, bf_te),
        "training_history": pyra_hist,
    }
    torch.save({
        "arch": "PyraConvTNet",
        "model_state_dict": pyra_model.state_dict(),
        "n_channels": len(COMMON_24_CHANNELS),
        "n_classes": 5,
        "channel_mean": pyra_mean,
        "channel_std": pyra_std,
    }, SAVE_DIR / "pyraconvtnet_5class.pt")

    # Save canonical configuration & evaluation report
    config_payload = {
        "selected_model_architecture": best_arch,
        "model_checkpoint": (
            "xdawn_5class.pkl" if best_arch == "xDAWN_sLDA"
            else ("eegtcnet_5class.pt" if best_arch == "EEGTCNetLSTM" else "pyraconvtnet_5class.pt")
        ),
        "class_to_index": {v: k for k, v in FIVE_APPLIANCE_CLASSES.items()},
        "index_to_class": {str(k): v for k, v in FIVE_APPLIANCE_CLASSES.items()},
        "required_channels": COMMON_24_CHANNELS,
        "num_channels": len(COMMON_24_CHANNELS),
        "preprocessing": {
            "original_sampling_rate_hz": FS_ORIGINAL,
            "target_sampling_rate_hz": FS_TARGET,
            "bandpass_hz": [LOWCUT_HZ, HIGHCUT_HZ],
            "filter_order": 4,
            "epoch_window_sec": [-PRE_SEC, POST_SEC],
            "baseline_window_sec": [-PRE_SEC, 0.0],
            "epoch_samples": EPOCH_POINTS,
            "per_epoch_channel_zscore": True,
            "outlier_clip_sigma": 6.0,
        },
        "normalization_stats": {
            "PyraConvTNet": {"channel_mean": pyra_mean.squeeze().tolist(), "channel_std": pyra_std.squeeze().tolist()},
            "EEGTCNetLSTM": {"channel_mean": tc_mean.squeeze().tolist(), "channel_std": tc_std.squeeze().tolist()},
            "xDAWN_sLDA": "StandardScaler fitted inside CV/train pipeline on tangent space features",
        },
    }
    (SAVE_DIR / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")

    duration_sec = round(time.time() - t0, 2)
    report = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "training_duration_seconds": duration_sec,
        "dataset_audit": audit,
        "splits": {
            "trainval_participants_count": int(len(set(g_tv))),
            "trainval_epochs": int(len(y_tv)),
            "trainval_participants": tv_subs,
            "test_participants_count": int(len(set(g_te))),
            "test_epochs": int(len(y_te)),
            "test_participants": te_subs,
            "test_class_distribution": {FIVE_APPLIANCE_CLASSES[i]: int(np.sum(y_te == i)) for i in range(5)},
        },
        "selected_model": best_arch,
        "cross_validation_4fold_subject_independent": cv_results,
        "held_out_test_subject_independent": test_evaluations,
    }
    (SAVE_DIR / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def predict_five_appliance_file(mat_path: Path, class_id_hint: int, model_name: Optional[str] = None) -> Dict[str, Any]:
    """
    Runs end-to-end preprocessing and 5-class inference on a held-out .mat block
    using the saved versioned five-appliance model.
    """
    cfg = json.loads((SAVE_DIR / "config.json").read_text(encoding="utf-8"))
    arch = model_name or cfg["selected_model_architecture"]

    sig_24, trig, status = _load_block_mat(mat_path, class_id_hint)
    if status != "ok" or sig_24 is None or trig is None:
        raise ValueError(f"Failed to load {mat_path}: {status}")
    ep, total_flashes, ep_status = _extract_stimulus_epochs_from_block(sig_24, trig, max_epochs_per_block=10)
    if ep_status != "ok" or len(ep) == 0:
        raise ValueError(f"No valid epochs in {mat_path}: {ep_status}")

    if arch == "xDAWN_sLDA":
        with open(SAVE_DIR / "xdawn_5class.pkl", "rb") as f:
            pipe = pickle.load(f)
        probs = pipe.predict_proba(ep.astype(np.float64))
    else:
        ckpt_name = "pyraconvtnet_5class.pt" if arch == "PyraConvTNet" else "eegtcnet_5class.pt"
        ckpt = torch.load(SAVE_DIR / ckpt_name, map_location="cpu", weights_only=False)
        mdl = PyraConvTNet(n_channels=ckpt["n_channels"], n_classes=5) if arch == "PyraConvTNet" else EEGTCNetLSTM(n_channels=ckpt["n_channels"], n_classes=5)
        mdl.load_state_dict(ckpt["model_state_dict"])
        probs = _predict_torch(mdl, ep, ckpt["channel_mean"], ckpt["channel_std"])

    mean_probs = np.mean(probs, axis=0)
    pred_id = int(np.argmax(mean_probs))
    return {
        "file": mat_path.name,
        "model_architecture": arch,
        "epochs_evaluated": int(len(ep)),
        "input_tensor_shape": list(ep.shape),
        "predicted_class_id": pred_id,
        "predicted_appliance": FIVE_APPLIANCE_CLASSES[pred_id],
        "confidence": round(float(mean_probs[pred_id]), 4),
        "class_probabilities": {FIVE_APPLIANCE_CLASSES[i]: round(float(mean_probs[i]), 4) for i in range(5)},
        "total_flashes_in_block": total_flashes,
    }


# =============================================================================
# IMPROVED FILTER-BANK RIEMANNIAN + WIDEBAND SPECTRAL 5-APPLIANCE PIPELINE
# =============================================================================
FB_BAND_DEFS: List[Tuple[str, float, float]] = [
    ("delta", 0.5, 4.0),
    ("theta", 4.0, 7.2),
    ("alpha8", 7.2, 13.0),
    ("beta1", 13.0, 20.0),
    ("beta2", 20.0, 32.0),
    ("gamma", 30.0, 42.0),
    ("erp", 0.5, 15.0),
    ("wide", 0.5, 42.0),
]

FB_PSD_BINS: List[Tuple[float, float]] = [
    (0.5, 4.0), (4.0, 7.2), (7.2, 8.8), (8.8, 12.5), (12.5, 15.2),
    (15.2, 16.8), (16.8, 22.5), (22.5, 25.5), (25.5, 32.0), (32.0, 42.0),
]

FB_ENSEMBLE_PATH = SAVE_DIR / "filterbank_ensemble_5class.pkl"
COMPARISON_REPORT_PATH = SAVE_DIR / "evaluation_comparison.json"


def extract_block_multiband_features(
    sig_24: np.ndarray,
    sfreq: float,
    triggers: Optional[np.ndarray] = None,
) -> Optional[Tuple[Dict[str, np.ndarray], np.ndarray]]:
    """
    Extracts 8-band regularized spatial covariances (24x24 SPD matrices) and
    10-bin wideband relative log-PSD features (0.5-42 Hz) from a 24-channel recording.
    Shared by both training and live EEG upload inference for zero train/serve skew.
    """
    sig = np.asarray(sig_24, dtype=np.float64)
    if sig.ndim != 2 or sig.shape[0] != len(COMMON_24_CHANNELS):
        return None
    n_samples = sig.shape[1]
    fs = float(sfreq)
    if fs <= 0 or n_samples < int(0.8 * fs):
        return None
    if np.isnan(sig).any() or np.isinf(sig).any():
        return None

    # Respect 11/12/13 stimulation segment when present
    s0, e0 = 0, n_samples
    if triggers is not None and len(triggers) == n_samples:
        t11 = np.where(triggers == 11)[0]
        t12 = np.where(triggers == 12)[0]
        t13 = np.where(triggers == 13)[0]
        if len(t12) > 0:
            cand_s = int(t12[0])
            if len(t11) > 0 and int(t11[0]) > cand_s and (int(t11[0]) - cand_s) < 20:
                cand_s = int(t11[0])
            cand_e = int(t13[0]) if len(t13) > 0 and int(t13[0]) > cand_s else n_samples
            if cand_e - cand_s >= int(1.0 * fs):
                s0, e0 = cand_s, cand_e

    nyq = 0.5 * fs
    covs: Dict[str, np.ndarray] = {}
    wide_seg: Optional[np.ndarray] = None
    n_ch = sig.shape[0]

    for nm, lo, hi in FB_BAND_DEFS:
        eff_hi = min(hi, 0.92 * nyq)
        eff_lo = min(lo, eff_hi * 0.5)
        if eff_hi <= eff_lo + 0.2:
            c = np.eye(n_ch, dtype=np.float64)
        else:
            sos = butter(4, [eff_lo / nyq, eff_hi / nyq], btype="bandpass", output="sos")
            padlen = min(3 * (2 * len(sos) + 1), max(0, n_samples - 1))
            filtered = sosfiltfilt(sos, sig, axis=1, padlen=padlen)
            seg = filtered[:, s0:e0]
            ch_std = np.std(seg, axis=1, keepdims=True)
            if np.any(ch_std < 1e-12):
                ch_std = np.maximum(ch_std, 1e-6)
            seg_n = (seg - np.mean(seg, axis=1, keepdims=True)) / (ch_std + 1e-6)
            c = np.cov(seg_n)
            tr_val = float(np.trace(c))
            if not np.isfinite(tr_val) or tr_val <= 0:
                c = np.eye(n_ch, dtype=np.float64)
            else:
                c = 0.95 * c + 0.05 * (tr_val / float(n_ch)) * np.eye(n_ch, dtype=np.float64)
            if nm == "wide":
                wide_seg = seg_n
        covs[nm] = c.astype(np.float64)

    if wide_seg is None:
        return None

    nperseg = min(int(round(fs)), wide_seg.shape[1])
    nperseg = max(32, nperseg)
    freqs, psd = welch(wide_seg, fs=fs, nperseg=nperseg, axis=1)
    valid_mask = (freqs >= 0.5) & (freqs <= min(42.0, 0.92 * nyq))
    denom = np.sum(psd[:, valid_mask], axis=1, keepdims=True) + 1e-12

    per_ch_bp = []
    global_bp = []
    for f_lo, f_hi in FB_PSD_BINS:
        m = (freqs >= f_lo) & (freqs <= f_hi)
        if np.any(m):
            rel = np.sum(psd[:, m], axis=1, keepdims=True) / denom
        else:
            rel = np.zeros((n_ch, 1), dtype=np.float64)
        lp = np.log1p(rel * 100.0)
        per_ch_bp.append(lp)
        global_bp.append(float(np.mean(lp)))

    psd_vec = np.concatenate([np.concatenate(per_ch_bp, axis=1).reshape(-1), np.asarray(global_bp, dtype=np.float64)])
    return covs, psd_vec.astype(np.float64)


def _fit_filterbank_ensemble(
    cov_dict: Dict[str, np.ndarray],
    X_psd: np.ndarray,
    y_train: np.ndarray,
) -> Dict[str, Any]:
    """Fits the multi-band Riemannian TangentSpace + PSD hybrid ensemble on training data only."""
    band_order = [nm for nm, _, _ in FB_BAND_DEFS]
    ts_pipes: Dict[str, Any] = {}
    feats_tr = []
    for nm in band_order:
        ts_p = make_pipeline(TangentSpace(metric="riemann"), StandardScaler())
        feats_tr.append(ts_p.fit_transform(cov_dict[nm], y_train))
        ts_pipes[nm] = ts_p

    psd_scaler = StandardScaler()
    feats_tr.append(psd_scaler.fit_transform(X_psd))
    F_tr = np.concatenate(feats_tr, axis=1)

    clf_lr = LogisticRegression(C=0.03, max_iter=1000, class_weight="balanced", random_state=RANDOM_SEED)
    clf_lr.fit(F_tr, y_train)

    clf_lda = LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=np.full(5, 0.2))
    clf_lda.fit(F_tr, y_train)

    clf_svc = CalibratedClassifierCV(
        SVC(C=1.5, kernel="rbf", class_weight="balanced", random_state=RANDOM_SEED),
        cv=3,
        method="sigmoid",
    )
    clf_svc.fit(F_tr, y_train)

    return {
        "band_order": band_order,
        "ts_pipes": ts_pipes,
        "psd_scaler": psd_scaler,
        "clf_lr": clf_lr,
        "clf_lda": clf_lda,
        "clf_svc": clf_svc,
        "weights": (0.40, 0.25, 0.35),
    }


def predict_filterbank_ensemble(
    bundle: Dict[str, Any],
    cov_dict: Dict[str, np.ndarray],
    X_psd: np.ndarray,
) -> np.ndarray:
    """Predicts 5-class probabilities from a fitted FilterBank Riemannian + Spectral bundle."""
    feats = [bundle["ts_pipes"][nm].transform(cov_dict[nm]) for nm in bundle["band_order"]]
    feats.append(bundle["psd_scaler"].transform(X_psd))
    F = np.concatenate(feats, axis=1)

    w_lr, w_lda, w_svc = bundle["weights"]
    probs = (
        w_lr * bundle["clf_lr"].predict_proba(F)
        + w_lda * bundle["clf_lda"].predict_proba(F)
        + w_svc * bundle["clf_svc"].predict_proba(F)
    )
    return probs


def build_wideband_block_dataset(force_rebuild: bool = False) -> Dict[str, Any]:
    """Builds and caches 8-band block covariances + wideband PSD across all 69 participants."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_npz = CACHE_DIR / "five_appliance_24ch_wideband_blocks.npz"
    if cache_npz.exists() and not force_rebuild:
        d = np.load(cache_npz, allow_pickle=False)
        covs = {nm: d[f"cov_{nm}"] for nm, _, _ in FB_BAND_DEFS}
        return {"covs": covs, "X_psd": d["X_psd"], "y": d["y"], "groups": d["groups"], "block_files": d["block_files"]}

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    selected = manifest["selected_participants"]

    cov_lists: Dict[str, List[np.ndarray]] = {nm: [] for nm, _, _ in FB_BAND_DEFS}
    psd_list: List[np.ndarray] = []
    y_list: List[int] = []
    g_list: List[str] = []
    bf_list: List[str] = []

    for cid, folder in APPLIANCE_FOLDERS.items():
        for sub in sorted(selected[folder]):
            gid = f"{folder}_{sub}"
            sub_dir = DATASET_DIR / folder / sub
            candidates = sorted(
                sub_dir.glob("*_Testing[0-9]*.mat"),
                key=lambda p: int("".join(c for c in p.stem.split("ing")[-1] if c.isdigit()) or 9999),
            )[:MAX_BLOCKS_PER_SUBJECT]
            for fpath in candidates:
                sig_24, trig, status = _load_block_mat(fpath, cid)
                if status != "ok" or sig_24 is None:
                    continue
                extracted = extract_block_multiband_features(sig_24, FS_ORIGINAL, trig)
                if extracted is None:
                    continue
                covs_i, psd_i = extracted
                for nm, _, _ in FB_BAND_DEFS:
                    cov_lists[nm].append(covs_i[nm])
                psd_list.append(psd_i)
                y_list.append(cid)
                g_list.append(gid)
                bf_list.append(str(fpath.relative_to(DATASET_DIR)))

    cov_arrs = {nm: np.asarray(v, dtype=np.float64) for nm, v in cov_lists.items()}
    X_psd = np.asarray(psd_list, dtype=np.float64)
    y_arr = np.asarray(y_list, dtype=np.int64)
    g_arr = np.asarray(g_list)
    bf_arr = np.asarray(bf_list)

    save_kwargs: Dict[str, Any] = {"X_psd": X_psd, "y": y_arr, "groups": g_arr, "block_files": bf_arr}
    for nm, arr in cov_arrs.items():
        save_kwargs[f"cov_{nm}"] = arr
    np.savez_compressed(cache_npz, **save_kwargs)
    return {"covs": cov_arrs, "X_psd": X_psd, "y": y_arr, "groups": g_arr, "block_files": bf_arr}


def train_and_evaluate_improved_five_appliance(force_rebuild_cache: bool = False) -> Dict[str, Any]:
    """
    Trains the Filter-Bank Riemannian + Wideband Spectral Ensemble using the EXACT SAME
    55-subject CV / 14-subject held-out split (RANDOM_SEED=42) and compares directly
    against baseline_v1 results without overwriting baseline checkpoints.
    """
    t0 = time.time()
    set_seed(RANDOM_SEED)
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    ds = build_wideband_block_dataset(force_rebuild=force_rebuild_cache)
    covs, X_psd, y, g = ds["covs"], ds["X_psd"], ds["y"], ds["groups"]

    tv_mask, te_mask, tv_subs, te_subs = make_subject_independent_holdout(y, g, seed=RANDOM_SEED)
    cov_tv = {nm: arr[tv_mask] for nm, arr in covs.items()}
    cov_te = {nm: arr[te_mask] for nm, arr in covs.items()}
    X_psd_tv, y_tv, g_tv = X_psd[tv_mask], y[tv_mask], g[tv_mask]
    X_psd_te, y_te, g_te = X_psd[te_mask], y[te_mask], g[te_mask]

    sgkf = StratifiedGroupKFold(n_splits=4)
    oof_probs = np.zeros((len(y_tv), 5), dtype=np.float64)
    fold_metrics = []

    for fold_idx, (tr_i, va_i) in enumerate(sgkf.split(X_psd_tv, y_tv, g_tv), start=1):
        assert len(set(g_tv[tr_i]) & set(g_tv[va_i])) == 0, "Subject leakage detected!"
        cov_f_tr = {nm: arr[tr_i] for nm, arr in cov_tv.items()}
        cov_f_va = {nm: arr[va_i] for nm, arr in cov_tv.items()}
        bundle_f = _fit_filterbank_ensemble(cov_f_tr, X_psd_tv[tr_i], y_tv[tr_i])
        va_probs = predict_filterbank_ensemble(bundle_f, cov_f_va, X_psd_tv[va_i])
        oof_probs[va_i] = va_probs
        fm = _compute_metrics(y_tv[va_i], np.argmax(va_probs, axis=1))
        fm["fold"] = fold_idx
        fm["val_participants"] = len(set(g_tv[va_i]))
        fold_metrics.append(fm)
        print(f"[FilterBank8_PSD_Ens] Fold {fold_idx}: blk_acc={fm['overall_accuracy']:.4f}, macro_f1={fm['macro_f1']:.4f}", flush=True)

    cv_oof = _compute_metrics(y_tv, np.argmax(oof_probs, axis=1))

    # Fit final improved ensemble on the exact 55 CV/train subjects, evaluate once on untouched 14 test subjects
    final_bundle = _fit_filterbank_ensemble(cov_tv, X_psd_tv, y_tv)
    te_probs = predict_filterbank_ensemble(final_bundle, cov_te, X_psd_te)
    te_metrics = _compute_metrics(y_te, np.argmax(te_probs, axis=1))
    te_metrics["num_blocks"] = int(len(y_te))

    with open(FB_ENSEMBLE_PATH, "wb") as f:
        pickle.dump(final_bundle, f)

    # Load baseline report (prefer preserved baseline_v1 copy if present)
    base_path = SAVE_DIR / "baseline_v1" / "evaluation_report.json"
    if not base_path.exists():
        base_path = SAVE_DIR / "evaluation_report.json"
    baseline_rep = json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else {}

    baseline_summary = {}
    for arch, res in baseline_rep.get("held_out_test_subject_independent", {}).items():
        blk = res.get("block_level", {})
        ep = res.get("epoch_level", {})
        baseline_summary[arch] = {
            "cv_oof_epoch_acc": baseline_rep.get("cross_validation_4fold_subject_independent", {}).get(arch, {}).get("oof_metrics", {}).get("overall_accuracy"),
            "held_out_epoch_acc": ep.get("overall_accuracy"),
            "held_out_block_acc": blk.get("overall_accuracy"),
            "held_out_block_balanced_acc": blk.get("balanced_accuracy"),
            "held_out_block_macro_f1": blk.get("macro_f1"),
            "held_out_block_per_class": {k: v.get("accuracy") for k, v in blk.get("per_class", {}).items()},
            "held_out_block_confusion_matrix": blk.get("confusion_matrix"),
        }

    comparison = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration_seconds": round(time.time() - t0, 2),
        "split_guarantee": {
            "trainval_participants": int(len(set(g_tv))),
            "trainval_blocks": int(len(y_tv)),
            "test_participants": int(len(set(g_te))),
            "test_blocks": int(len(y_te)),
            "test_participants_by_class": te_subs,
        },
        "baseline_models": baseline_summary,
        "improved_model": {
            "name": "FilterBank8_PSD_Ensemble",
            "cv_4fold_block_oof": cv_oof,
            "cv_4fold_folds": fold_metrics,
            "held_out_test_block_level": te_metrics,
        },
    }
    COMPARISON_REPORT_PATH.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    return comparison


BALANCED_XDAWN_PATH = SAVE_DIR / "xdawn_5class_balanced.pkl"
BALANCED_COMPARISON_PATH = SAVE_DIR / "evaluation_balanced_comparison.json"


def _fit_xdawn_balanced_5class(X_tr: np.ndarray, y_tr: np.ndarray) -> Any:
    """Fits xDAWN(3) + Riemannian TangentSpace + Shrinkage LDA with balanced class priors."""
    pipe = make_pipeline(
        XdawnCovariances(nfilter=3, estimator="lwf"),
        TangentSpace(metric="riemann"),
        StandardScaler(),
        LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=np.full(5, 0.2)),
    )
    pipe.fit(X_tr.astype(np.float64), y_tr)
    return pipe


def train_and_evaluate_balanced_xdawn(force_rebuild: bool = False) -> Dict[str, Any]:
    """
    Trains & evaluates class-prior-balanced xDAWN + TangentSpace + Shrinkage LDA
    on the exact same 55-subject CV / 14-subject held-out split (RANDOM_SEED=42),
    saving xdawn_5class_balanced.pkl separately from baseline checkpoints.
    """
    t0 = time.time()
    set_seed(RANDOM_SEED)
    SAVE_DIR.mkdir(parents=True, exist_ok=True)

    ds = build_five_appliance_dataset(force_rebuild=force_rebuild)
    X, y, g, bf = ds["X"], ds["y"], ds["groups"], ds["block_files"]
    tv_mask, te_mask, tv_subs, te_subs = make_subject_independent_holdout(y, g, seed=RANDOM_SEED)

    X_tv, y_tv, g_tv, bf_tv = X[tv_mask], y[tv_mask], g[tv_mask], bf[tv_mask]
    X_te, y_te, g_te, bf_te = X[te_mask], y[te_mask], g[te_mask], bf[te_mask]

    sgkf = StratifiedGroupKFold(n_splits=4)
    oof_probs = np.zeros((len(y_tv), 5), dtype=np.float64)
    for fold_idx, (tr_i, va_i) in enumerate(sgkf.split(X_tv, y_tv, g_tv), start=1):
        assert len(set(g_tv[tr_i]) & set(g_tv[va_i])) == 0, "Subject leakage detected!"
        mdl = _fit_xdawn_balanced_5class(X_tv[tr_i], y_tv[tr_i])
        oof_probs[va_i] = mdl.predict_proba(X_tv[va_i].astype(np.float64))

    cv_epoch = _compute_metrics(y_tv, np.argmax(oof_probs, axis=1))
    cv_block = _compute_block_level_metrics(oof_probs, y_tv, bf_tv)

    final_mdl = _fit_xdawn_balanced_5class(X_tv, y_tv)
    te_probs = final_mdl.predict_proba(X_te.astype(np.float64))
    te_epoch = _compute_metrics(y_te, np.argmax(te_probs, axis=1))
    te_block = _compute_block_level_metrics(te_probs, y_te, bf_te)

    with open(BALANCED_XDAWN_PATH, "wb") as f:
        pickle.dump(final_mdl, f)

    base_path = SAVE_DIR / "baseline_v1" / "evaluation_report.json"
    if not base_path.exists():
        base_path = SAVE_DIR / "evaluation_report.json"
    baseline_rep = json.loads(base_path.read_text(encoding="utf-8")) if base_path.exists() else {}
    base_xd = baseline_rep.get("held_out_test_subject_independent", {}).get("xDAWN_sLDA", {})
    base_cv = baseline_rep.get("cross_validation_4fold_subject_independent", {}).get("xDAWN_sLDA", {}).get("oof_metrics", {})

    summary = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "duration_seconds": round(time.time() - t0, 2),
        "baseline_xDAWN_sLDA": {
            "cv_epoch_acc": base_cv.get("overall_accuracy"),
            "cv_epoch_macro_f1": base_cv.get("macro_f1"),
            "held_out_epoch": base_xd.get("epoch_level", {}),
            "held_out_block": base_xd.get("block_level", {}),
        },
        "improved_xDAWN_sLDA_balanced": {
            "checkpoint": BALANCED_XDAWN_PATH.name,
            "cv_epoch": cv_epoch,
            "cv_block": cv_block,
            "held_out_epoch": te_epoch,
            "held_out_block": te_block,
        },
    }
    BALANCED_COMPARISON_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    rep = train_and_evaluate_five_appliance_models(force_rebuild=False)
    print("\n=== SUMMARY ===")
    print("Selected model:", rep["selected_model"])
    for arch, res in rep["held_out_test_subject_independent"].items():
        print(
            f"  {arch}: epoch_acc={res['epoch_level']['overall_accuracy']:.4f}, "
            f"epoch_macro_f1={res['epoch_level']['macro_f1']:.4f}, "
            f"block_acc={res['block_level']['overall_accuracy']:.4f}, "
            f"block_macro_f1={res['block_level']['macro_f1']:.4f}"
        )
