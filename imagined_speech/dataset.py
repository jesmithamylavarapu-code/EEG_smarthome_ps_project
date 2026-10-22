"""
Dataset management and data loading for the EEGIS Imagined-Speech EEG Module.

Implements block-aware train/val/test splitting to prevent chunk-overlap data leakage,
high-performance caching, and PyTorch Dataset / DataLoader integration.
"""

from pathlib import Path
from typing import Dict, Tuple, Optional, List
import os
import glob
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from config import (
    DEFAULT_DATA_DIR,
    DEFAULT_CACHE_DIR,
    CHANNELS,
    SAMPLING_RATE,
    FOLDER_TO_COMMUNICATION_CLASS,
    FOLDER_TO_ALL_CLASSES,
    COMMUNICATION_CLASSES,
    ALL_CLASSES_WITH_REST,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    SPLIT_GAP_CHUNKS,
    BATCH_SIZE
)
from preprocessing import preprocess_signal


class EEGISDataset(Dataset):
    """
    PyTorch Dataset wrapping preprocessed EEG imagined-speech segments.
    Shape per sample: (1, 14, 128)
    """
    def __init__(self, signals: np.ndarray, labels: np.ndarray):
        """
        Args:
            signals: np.ndarray of shape (N, 1, 14, 128)
            labels: np.ndarray of shape (N,) integer class indices
        """
        assert len(signals) == len(labels), "Signals and labels length mismatch"
        self.signals = torch.from_numpy(signals).float()
        self.labels = torch.from_numpy(labels).long()

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.signals[idx], self.labels[idx]


def build_or_load_dataset(
    raw_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    include_rest: bool = False,
    force_rebuild: bool = False,
    split_gap: int = SPLIT_GAP_CHUNKS
) -> Dict[str, np.ndarray]:
    """
    Constructs or loads cached train/val/test splits from the EEGIS dataset.

    To eliminate data leakage caused by the 48-sample overlap between consecutive
    128-sample window chunks (readme step 8), splitting is done block-wise per class
    with a buffer gap separating the train, val, and test partitions.

    Returns:
        dict with keys: 'X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test',
        'class_map', 'num_classes'
    """
    raw_dir = Path(raw_dir or DEFAULT_DATA_DIR)
    cache_dir = Path(cache_dir or DEFAULT_CACHE_DIR)
    cache_dir.mkdir(parents=True, exist_ok=True)

    cache_suffix = "9class" if include_rest else "8class"
    cache_file = cache_dir / f"eegis_split_{cache_suffix}.npz"

    if cache_file.exists() and not force_rebuild:
        data = np.load(cache_file, allow_pickle=True)
        class_map = data['class_map'].item()
        return {
            'X_train': data['X_train'],
            'y_train': data['y_train'],
            'X_val': data['X_val'],
            'y_val': data['y_val'],
            'X_test': data['X_test'],
            'y_test': data['y_test'],
            'class_map': class_map,
            'num_classes': len(class_map)
        }

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw EEGIS directory not found at: {raw_dir}. "
            "Please ensure the dataset is extracted."
        )

    folder_map = FOLDER_TO_ALL_CLASSES if include_rest else FOLDER_TO_COMMUNICATION_CLASS
    class_map = ALL_CLASSES_WITH_REST if include_rest else COMMUNICATION_CLASSES

    train_signals, train_labels = [], []
    val_signals, val_labels = [], []
    test_signals, test_labels = [], []

    for folder_name, (word_label, class_idx) in folder_map.items():
        folder_path = raw_dir / folder_name
        if not folder_path.exists():
            continue

        # Sort files numerically: 0.csv, 1.csv, ..., N.csv
        file_paths = sorted(
            glob.glob(str(folder_path / "*.csv")),
            key=lambda p: int(Path(p).stem) if Path(p).stem.isdigit() else p
        )
        total_class_files = len(file_paths)
        if total_class_files == 0:
            continue

        n_train = int(total_class_files * TRAIN_RATIO)
        n_val = int(total_class_files * VAL_RATIO)

        # Block boundaries with gap isolation to prevent cross-chunk leakage
        train_files = file_paths[: max(0, n_train - split_gap)]
        val_files = file_paths[n_train: max(n_train, n_train + n_val - split_gap)]
        test_files = file_paths[n_train + n_val:]

        for flist, sig_list, lbl_list in [
            (train_files, train_signals, train_labels),
            (val_files, val_signals, val_labels),
            (test_files, test_signals, test_labels)
        ]:
            for fpath in flist:
                try:
                    df = pd.read_csv(fpath)
                    raw_arr = df[CHANNELS].values.T  # (14, 128)
                    proc_arr = preprocess_signal(raw_arr)  # (14, 128)
                    sig_list.append(proc_arr)
                    lbl_list.append(class_idx)
                except Exception as e:
                    # In case of corrupted files, skip safely
                    continue

    # Convert to standard model format: (N, 1, 14, 128)
    X_train = np.array(train_signals, dtype=np.float32)[:, np.newaxis, :, :]
    y_train = np.array(train_labels, dtype=np.int64)

    X_val = np.array(val_signals, dtype=np.float32)[:, np.newaxis, :, :]
    y_val = np.array(val_labels, dtype=np.int64)

    X_test = np.array(test_signals, dtype=np.float32)[:, np.newaxis, :, :]
    y_test = np.array(test_labels, dtype=np.int64)

    # Save to disk cache for fast loading in subsequent runs
    np.savez_compressed(
        cache_file,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        class_map=class_map
    )

    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test,
        'class_map': class_map,
        'num_classes': len(class_map)
    }


def get_dataloaders(
    raw_dir: Optional[Path] = None,
    cache_dir: Optional[Path] = None,
    include_rest: bool = False,
    batch_size: int = BATCH_SIZE,
    force_rebuild: bool = False
) -> Tuple[DataLoader, DataLoader, DataLoader, Dict[int, str]]:
    """
    Factory function returning ready-to-train PyTorch DataLoaders for train, val, and test.

    Returns:
        (train_loader, val_loader, test_loader, class_map)
    """
    dataset_dict = build_or_load_dataset(
        raw_dir=raw_dir,
        cache_dir=cache_dir,
        include_rest=include_rest,
        force_rebuild=force_rebuild
    )

    train_ds = EEGISDataset(dataset_dict['X_train'], dataset_dict['y_train'])
    val_ds = EEGISDataset(dataset_dict['X_val'], dataset_dict['y_val'])
    test_ds = EEGISDataset(dataset_dict['X_test'], dataset_dict['y_test'])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, drop_last=False)

    return train_loader, val_loader, test_loader, dataset_dict['class_map']
