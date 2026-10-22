"""
EEG Preprocessing and Signal Conditioning Pipeline for Signal-to-Image Module.
Supports EDF, CSV, NPY, and NPZ formats.
Applies channel layout standardization, Butterworth bandpass filtering,
notch filtering, z-score normalization, epoching, and spatial-spectral feature extraction.
"""

import sys
from pathlib import Path
from typing import Union, Tuple, Optional, Dict, Any, List

_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import numpy as np
import pandas as pd
import scipy.signal
import torch

try:
    from signal_to_image.config import (
        SAMPLING_RATE,
        EXPECTED_SAMPLES,
        CHANNELS,
        NUM_CHANNELS,
        FILTER_LOWCUT,
        FILTER_HIGHCUT,
        FILTER_ORDER,
        NOTCH_FREQ,
        SUPPORTED_EEG_FORMATS
    )
except ImportError:
    from config import (
        SAMPLING_RATE,
        EXPECTED_SAMPLES,
        CHANNELS,
        NUM_CHANNELS,
        FILTER_LOWCUT,
        FILTER_HIGHCUT,
        FILTER_ORDER,
        NOTCH_FREQ,
        SUPPORTED_EEG_FORMATS
    )


def load_eeg_file(file_path: Union[str, Path]) -> np.ndarray:
    """
    Loads raw EEG signal from CSV, NPY, NPZ, or EDF files.
    Standardizes output to shape (14, T).
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"EEG file not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_EEG_FORMATS:
        raise ValueError(
            f"Unsupported file format '{ext}'. Supported formats: {SUPPORTED_EEG_FORMATS}"
        )

    if ext == ".csv":
        df = pd.read_csv(path)
        # Check if columns match channel names
        matched_cols = [c for c in CHANNELS if c in df.columns]
        if len(matched_cols) == NUM_CHANNELS:
            data = df[CHANNELS].to_numpy().T  # (14, T)
        else:
            # Fallback to numeric columns
            numeric_df = df.select_dtypes(include=[np.number])
            arr = numeric_df.to_numpy()
            if arr.shape[0] == NUM_CHANNELS:
                data = arr
            elif arr.shape[1] == NUM_CHANNELS:
                data = arr.T
            else:
                data = arr

    elif ext == ".npy":
        arr = np.load(path, allow_pickle=True)
        if arr.ndim == 1 and arr.dtype == object:
            # Packed object array like (eeg, label, subject)
            data = arr[0]
        else:
            data = arr

    elif ext == ".npz":
        npz = np.load(path, allow_pickle=True)
        # Search for canonical keys
        found_key = None
        for k in ['eeg', 'data', 'x', 'signal', 'raw']:
            if k in npz.files:
                found_key = k
                break
        if found_key is None:
            found_key = npz.files[0]
        data = npz[found_key]

    elif ext == ".edf":
        import mne
        # Suppress verbose mne info logging during inference
        raw = mne.io.read_raw_edf(str(path), preload=True, verbose='ERROR')
        # Check if expected channels exist in EDF
        available_ch = raw.ch_names
        common_ch = [c for c in CHANNELS if c in available_ch]
        if len(common_ch) == NUM_CHANNELS:
            raw.pick(CHANNELS)
            data = raw.get_data()
        elif len(available_ch) >= NUM_CHANNELS:
            raw.pick(available_ch[:NUM_CHANNELS])
            data = raw.get_data()
        else:
            data = raw.get_data()

    data = np.asarray(data, dtype=np.float32)

    # Standardize shape to (14, T)
    if data.ndim == 2:
        if data.shape[0] != NUM_CHANNELS and data.shape[1] == NUM_CHANNELS:
            data = data.T
    elif data.ndim == 3 and data.shape[0] == 1:
        data = np.squeeze(data, axis=0)
        if data.shape[0] != NUM_CHANNELS and data.shape[1] == NUM_CHANNELS:
            data = data.T

    return data


def validate_eeg_input(
    data: Union[str, Path, pd.DataFrame, np.ndarray, torch.Tensor]
) -> Tuple[bool, str, Optional[np.ndarray]]:
    """
    Validates EEG input structure, channel count, duration, and signal integrity.
    
    Returns:
        (is_valid, error_message, validated_numpy_array)
    """
    try:
        if isinstance(data, (str, Path)):
            arr = load_eeg_file(data)
        elif isinstance(data, pd.DataFrame):
            matched_cols = [c for c in CHANNELS if c in data.columns]
            if len(matched_cols) == NUM_CHANNELS:
                arr = data[CHANNELS].to_numpy().T
            else:
                arr = data.select_dtypes(include=[np.number]).to_numpy()
                if arr.shape[0] != NUM_CHANNELS and arr.shape[1] == NUM_CHANNELS:
                    arr = arr.T
        elif isinstance(data, torch.Tensor):
            arr = data.detach().cpu().numpy()
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr.squeeze(0)
            if arr.ndim == 2 and arr.shape[0] != NUM_CHANNELS and arr.shape[1] == NUM_CHANNELS:
                arr = arr.T
        elif isinstance(data, np.ndarray):
            arr = data.copy()
            if arr.ndim == 3 and arr.shape[0] == 1:
                arr = arr.squeeze(0)
            if arr.ndim == 2 and arr.shape[0] != NUM_CHANNELS and arr.shape[1] == NUM_CHANNELS:
                arr = arr.T
        else:
            return False, f"Unsupported data type: {type(data)}", None

        # Check Dimensions
        if arr.ndim != 2:
            return False, f"Expected 2D array (channels, time), got {arr.ndim}D shape {arr.shape}", None

        n_channels, n_samples = arr.shape
        if n_channels != NUM_CHANNELS:
            return False, (
                f"Channel count mismatch: Expected {NUM_CHANNELS} channels "
                f"({', '.join(CHANNELS)}), but found {n_channels}."
            ), None

        if n_samples < 32:
            return False, f"Signal length too short ({n_samples} samples; minimum 32 samples required).", None

        # Check for NaN / Inf
        if np.isnan(arr).any():
            return False, "EEG signal contains NaN (Not a Number) values.", None
        if np.isinf(arr).any():
            return False, "EEG signal contains infinite values.", None

        return True, "", arr.astype(np.float32)

    except Exception as e:
        return False, f"Validation failure: {str(e)}", None


def bandpass_filter(
    data: np.ndarray,
    fs: int = SAMPLING_RATE,
    lowcut: float = FILTER_LOWCUT,
    highcut: float = FILTER_HIGHCUT,
    order: int = FILTER_ORDER
) -> np.ndarray:
    """Applies zero-phase Butterworth bandpass filter across all channels."""
    nyq = 0.5 * fs
    low = max(0.01, lowcut / nyq)
    high = min(0.99, highcut / nyq)
    
    sos = scipy.signal.butter(order, [low, high], btype='bandpass', output='sos')
    # Filter each channel along axis -1
    filtered = scipy.signal.sosfiltfilt(sos, data, axis=-1)
    return filtered.astype(np.float32)


def notch_filter(
    data: np.ndarray,
    fs: int = SAMPLING_RATE,
    freq: float = NOTCH_FREQ,
    q: float = 30.0
) -> np.ndarray:
    """Applies zero-phase notch filter to eliminate AC power line interference."""
    nyq = 0.5 * fs
    if freq >= nyq:
        return data  # Skip notch if sampling rate is too low for line frequency
    b, a = scipy.signal.iirnotch(freq, q, fs=fs)
    notched = scipy.signal.filtfilt(b, a, data, axis=-1)
    return notched.astype(np.float32)


def normalize_eeg(data: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Channel-wise Z-score normalization (zero mean, unit variance)."""
    mean = np.mean(data, axis=-1, keepdims=True)
    std = np.std(data, axis=-1, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    return ((data - mean) / std).astype(np.float32)


def preprocess_eeg(
    eeg_data: Union[str, Path, pd.DataFrame, np.ndarray, torch.Tensor],
    fs: int = SAMPLING_RATE,
    target_samples: int = EXPECTED_SAMPLES,
    to_tensor: bool = False
) -> Union[np.ndarray, torch.Tensor]:
    """
    Complete preprocessing pipeline:
    1. Validation & Loading
    2. Zero-phase Butterworth Bandpass (0.5 - 40 Hz)
    3. Powerline Notch (50 Hz)
    4. Channel-wise Z-score Normalization
    5. Temporal slicing/padding to target length (128 samples)
    """
    is_valid, err_msg, arr = validate_eeg_input(eeg_data)
    if not is_valid:
        raise ValueError(f"EEG Signal Error: {err_msg}")

    # Bandpass Filter
    filtered = bandpass_filter(arr, fs=fs)

    # Optional Notch Filter
    if fs >= 100:
        filtered = notch_filter(filtered, fs=fs)

    # Normalization
    normed = normalize_eeg(filtered)

    # Epoch length normalization (exact target_samples)
    current_samples = normed.shape[-1]
    if current_samples == target_samples:
        epoch = normed
    elif current_samples > target_samples:
        # Center crop
        start = (current_samples - target_samples) // 2
        epoch = normed[:, start:start + target_samples]
    else:
        # Zero-pad symmetrically
        pad_total = target_samples - current_samples
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        epoch = np.pad(normed, ((0, 0), (pad_left, pad_right)), mode='constant')

    if to_tensor:
        # Output shape for PyTorch model: (1, 14, target_samples)
        tensor = torch.tensor(epoch, dtype=torch.float32).unsqueeze(0)
        return tensor

    return epoch.astype(np.float32)


def extract_spatial_spectral_features(eeg_segment: np.ndarray, fs: int = SAMPLING_RATE) -> np.ndarray:
    """
    Extracts 149 neuroscientific spatial-spectral features from a 14-channel EEG segment:
    - 5 Clinical bands (Delta, Theta, Alpha, Beta, Gamma) across all 14 channels (70 features)
    - 7 Hemispheric asymmetry pairs across 5 bands (35 features)
    - Channel statistical moments: variance, peak-to-peak amplitude, skewness (42 features)
    - Frontal cognitive ratios: Theta/Beta, Alpha/Theta (2 features)
    """
    if eeg_segment.ndim == 3:
        eeg_segment = eeg_segment.squeeze(0)

    # Clinical Frequency Bands
    bands = [
        (0.5, 4.0),   # Delta
        (4.0, 8.0),   # Theta
        (8.0, 13.0),  # Alpha
        (13.0, 30.0), # Beta
        (30.0, 40.0)  # Gamma
    ]
    nyq = 0.5 * fs
    n_ch, n_pts = eeg_segment.shape
    fft_vals = np.abs(np.fft.rfft(eeg_segment, axis=-1)) ** 2
    freqs = np.fft.rfftfreq(n_pts, 1.0 / fs)

    # 1. Band energies
    band_powers = []
    for low, high in bands:
        mask = (freqs >= low) & (freqs <= high)
        if np.any(mask):
            p = np.sum(fft_vals[:, mask], axis=-1)
        else:
            p = np.zeros(n_ch)
        band_powers.append(p)
    band_powers = np.array(band_powers)  # (5, 14)
    band_features = band_powers.flatten()  # 70 features

    # 2. Hemispheric Asymmetries (Emotiv layout: AF3-AF4, F7-F8, F3-F4, FC5-FC6, T7-T8, P7-P8, O1-O2)
    # Channel index mapping
    ch_idx = {ch: idx for idx, ch in enumerate(CHANNELS)}
    asym_pairs = [
        ('AF3', 'AF4'),
        ('F7', 'F8'),
        ('F3', 'F4'),
        ('FC5', 'FC6'),
        ('T7', 'T8'),
        ('P7', 'P8'),
        ('O1', 'O2')
    ]
    asym_features = []
    for left_ch, right_ch in asym_pairs:
        l_idx = ch_idx[left_ch]
        r_idx = ch_idx[right_ch]
        diff = band_powers[:, l_idx] - band_powers[:, r_idx]  # 5 band differences
        asym_features.extend(diff)
    asym_features = np.array(asym_features)  # 35 features

    # 3. Statistical moments per channel
    variance = np.var(eeg_segment, axis=-1)
    ptp = np.ptp(eeg_segment, axis=-1)
    # Skewness
    mean = np.mean(eeg_segment, axis=-1, keepdims=True)
    std = np.std(eeg_segment, axis=-1, keepdims=True) + 1e-8
    skewness = np.mean(((eeg_segment - mean) / std) ** 3, axis=-1)
    stat_features = np.concatenate([variance, ptp, skewness])  # 42 features

    # 4. Cognitive Ratios (Frontal AF3 + AF4)
    af_indices = [ch_idx['AF3'], ch_idx['AF4']]
    theta_energy = np.mean(band_powers[1, af_indices]) + 1e-8
    alpha_energy = np.mean(band_powers[2, af_indices]) + 1e-8
    beta_energy = np.mean(band_powers[3, af_indices]) + 1e-8
    theta_beta_ratio = theta_energy / beta_energy
    alpha_theta_ratio = alpha_energy / theta_energy
    ratio_features = np.array([theta_beta_ratio, alpha_theta_ratio])  # 2 features

    # Total: 70 + 35 + 42 + 2 = 149 features
    all_features = np.concatenate([band_features, asym_features, stat_features, ratio_features])
    return all_features.astype(np.float32)
