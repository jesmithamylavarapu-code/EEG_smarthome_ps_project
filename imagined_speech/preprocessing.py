"""
Preprocessing pipeline for the Imagined-Speech EEG Module.

This single unified module is used for BOTH training and real-time inference.
It provides rigorous input validation, channel ordering, DC-offset removal,
zero-phase Butterworth bandpass filtering, and per-channel standardization.
"""

from pathlib import Path
from typing import Union, Tuple, Optional
import numpy as np
import pandas as pd
import scipy.signal as signal
import torch

from config import (
    CHANNELS,
    NUM_CHANNELS,
    SAMPLING_RATE,
    EXPECTED_SAMPLES,
    FILTER_LOWCUT,
    FILTER_HIGHCUT,
    FILTER_ORDER
)


def get_bandpass_sos(
    lowcut: float = FILTER_LOWCUT,
    highcut: float = FILTER_HIGHCUT,
    fs: int = SAMPLING_RATE,
    order: int = FILTER_ORDER
) -> np.ndarray:
    """
    Construct Second-Order Sections (SOS) for 4th-order Butterworth bandpass filter.
    Using SOS representation ensures numerical stability at low cutoff frequencies.
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    if low <= 0 or high >= 1:
        raise ValueError(f"Filter cutoffs ({lowcut}, {highcut}) must be within (0, {nyq}) Hz")
    sos = signal.butter(order, [low, high], btype='bandpass', output='sos')
    return sos


# Cached SOS filter kernel
_CACHED_SOS = get_bandpass_sos()


def validate_eeg_input(
    data: Union[str, Path, pd.DataFrame, np.ndarray, torch.Tensor]
) -> Tuple[bool, Optional[str]]:
    """
    Validates whether the provided EEG input satisfies the structural and numerical
    requirements for 14-channel 128Hz 1-second imagined speech classification.

    Returns:
        (is_valid, error_message)
    """
    if isinstance(data, (str, Path)):
        path = Path(data)
        if not path.exists():
            return False, f"File does not exist: {path}"
        if not path.is_file():
            return False, f"Path is not a regular file: {path}"
        try:
            df = pd.read_csv(path)
            return validate_eeg_input(df)
        except Exception as e:
            return False, f"Failed to read CSV file: {str(e)}"

    elif isinstance(data, pd.DataFrame):
        # Check channel columns
        cols = list(data.columns)
        # Check if standard channels are present in DataFrame columns
        present_channels = [ch for ch in CHANNELS if ch in cols]
        if len(present_channels) == NUM_CHANNELS:
            # Check length
            if len(data) != EXPECTED_SAMPLES:
                return False, f"Expected {EXPECTED_SAMPLES} time samples, but DataFrame has {len(data)} rows."
            vals = data[CHANNELS].values
            if np.isnan(vals).any() or np.isinf(vals).any():
                return False, "Input EEG contains NaN or Infinite values."
            return True, None
        else:
            # Check if columns are unnamed and shape matches (128, 14) or (128, 15 with index)
            num_numeric_cols = len(data.select_dtypes(include=[np.number]).columns)
            if data.shape == (EXPECTED_SAMPLES, NUM_CHANNELS):
                vals = data.values
                if np.isnan(vals).any() or np.isinf(vals).any():
                    return False, "Input EEG contains NaN or Infinite values."
                return True, None
            elif data.shape == (EXPECTED_SAMPLES, NUM_CHANNELS + 1):
                # Likely index + 14 channels
                vals = data.iloc[:, -NUM_CHANNELS:].values
                if np.isnan(vals).any() or np.isinf(vals).any():
                    return False, "Input EEG contains NaN or Infinite values."
                return True, None
            else:
                missing = [ch for ch in CHANNELS if ch not in cols]
                return False, (
                    f"DataFrame does not match required 14 EEG channels. "
                    f"Missing: {missing} or incorrect shape: {data.shape}"
                )

    elif isinstance(data, (np.ndarray, torch.Tensor)):
        arr = data.numpy() if isinstance(data, torch.Tensor) else np.asarray(data)
        if np.isnan(arr).any() or np.isinf(arr).any():
            return False, "Input EEG contains NaN or Infinite values."

        # Acceptable shapes:
        # (14, 128)
        # (128, 14)
        # (1, 14, 128)
        # (batch, 14, 128)
        # (batch, 1, 14, 128)
        if arr.ndim == 2:
            if arr.shape == (NUM_CHANNELS, EXPECTED_SAMPLES) or arr.shape == (EXPECTED_SAMPLES, NUM_CHANNELS):
                return True, None
            if arr.shape[0] != NUM_CHANNELS and arr.shape[1] != NUM_CHANNELS:
                return False, f"Invalid channel count: expected {NUM_CHANNELS} channels, got shape {arr.shape}."
            if arr.shape[0] != EXPECTED_SAMPLES and arr.shape[1] != EXPECTED_SAMPLES:
                return False, f"Invalid time samples: expected {EXPECTED_SAMPLES} samples, got shape {arr.shape}."
            return False, f"Invalid 2D shape {arr.shape}. Expected ({NUM_CHANNELS}, {EXPECTED_SAMPLES})."
        elif arr.ndim == 3:
            if arr.shape[1] == NUM_CHANNELS and arr.shape[2] == EXPECTED_SAMPLES:
                return True, None
            return False, f"Invalid 3D shape {arr.shape}. Expected (batch, {NUM_CHANNELS}, {EXPECTED_SAMPLES})."
        elif arr.ndim == 4:
            if arr.shape[1] == 1 and arr.shape[2] == NUM_CHANNELS and arr.shape[3] == EXPECTED_SAMPLES:
                return True, None
            return False, f"Invalid 4D shape {arr.shape}. Expected (batch, 1, {NUM_CHANNELS}, {EXPECTED_SAMPLES})."
        else:
            return False, f"Unsupported array dimensionality: {arr.ndim}. Expected 2D, 3D, or 4D array."

    return False, f"Unsupported input type: {type(data).__name__}"


def load_raw_eeg(data: Union[str, Path, pd.DataFrame, np.ndarray, torch.Tensor]) -> np.ndarray:
    """
    Loads raw EEG data from diverse input formats and standardizes to shape (14, 128).
    Applies strict channel ordering if channel names are available.
    """
    # First validate
    is_valid, err = validate_eeg_input(data)
    if not is_valid:
        raise ValueError(f"EEG Validation Error: {err}")

    if isinstance(data, (str, Path)):
        df = pd.read_csv(data)
        return load_raw_eeg(df)

    elif isinstance(data, pd.DataFrame):
        cols = list(data.columns)
        if all(ch in cols for ch in CHANNELS):
            arr = data[CHANNELS].values.T  # Shape: (14, 128)
            return arr.astype(np.float32)
        elif data.shape == (EXPECTED_SAMPLES, NUM_CHANNELS):
            return data.values.T.astype(np.float32)
        elif data.shape == (EXPECTED_SAMPLES, NUM_CHANNELS + 1):
            return data.iloc[:, -NUM_CHANNELS:].values.T.astype(np.float32)
        else:
            raise ValueError(f"Unable to extract {NUM_CHANNELS} channels from DataFrame of shape {data.shape}")

    elif isinstance(data, torch.Tensor):
        arr = data.detach().cpu().numpy().astype(np.float32)
    else:
        arr = np.asarray(data, dtype=np.float32)

    # Dimensionality standardization
    if arr.ndim == 2:
        if arr.shape == (EXPECTED_SAMPLES, NUM_CHANNELS):
            arr = arr.T  # Transpose to (14, 128)
        elif arr.shape == (NUM_CHANNELS, EXPECTED_SAMPLES):
            pass
        else:
            raise ValueError(f"Unexpected 2D shape {arr.shape}")
        return arr

    elif arr.ndim == 3:
        # Expected (batch, 14, 128)
        if arr.shape[1] == NUM_CHANNELS and arr.shape[2] == EXPECTED_SAMPLES:
            return arr
        raise ValueError(f"Unexpected 3D shape {arr.shape}. Expected (batch, 14, 128)")

    elif arr.ndim == 4:
        # Expected (batch, 1, 14, 128)
        if arr.shape[1] == 1 and arr.shape[2] == NUM_CHANNELS and arr.shape[3] == EXPECTED_SAMPLES:
            return arr.squeeze(1)
        raise ValueError(f"Unexpected 4D shape {arr.shape}. Expected (batch, 1, 14, 128)")

    raise ValueError(f"Unsupported array shape: {arr.shape}")


def preprocess_signal(
    raw_eeg: np.ndarray,
    fs: int = SAMPLING_RATE,
    lowcut: float = FILTER_LOWCUT,
    highcut: float = FILTER_HIGHCUT
) -> np.ndarray:
    """
    Applies the core EEG signal processing steps:
      1. DC offset removal (detrending baseline mean)
      2. 4th-order zero-phase Butterworth bandpass filter (0.5 - 40.0 Hz)
      3. Channel-wise robust Z-score standardization

    Args:
        raw_eeg: np.ndarray of shape (14, 128) or (batch, 14, 128)
        fs: Sampling rate (128 Hz)
        lowcut: Low-frequency cutoff (0.5 Hz)
        highcut: High-frequency cutoff (40.0 Hz)

    Returns:
        np.ndarray of exact same shape, cleaned and standardized (float32).
    """
    if raw_eeg.ndim == 2:
        # Shape: (14, 128)
        # 1. DC offset removal
        sig = raw_eeg - np.mean(raw_eeg, axis=1, keepdims=True)
        # 2. Bandpass filtering
        sos = _CACHED_SOS if (lowcut == FILTER_LOWCUT and highcut == FILTER_HIGHCUT and fs == SAMPLING_RATE) \
            else get_bandpass_sos(lowcut, highcut, fs)
        filtered = signal.sosfiltfilt(sos, sig, axis=1)
        # 3. Channel-wise Z-score standardization
        ch_mean = np.mean(filtered, axis=1, keepdims=True)
        ch_std = np.std(filtered, axis=1, keepdims=True) + 1e-8
        norm = (filtered - ch_mean) / ch_std
        return norm.astype(np.float32)

    elif raw_eeg.ndim == 3:
        # Shape: (batch, 14, 128)
        # 1. DC offset removal
        sig = raw_eeg - np.mean(raw_eeg, axis=2, keepdims=True)
        sos = _CACHED_SOS if (lowcut == FILTER_LOWCUT and highcut == FILTER_HIGHCUT and fs == SAMPLING_RATE) \
            else get_bandpass_sos(lowcut, highcut, fs)
        filtered = signal.sosfiltfilt(sos, sig, axis=2)
        ch_mean = np.mean(filtered, axis=2, keepdims=True)
        ch_std = np.std(filtered, axis=2, keepdims=True) + 1e-8
        norm = (filtered - ch_mean) / ch_std
        return norm.astype(np.float32)

    else:
        raise ValueError(f"preprocess_signal expects 2D or 3D array, got shape {raw_eeg.shape}")


# Multi-Band Frequency Configurations
BANDS_CONFIG = {
    'delta': (0.5, 4.0),
    'theta': (4.0, 8.0),
    'alpha': (8.0, 13.0),
    'beta': (13.0, 30.0),
    'gamma': (30.0, 40.0)
}

# Pre-computed filter coefficients for the 5 bands
BAND_SOS_FILTERS = {
    name: signal.butter(4, [low / (0.5 * SAMPLING_RATE), high / (0.5 * SAMPLING_RATE)], btype='bandpass', output='sos')
    for name, (low, high) in BANDS_CONFIG.items()
}


def extract_eeg_features(
    data: Union[str, Path, pd.DataFrame, np.ndarray, torch.Tensor]
) -> np.ndarray:
    """
    Extracts 143 spatial-spectral and cognitive biomarker features from raw 14-channel EEG:
      1. Time-domain statistics (variance, peak-to-peak amplitude, skewness per channel)
      2. Multi-band energies across Delta, Theta, Alpha, Beta, and Gamma rhythms
      3. Cross-band cognitive ratios (Theta/Beta, Alpha/Theta)
      4. Hemispheric linguistic asymmetries (AF3 vs AF4, F3 vs F4, T7 vs T8)
    
    Returns:
        np.ndarray of shape (143,) or (batch, 143)
    """
    raw = load_raw_eeg(data) # shape: (14, 128) or (batch, 14, 128)
    
    if raw.ndim == 2:
        # Single sample: (14, 128)
        sig = raw - np.mean(raw, axis=1, keepdims=True)
        feats = []
        
        # 1. Variance, peak-to-peak, skewness per channel (42 features)
        feats.extend(np.var(sig, axis=1))
        feats.extend(np.max(sig, axis=1) - np.min(sig, axis=1))
        # Skewness
        m2 = np.mean((sig - np.mean(sig, axis=1, keepdims=True))**2, axis=1)
        m3 = np.mean((sig - np.mean(sig, axis=1, keepdims=True))**3, axis=1)
        ch_skew = m3 / (m2**1.5 + 1e-8)
        feats.extend(ch_skew)
        
        # 2. Multi-band energies (70 features)
        band_energies = []
        for b_name in ['delta', 'theta', 'alpha', 'beta', 'gamma']:
            sos = BAND_SOS_FILTERS[b_name]
            filt = signal.sosfiltfilt(sos, sig, axis=1)
            eng = np.mean(filt ** 2, axis=1)
            band_energies.append(eng)
            feats.extend(eng)
            
        # 3. Cross-band ratios (28 features)
        theta_eng = band_energies[1] + 1e-8
        beta_eng = band_energies[3] + 1e-8
        alpha_eng = band_energies[2] + 1e-8
        feats.extend(theta_eng / beta_eng)
        feats.extend(alpha_eng / theta_eng)
        
        # 4. Hemispheric asymmetries (3 features)
        feats.append(float(np.mean(sig[0] ** 2) - np.mean(sig[13] ** 2))) # AF3 - AF4
        feats.append(float(np.mean(sig[2] ** 2) - np.mean(sig[11] ** 2))) # F3 - F4
        feats.append(float(np.mean(sig[4] ** 2) - np.mean(sig[9] ** 2)))  # T7 - T8
        
        return np.array(feats, dtype=np.float32)

    elif raw.ndim == 3:
        # Batch of samples: (batch, 14, 128)
        batch_feats = [extract_eeg_features(raw[i]) for i in range(raw.shape[0])]
        return np.array(batch_feats, dtype=np.float32)

    else:
        raise ValueError(f"extract_eeg_features expects 2D or 3D array, got shape {raw.shape}")


def preprocess_eeg(
    data: Union[str, Path, pd.DataFrame, np.ndarray, torch.Tensor],
    to_tensor: bool = True
) -> Union[torch.Tensor, np.ndarray]:
    """
    Primary API entry point for EEG preprocessing.
    Processes any valid input into the exact model tensor format:
    Shape: (batch, 1, 14, 128)

    Args:
        data: Raw EEG file path, DataFrame, numpy array, or tensor
        to_tensor: If True, returns torch.FloatTensor; if False, returns np.ndarray

    Returns:
        Tensor or array of shape (batch, 1, 14, 128)
    """
    raw = load_raw_eeg(data)
    processed = preprocess_signal(raw)

    if processed.ndim == 2:
        # Add batch and channel dimensions -> (1, 1, 14, 128)
        output = processed[np.newaxis, np.newaxis, :, :]
    elif processed.ndim == 3:
        # Add channel dimension -> (batch, 1, 14, 128)
        output = processed[:, np.newaxis, :, :]
    else:
        output = processed

    if to_tensor:
        return torch.from_numpy(output).float()
    return output
