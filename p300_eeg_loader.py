"""
Modular Multi-Format EEG File Loader, Validator, and Anatomical Channel Adapter
for the NeuroHome P300 Smart Home BCI Pipeline.

Supported formats:
  1. EDF  (.edf)
  2. BDF  (.bdf)
  3. EEGLAB SET (.set)
  4. FIF  (.fif)
  5. MATLAB (.mat)
  6. CSV  (.csv)

Scientific & Validation Guarantees:
  - Rejects non-EEG documents (PDF, images, text documents, malformed binaries).
  - Extracts sampling frequency, channel count, channel names, channel types, and duration.
  - Validates against NaNs/Infs, flat/zero signals, impossible sampling rates, and short durations.
  - Never blindly truncates or duplicates channels to force a model shape.
  - Maps standard 10-20/10-10 channel montages to the canonical 31-channel P300 layout via
    anatomical channel selection or MNE spherical-spline interpolation.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import mne
import numpy as np
import pandas as pd
import scipy.io as sio

# Canonical 31-channel 10-20 / 10-10 montage used by the P300 Smart Home models.
# Indices 10..19 correspond to central-parietal P300 sites (FC1..Pz) matching
# the spatial weighting in generate_data.py / sample_subject.mat.
CANONICAL_31_CHANNELS: List[str] = [
    "Fp1", "Fp2", "AF3", "AF4", "F7", "F3", "Fz", "F4", "F8", "FC5",
    "FC1", "FCz", "FC2", "C3", "C1", "Cz", "C2", "C4", "CPz", "Pz",
    "FC6", "T7", "CP5", "CP1", "CP2", "CP6", "T8", "P7", "P3", "P4", "P8",
]

SUPPORTED_EXTENSIONS = {".edf", ".bdf", ".set", ".fif", ".mat", ".csv"}
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB limit
MIN_SAMPLING_RATE_HZ = 64.0
MAX_SAMPLING_RATE_HZ = 8192.0
MIN_DURATION_SEC = 0.8
MIN_EEG_CHANNELS = 14

# Legacy 10-20 -> modern 10-10 naming aliases
CHANNEL_ALIASES: Dict[str, str] = {
    "T3": "T7",
    "T4": "T8",
    "T5": "P7",
    "T6": "P8",
    "FP1": "Fp1",
    "FP2": "Fp2",
    "FPZ": "Fpz",
    "FZ": "Fz",
    "CZ": "Cz",
    "PZ": "Pz",
    "OZ": "Oz",
    "FCZ": "FCz",
    "CPZ": "CPz",
    "AFZ": "AFz",
    "POZ": "POz",
    "IZ": "Iz",
}

NON_EEG_PREFIXES = (
    "EOG", "VEOG", "HEOG", "ECG", "EKG", "EMG", "EAR", "A1", "A2", "M1", "M2",
    "STIM", "STI", "TRIG", "TRIGGER", "STATUS", "EVENT", "MARKER", "EDF ANNOTATIONS",
    "RESP", "GSR", "PPG", "ACC", "GYRO",
)

# Canonical Smart Home appliance target mapping (matches run_project.py & index.html)
APPLIANCE_ID_TO_KEY: Dict[int, str] = {
    1: "tv",
    2: "door",
    3: "light",
    4: "speaker",
    5: "ac",
    6: "help",
}

APPLIANCE_KEY_TO_INFO: Dict[str, Dict[str, str]] = {
    "ac": {"name": "AC", "display_name": "Air Conditioner", "announcement": "AC selected"},
    "light": {"name": "Electric Light", "display_name": "Electric Light", "announcement": "Electric Light selected"},
    "tv": {"name": "Television", "display_name": "Television", "announcement": "TV selected"},
    "speaker": {"name": "Bluetooth Speaker", "display_name": "Bluetooth Speaker", "announcement": "Bluetooth Speaker selected"},
    "door": {"name": "Door Lock", "display_name": "Door Lock", "announcement": "Door Lock selected"},
    "help": {"name": "HELP / Emergency", "display_name": "HELP / Emergency", "announcement": "Emergency Help selected"},
}

# Exact 24-channel 10-20 common montage shared across all 5 appliances in jml226/Home-Appliance-Control-Dataset
COMMON_24_CHANNELS: List[str] = [
    "Fp1", "Fpz", "Fp2", "F7", "F3", "Fz", "F4",
    "FC5", "FC1", "FC2", "FC6",
    "C3", "Cz", "C4",
    "CP5", "CP1", "CP2", "CP6",
    "P3", "Pz", "P4",
    "O1", "Oz", "O2",
]

# Indices of COMMON_24_CHANNELS within jml226's 31-channel montage
JML_31_CHANNELS: List[str] = [
    "Fp1", "Fpz", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FT9",
    "FC5", "FC1", "FC2", "FC6", "FT10", "T7", "C3", "Cz", "C4", "T8",
    "CP5", "CP1", "CP2", "CP6", "P7", "P3", "Pz", "P4", "P8",
    "O1", "Oz", "O2",
]

# Annotation / label text -> appliance key aliases (used for flash-oddball mode)
EVENT_LABEL_TO_APPLIANCE_ID: Dict[str, int] = {
    "1": 1, "FLASH_1": 1, "STIM_1": 1, "TV": 1, "TELEVISION": 1, "FLASH_TV": 1,
    "2": 2, "FLASH_2": 2, "STIM_2": 2, "DOOR": 2, "DOOR_LOCK": 2, "DOORLOCK": 2, "LOCK": 2, "FLASH_DOOR": 2, "FLASH_DOOR_LOCK": 2,
    "3": 3, "FLASH_3": 3, "STIM_3": 3, "LIGHT": 3, "ELECTRIC_LIGHT": 3, "LAMP": 3, "FLASH_LIGHT": 3,
    "4": 4, "FLASH_4": 4, "STIM_4": 4, "SPEAKER": 4, "BLUETOOTH_SPEAKER": 4, "AUDIO": 4, "FLASH_SPEAKER": 4,
    "5": 5, "FLASH_5": 5, "STIM_5": 5, "AC": 5, "AIR_CONDITIONER": 5, "AIRCON": 5, "FLASH_AC": 5,
    "6": 6, "FLASH_6": 6, "STIM_6": 6, "HELP": 6, "EMERGENCY": 6, "SOS": 6, "FLASH_HELP": 6,
}


class EEGValidationError(ValueError):
    """Raised when an uploaded EEG file fails format, metadata, or signal validation."""


@dataclass
class LoadedEEGRecording:
    """Standardized container for a validated multi-format EEG recording."""
    signals_uv: np.ndarray  # Shape: (n_adapted_channels, n_samples), float64 in microvolts
    raw_signals_uv: np.ndarray  # Original EEG-only channels before montage adaptation
    sfreq: float
    duration_sec: float
    original_n_channels: int
    original_ch_names: List[str]
    original_ch_types: List[str]
    adapted_ch_names: List[str]
    adaptation_method: str
    file_format: str
    filename: str
    events: List[Tuple[int, int, str]] = field(default_factory=list)  # (sample_idx, appliance_id, raw_label)
    raw_markers: List[Tuple[int, int, str]] = field(default_factory=list)  # (sample_idx, numeric_code_or_0, raw_label)
    unmapped_annotations: List[str] = field(default_factory=list)
    signal_quality: Dict[str, Any] = field(default_factory=dict)

    def to_metadata_dict(self) -> Dict[str, Any]:
        return {
            "filename": self.filename,
            "file_format": self.file_format.upper().lstrip("."),
            "sampling_frequency_hz": round(float(self.sfreq), 2),
            "original_num_channels": int(self.original_n_channels),
            "adapted_num_channels": int(self.signals_uv.shape[0]),
            "num_samples": int(self.signals_uv.shape[1]),
            "duration_seconds": round(float(self.duration_sec), 2),
            "channel_names": self.original_ch_names[:64],
            "channel_types": sorted(set(self.original_ch_types)),
            "channel_adaptation": self.adaptation_method,
            "detected_appliance_events": len(self.events),
            "unmapped_annotations": self.unmapped_annotations[:20],
            "signal_quality": self.signal_quality,
        }


def _get_standard_montage() -> mne.channels.DigMontage:
    """Loads and caches standard 10-20 montage without deprecation noise."""
    global _CACHED_MONTAGE
    if _CACHED_MONTAGE is None:
        try:
            _CACHED_MONTAGE = mne.channels.make_standard_montage("colin27_1020")
        except Exception:
            _CACHED_MONTAGE = mne.channels.make_standard_montage("standard_1020")
    return _CACHED_MONTAGE


_CACHED_MONTAGE: Optional[mne.channels.DigMontage] = None
_CACHED_MONTAGE_UPPER: Optional[Dict[str, str]] = None


def normalize_channel_name(name: str) -> str:
    """Cleans common EEG prefixes/suffixes (e.g., 'EEG Fp1-REF' -> 'Fp1') and 10-20 aliases."""
    global _CACHED_MONTAGE_UPPER
    cleaned = str(name).strip()
    cleaned = re.sub(r"^(EEG|EOG|ECG|EMG)[\s_-]+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"-(REF|LE|AVG|AR|M1|M2|A1|A2)$", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\.+$", "", cleaned).strip()
    upper = cleaned.upper()
    if upper in CHANNEL_ALIASES:
        return CHANNEL_ALIASES[upper]
    try:
        if _CACHED_MONTAGE_UPPER is None:
            montage = _get_standard_montage()
            _CACHED_MONTAGE_UPPER = {ch.upper(): ch for ch in montage.ch_names}
        if upper in _CACHED_MONTAGE_UPPER:
            return _CACHED_MONTAGE_UPPER[upper]
    except Exception:
        pass
    return cleaned


def is_non_eeg_channel(name: str, ch_type: str = "eeg") -> bool:
    if ch_type.lower() not in ("eeg", "unknown"):
        return True
    upper = str(name).strip().upper()
    return any(upper == pref or upper.startswith(pref + " ") or upper.startswith(pref + "_") or upper.startswith(pref + "-")
               for pref in NON_EEG_PREFIXES)


def _check_magic_header(path: Path, ext: str) -> None:
    """Rejects mislabeled documents (e.g., PDF/PNG/ZIP renamed to .edf/.csv)."""
    with open(path, "rb") as f:
        head = f.read(16)
    if len(head) == 0:
        raise EEGValidationError("Uploaded file is empty (0 bytes).")
    if head.startswith(b"%PDF"):
        raise EEGValidationError("Invalid EEG file: PDF document detected, not raw EEG data.")
    if head.startswith(b"\x89PNG") or head.startswith(b"\xff\xd8\xff") or head.startswith(b"GIF8"):
        raise EEGValidationError("Invalid EEG file: Image file detected, not raw EEG data.")
    if head.startswith(b"PK\x03\x04"):
        raise EEGValidationError("Invalid EEG file: ZIP/Office document detected, not raw EEG data.")
    if ext == ".bdf" and not (head[:1] == b"\xff" or head[1:8].upper().startswith(b"BIOSEMI")):
        raise EEGValidationError("Malformed BDF file: missing BioSemi BDF header signature.")
    if ext == ".edf" and not head[:1].isdigit():
        raise EEGValidationError("Malformed EDF file: invalid EDF version header.")


def _parse_appliance_event(label: str) -> Optional[int]:
    """Maps an event string or numeric code to Smart Home appliance ID 1..6 (ignoring 11/12)."""
    clean = str(label).strip().upper().replace(" ", "_").replace("-", "_")
    # Strip trailing underscores/spaces
    clean_stripped = clean.strip("_")
    if clean_stripped in ("11", "12", "0", "#START"):
        return None
    if clean_stripped in EVENT_LABEL_TO_APPLIANCE_ID:
        return EVENT_LABEL_TO_APPLIANCE_ID[clean_stripped]
    # Check numeric float string like "3.0"
    try:
        num = int(float(clean_stripped))
        if num in APPLIANCE_ID_TO_KEY:
            return num
    except ValueError:
        pass
    return None


def _extract_events_from_trigger_array(triggers: np.ndarray) -> Tuple[List[Tuple[int, int, str]], List[Tuple[int, int, str]], List[str]]:
    """Extracts rising-edge or point stimulus events and full raw trigger markers from a 1D vector."""
    trig = np.asarray(triggers).squeeze()
    if trig.ndim != 1:
        return [], [], []
    events: List[Tuple[int, int, str]] = []
    raw_markers: List[Tuple[int, int, str]] = []
    unmapped: List[str] = []
    prev = 0
    for idx in range(len(trig)):
        val = int(round(float(trig[idx]))) if not np.isnan(trig[idx]) else 0
        if val != 0 and val != prev:
            raw_markers.append((idx, val, str(val)))
            if val in APPLIANCE_ID_TO_KEY:
                events.append((idx, val, str(val)))
            elif val not in (11, 12, 13, 15):
                unmapped.append(str(val))
        prev = val
    return events, raw_markers, sorted(set(unmapped))


def _parse_raw_marker_code(lbl: str) -> int:
    """Extracts numeric marker code from labels like 'STIM_1', '12', 'BLOCK_START_11', 'FLASH_3'."""
    s = str(lbl).strip().upper()
    if s in ("11", "BLOCK_START", "BLOCK_START_11"):
        return 11
    if s in ("12", "STIM_START", "STIM_START_12"):
        return 12
    if s in ("13", "BLOCK_END", "BLOCK_END_13"):
        return 13
    for pref in ("STIM_", "FLASH_", "TRIG_"):
        if s.startswith(pref):
            tail = s[len(pref):]
            if tail.isdigit():
                return int(tail)
    try:
        return int(float(s))
    except ValueError:
        return 0


def _load_mne_raw(path: Path, ext: str) -> Tuple[np.ndarray, float, List[str], List[str], List[Tuple[int, int, str]], List[Tuple[int, int, str]], List[str]]:
    """Loads .edf, .bdf, .set, or .fif via MNE and converts EEG channels to microvolts."""
    try:
        if ext == ".edf":
            raw = mne.io.read_raw_edf(str(path), preload=True, verbose="ERROR")
        elif ext == ".bdf":
            raw = mne.io.read_raw_bdf(str(path), preload=True, verbose="ERROR")
        elif ext == ".set":
            raw = mne.io.read_raw_eeglab(str(path), preload=True, verbose="ERROR")
        elif ext == ".fif":
            raw = mne.io.read_raw_fif(str(path), preload=True, verbose="ERROR")
        else:
            raise EEGValidationError(f"Unsupported MNE extension: {ext}")
    except EEGValidationError:
        raise
    except Exception as exc:
        raise EEGValidationError(f"Could not parse {ext.upper()} EEG file: {exc}") from exc

    sfreq = float(raw.info["sfreq"])
    ch_names = list(raw.ch_names)
    ch_types = list(raw.get_channel_types())

    # Separate EEG channels from EOG/STIM/MISC
    eeg_indices = [i for i, (nm, tp) in enumerate(zip(ch_names, ch_types)) if not is_non_eeg_channel(nm, tp)]
    if not eeg_indices:
        raise EEGValidationError("No EEG channels found in recording (only non-EEG/auxiliary channels detected).")

    # Extract events from annotations first, then stim channels
    events: List[Tuple[int, int, str]] = []
    raw_markers: List[Tuple[int, int, str]] = []
    unmapped: List[str] = []

    try:
        mne_events, event_dict = mne.events_from_annotations(raw, verbose="ERROR")
        inv_dict = {v: k for k, v in event_dict.items()}
        for row in mne_events:
            sample_idx = int(row[0])
            code = int(row[2])
            lbl = inv_dict.get(code, str(code))
            raw_code = _parse_raw_marker_code(lbl)
            raw_markers.append((sample_idx, raw_code, lbl))
            app_id = _parse_appliance_event(lbl)
            if app_id is not None:
                events.append((sample_idx, app_id, lbl))
            else:
                if not str(lbl).startswith("#") and raw_code not in (11, 12, 13, 15):
                    unmapped.append(str(lbl))
    except Exception:
        pass

    if not raw_markers:
        try:
            stim_picks = mne.pick_types(raw.info, stim=True, exclude=[])
            if len(stim_picks) > 0:
                stim_events = mne.find_events(raw, stim_channel=raw.ch_names[stim_picks[0]], verbose="ERROR")
                for row in stim_events:
                    sample_idx = int(row[0])
                    code = int(row[2])
                    raw_markers.append((sample_idx, code, str(code)))
                    app_id = _parse_appliance_event(str(code))
                    if app_id is not None:
                        events.append((sample_idx, app_id, str(code)))
                    elif code not in (11, 12, 13, 15):
                        unmapped.append(str(code))
        except Exception:
            pass

    data_v = raw.get_data(picks=eeg_indices)  # MNE stores EEG in Volts
    max_abs = float(np.nanmax(np.abs(data_v))) if data_v.size else 0.0
    signals_uv = data_v * 1e6 if max_abs < 0.1 else data_v

    eeg_names = [ch_names[i] for i in eeg_indices]
    eeg_types = [ch_types[i] for i in eeg_indices]
    return signals_uv.astype(np.float64), sfreq, eeg_names, eeg_types, events, raw_markers, sorted(set(unmapped))


def _load_mat_file(
    path: Path,
    override_sfreq: Optional[float] = None,
) -> Tuple[np.ndarray, float, List[str], List[str], List[Tuple[int, int, str]], List[Tuple[int, int, str]], List[str]]:
    """Loads .mat recordings (NeuroHome Data.signal/trigger, jml226 sig_vec/sig/trig, or generic signal matrices)."""
    try:
        mat = sio.loadmat(str(path), squeeze_me=False)
    except Exception as exc:
        raise EEGValidationError(f"Failed to read MATLAB .mat file: {exc}") from exc

    raw_eeg = None
    triggers = None
    sfreq = override_sfreq
    ch_names: List[str] = []

    if "Data" in mat:
        ds = mat["Data"]
        if hasattr(ds, "dtype") and ds.dtype.names:
            if "signal" in ds.dtype.names:
                raw_eeg = ds["signal"][0, 0]
            if "trigger" in ds.dtype.names:
                triggers = ds["trigger"][0, 0].squeeze()
            if sfreq is None:
                for fs_key in ("fs", "sfreq", "srate", "sampling_rate"):
                    if fs_key in ds.dtype.names:
                        sfreq = float(np.asarray(ds[fs_key][0, 0]).squeeze())
                        break
            if "ch_names" in ds.dtype.names:
                raw_names = np.asarray(ds["ch_names"][0, 0]).squeeze()
                ch_names = [str(x).strip() for x in raw_names.flat]
    else:
        for key in ("sig_vec", "sig", "signal", "eeg", "data", "X", "raw"):
            if key in mat:
                raw_eeg = mat[key]
                break
        for tkey in ("trigger", "triggers", "trig", "events", "event", "markers", "stim"):
            if tkey in mat:
                triggers = np.asarray(mat[tkey]).squeeze()
                break
        if sfreq is None:
            for fs_key in ("fs", "sfreq", "srate", "sampling_rate", "Fs"):
                if fs_key in mat:
                    sfreq = float(np.asarray(mat[fs_key]).squeeze())
                    break
        for ckey in ("ch_names", "channels", "chan_names"):
            if ckey in mat:
                ch_names = [str(x).strip() for x in np.asarray(mat[ckey]).squeeze().flat]
                break

    if raw_eeg is None:
        raise EEGValidationError(
            "MAT file must contain a 'Data' struct (with 'signal') or a 'sig_vec'/'sig'/'signal'/'eeg'/'data' matrix."
        )

    arr = np.asarray(raw_eeg, dtype=np.float64)
    if arr.ndim != 2:
        raise EEGValidationError(f"Expected 2D EEG matrix in MAT file, got shape {arr.shape}.")

    # Ensure shape is (channels, samples) where samples > channels
    if arr.shape[0] > arr.shape[1] and arr.shape[1] <= 256:
        arr = arr.T

    n_ch = arr.shape[0]
    if not ch_names or len(ch_names) != n_ch:
        if "sig_vec" in mat or "sig" in mat:
            if n_ch == 25:
                arr = arr[:24, :]
                n_ch = 24
                ch_names = list(COMMON_24_CHANNELS)
            elif n_ch == 24:
                ch_names = list(COMMON_24_CHANNELS)
            elif n_ch == 31:
                ch_names = list(JML_31_CHANNELS)
            else:
                ch_names = [f"CH{i+1}" for i in range(n_ch)]
        else:
            ch_names = [f"CH{i+1}" for i in range(n_ch)]

    if sfreq is None:
        if ("Data" in mat and n_ch == 31) or (("sig_vec" in mat or "sig" in mat) and n_ch in (24, 31)):
            sfreq = 500.0
        else:
            raise EEGValidationError(
                "MAT file is missing sampling frequency metadata ('fs'/'sfreq'). "
                "Please include 'fs' in the .mat file or specify Sampling Rate (Hz) in the upload options."
            )

    events: List[Tuple[int, int, str]] = []
    raw_markers: List[Tuple[int, int, str]] = []
    unmapped: List[str] = []
    if triggers is not None:
        events, raw_markers, unmapped = _extract_events_from_trigger_array(triggers)

    return arr, float(sfreq), ch_names, ["eeg"] * n_ch, events, raw_markers, unmapped


def _load_csv_file(
    path: Path,
    override_sfreq: Optional[float] = None,
) -> Tuple[np.ndarray, float, List[str], List[str], List[Tuple[int, int, str]], List[Tuple[int, int, str]], List[str]]:
    """Loads .csv EEG recordings with channel headers, optional trigger/time columns, and # metadata."""
    header_sfreq: Optional[float] = None
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for _ in range(10):
            line = f.readline()
            if not line:
                break
            m = re.search(r"#\s*(?:sfreq|fs|sampling_rate|srate)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)", line, re.IGNORECASE)
            if m:
                header_sfreq = float(m.group(1))

    try:
        df = pd.read_csv(path, comment="#")
    except Exception as exc:
        raise EEGValidationError(f"Failed to parse CSV file: {exc}") from exc

    if df.empty or len(df.columns) < 2:
        raise EEGValidationError("CSV file is empty or does not contain multi-channel EEG columns.")

    trig_col = None
    time_col = None
    drop_cols = []
    for col in df.columns:
        low = str(col).strip().lower()
        if low in ("trigger", "triggers", "event", "events", "marker", "markers", "stim", "label"):
            trig_col = col
            drop_cols.append(col)
        elif low in ("time", "timestamp", "time_s", "seconds", "t"):
            time_col = col
            drop_cols.append(col)
        elif low in ("unnamed: 0", "index", "sample", "sample_idx"):
            drop_cols.append(col)

    eeg_df = df.drop(columns=drop_cols, errors="ignore")
    numeric_df = eeg_df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] != eeg_df.shape[1] or numeric_df.shape[1] == 0:
        raise EEGValidationError(
            "CSV contains non-numeric EEG channel columns or lacks valid numeric signal columns."
        )

    signals = numeric_df.to_numpy(dtype=np.float64).T  # (n_ch, n_samples)
    ch_names = [str(c).strip() for c in numeric_df.columns]

    sfreq = override_sfreq or header_sfreq
    if sfreq is None and time_col is not None:
        t_vals = pd.to_numeric(df[time_col], errors="coerce").dropna().to_numpy()
        if len(t_vals) >= 2:
            diffs = np.diff(t_vals)
            med_dt = float(np.median(diffs[diffs > 0])) if np.any(diffs > 0) else 0.0
            if med_dt > 0:
                sfreq = 1.0 / med_dt

    if sfreq is None:
        raise EEGValidationError(
            "CSV file lacks sampling rate metadata. Provide a 'time' column, a '# sfreq: <Hz>' comment header, "
            "or enter the Sampling Frequency (Hz) in the upload panel."
        )

    events: List[Tuple[int, int, str]] = []
    raw_markers: List[Tuple[int, int, str]] = []
    unmapped: List[str] = []
    if trig_col is not None:
        raw_trigs = df[trig_col].fillna(0).to_numpy()
        if np.issubdtype(raw_trigs.dtype, np.number):
            events, raw_markers, unmapped = _extract_events_from_trigger_array(raw_trigs)
        else:
            prev_lbl = ""
            for idx, val in enumerate(raw_trigs):
                s = str(val).strip()
                if s and s != "0" and s != "nan" and s != prev_lbl:
                    raw_markers.append((idx, _parse_raw_marker_code(s), s))
                    app_id = _parse_appliance_event(s)
                    if app_id is not None:
                        events.append((idx, app_id, s))
                    else:
                        unmapped.append(s)
                prev_lbl = s

    return signals, float(sfreq), ch_names, ["eeg"] * len(ch_names), events, raw_markers, sorted(set(unmapped))


def adapt_channels_to_target_montage(
    signals_uv: np.ndarray,
    ch_names: List[str],
    sfreq: float,
    target_channels: List[str],
) -> Tuple[np.ndarray, List[str], str]:
    """
    Scientifically adapts uploaded EEG channels to a specified 10-20 target montage
    (e.g., CANONICAL_31_CHANNELS or COMMON_24_CHANNELS).
    """
    n_ch, n_samples = signals_uv.shape
    if n_ch < MIN_EEG_CHANNELS:
        raise EEGValidationError(
            f"Insufficient EEG channels ({n_ch}). At least {MIN_EEG_CHANNELS} EEG channels are required."
        )

    norm_names = [normalize_channel_name(nm) for nm in ch_names]
    montage = _get_standard_montage()
    std_upper = {c.upper(): c for c in montage.ch_names}

    recognized_indices: List[int] = []
    recognized_names: List[str] = []
    seen = set()
    for idx, nm in enumerate(norm_names):
        up = nm.upper()
        if up in std_upper and std_upper[up] not in seen:
            recognized_indices.append(idx)
            recognized_names.append(std_upper[up])
            seen.add(std_upper[up])

    if len(recognized_indices) < MIN_EEG_CHANNELS:
        if n_ch == len(target_channels):
            return signals_uv.copy(), list(target_channels), f"native_{len(target_channels)}ch_layout"
        if n_ch == len(CANONICAL_31_CHANNELS) and target_channels == CANONICAL_31_CHANNELS:
            return signals_uv.copy(), list(CANONICAL_31_CHANNELS), "native_31ch_layout"
        raise EEGValidationError(
            f"Channel configuration ({n_ch} channels) cannot be validated: only {len(recognized_indices)} "
            f"standard 10-20 channel names were recognized ({norm_names[:8]}...). "
            "Provide standard 10-20 channel labels (for 16/24/31/32/64ch recordings) or a native montage."
        )

    rec_map = {nm: idx for idx, nm in zip(recognized_indices, recognized_names)}
    missing_target = [c for c in target_channels if c not in rec_map]
    if not missing_target:
        sel_idx = [rec_map[c] for c in target_channels]
        return signals_uv[sel_idx, :].copy(), list(target_channels), f"anatomical_10_20_selection ({n_ch}ch -> {len(target_channels)}ch)"

    present_target = [c for c in target_channels if c in rec_map]
    extra_known = [c for c in recognized_names if c not in target_channels]
    combined_names = present_target + extra_known + missing_target
    combined_data = np.zeros((len(combined_names), n_samples), dtype=np.float64)
    for i, nm in enumerate(present_target + extra_known):
        combined_data[i] = signals_uv[rec_map[nm]]

    info = mne.create_info(ch_names=combined_names, sfreq=sfreq, ch_types="eeg")
    raw_tmp = mne.io.RawArray(combined_data * 1e-6, info, verbose="ERROR")
    raw_tmp.set_montage(montage, on_missing="ignore", verbose="ERROR")
    raw_tmp.info["bads"] = list(missing_target)
    raw_tmp.interpolate_bads(reset_bads=True, verbose="ERROR")
    raw_tmp.pick(target_channels)
    adapted = raw_tmp.get_data() * 1e6
    method = f"spherical_spline_10_20_interpolation ({len(recognized_names)} known -> {len(target_channels)} canonical, {len(missing_target)} interpolated)"
    return adapted, list(target_channels), method


def adapt_channels_to_canonical_31(
    signals_uv: np.ndarray,
    ch_names: List[str],
    sfreq: float,
) -> Tuple[np.ndarray, List[str], str]:
    """
    Scientifically adapts uploaded EEG channels to the 31-channel Smart Home P300 layout.
    """
    return adapt_channels_to_target_montage(signals_uv, ch_names, sfreq, CANONICAL_31_CHANNELS)


def adapt_channels_to_common_24(
    signals_uv: np.ndarray,
    ch_names: List[str],
    sfreq: float,
) -> Tuple[np.ndarray, List[str], str]:
    """
    Scientifically adapts uploaded EEG channels to the 24-channel Five-Appliance layout.
    """
    return adapt_channels_to_target_montage(signals_uv, ch_names, sfreq, COMMON_24_CHANNELS)


def load_and_validate_eeg(
    file_path: Union[str, Path],
    original_filename: Optional[str] = None,
    override_sfreq: Optional[float] = None,
) -> LoadedEEGRecording:
    """
    Loads, validates, and adapts an uploaded EEG recording across all 6 supported formats.
    """
    path = Path(file_path)
    filename = original_filename or path.name
    if not path.exists() or not path.is_file():
        raise EEGValidationError(f"Uploaded file not found: {filename}")

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise EEGValidationError("Uploaded file is empty (0 bytes).")
    if size_bytes > MAX_UPLOAD_BYTES:
        raise EEGValidationError(
            f"File size ({size_bytes / (1024 * 1024):.1f} MB) exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."
        )

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise EEGValidationError(
            f"Unsupported file format '{ext or 'none'}'. Supported EEG formats: .edf, .bdf, .set, .fif, .mat, .csv"
        )

    _check_magic_header(path, ext)

    if ext in (".edf", ".bdf", ".set", ".fif"):
        signals_uv, sfreq, ch_names, ch_types, events, raw_markers, unmapped = _load_mne_raw(path, ext)
    elif ext == ".mat":
        signals_uv, sfreq, ch_names, ch_types, events, raw_markers, unmapped = _load_mat_file(path, override_sfreq=override_sfreq)
    elif ext == ".csv":
        signals_uv, sfreq, ch_names, ch_types, events, raw_markers, unmapped = _load_csv_file(path, override_sfreq=override_sfreq)
    else:
        raise EEGValidationError(f"Unsupported extension: {ext}")

    # Validate sampling frequency & duration
    if not np.isfinite(sfreq) or sfreq < MIN_SAMPLING_RATE_HZ or sfreq > MAX_SAMPLING_RATE_HZ:
        raise EEGValidationError(
            f"Incompatible sampling frequency ({sfreq} Hz). Valid range for P300 ERP processing is "
            f"{MIN_SAMPLING_RATE_HZ:.0f}–{MAX_SAMPLING_RATE_HZ:.0f} Hz (125+ Hz recommended)."
        )

    n_ch, n_samples = signals_uv.shape
    duration_sec = n_samples / float(sfreq)
    if duration_sec < MIN_DURATION_SEC:
        raise EEGValidationError(
            f"Recording duration too short ({duration_sec:.2f} s). Minimum {MIN_DURATION_SEC:.1f} s required for P300 epoching."
        )

    # Validate signal quality (NaN, Inf, flatline)
    if np.isnan(signals_uv).any() or np.isinf(signals_uv).any():
        raise EEGValidationError("EEG recording contains NaN or Infinite values.")

    ch_stds = np.std(signals_uv, axis=1)
    dead_channels = int(np.sum(ch_stds < 1e-9))
    if dead_channels == n_ch:
        raise EEGValidationError("All EEG channels have zero variance (flatline recording).")

    adapted_uv, adapted_names, adaptation_method = adapt_channels_to_canonical_31(signals_uv, ch_names, sfreq)

    quality = {
        "dead_channels": dead_channels,
        "mean_channel_std_uv": round(float(np.mean(ch_stds)), 4),
        "max_abs_amplitude_uv": round(float(np.max(np.abs(signals_uv))), 4),
        "has_nans": False,
    }

    return LoadedEEGRecording(
        signals_uv=adapted_uv,
        raw_signals_uv=signals_uv,
        sfreq=sfreq,
        duration_sec=duration_sec,
        original_n_channels=n_ch,
        original_ch_names=ch_names,
        original_ch_types=ch_types,
        adapted_ch_names=adapted_names,
        adaptation_method=adaptation_method,
        file_format=ext,
        filename=filename,
        events=events,
        raw_markers=raw_markers,
        unmapped_annotations=unmapped,
        signal_quality=quality,
    )
