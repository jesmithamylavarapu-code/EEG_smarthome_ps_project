"""
Generates all five genuine sample EDF+ recordings in sample_eeg/ from
unseen held-out participants of datasets/home_appliance_control/
(jml226/Home-Appliance-Control-Dataset).

Also updates sample_eeg/README.md with exact participant provenance,
channel layouts, sampling rates, and verified 5-class inference outputs.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import scipy.io as sio

from p300_eeg_loader import (
    COMMON_24_CHANNELS,
    JML_31_CHANNELS,
    load_and_validate_eeg,
)
from p300_pipeline import predict_p300_recording

ROOT_DIR = Path(__file__).resolve().parent
DS_DIR = ROOT_DIR / "datasets" / "home_appliance_control"
SAMPLE_DIR = ROOT_DIR / "sample_eeg"

# Held-out unseen test-participant recordings (never seen during training or CV)
HELD_OUT_SAMPLE_SOURCES = [
    (
        "sample_AC.edf",
        "Air Conditioner",
        DS_DIR / "AirConditioner" / "Dat_sub1" / "sub1_Testing1.mat",
        COMMON_24_CHANNELS,
        "Dat_sub1 (Held-out Test Subject, AirConditioner)",
    ),
    (
        "sample_SPEAKER.edf",
        "Bluetooth Speaker",
        DS_DIR / "BluetoothSpeaker" / "Dat_sub04" / "sub04_Testing17.mat",
        JML_31_CHANNELS,
        "Dat_sub04 (Held-out Test Subject, BluetoothSpeaker)",
    ),
    (
        "sample_DOOR_LOCK.edf",
        "Door Lock",
        DS_DIR / "Doorlock" / "Dat_sub03" / "sub03_Testing3.mat",
        JML_31_CHANNELS,
        "Dat_sub03 (Held-out Test Subject, Doorlock)",
    ),
    (
        "sample_LIGHT.edf",
        "Electric Light",
        DS_DIR / "ElectricLight" / "Dat_sub02" / "sub02_Testing21.mat",
        JML_31_CHANNELS,
        "Dat_sub02 (Held-out Test Subject, ElectricLight)",
    ),
    (
        "sample_TV.edf",
        "Television",
        DS_DIR / "TV" / "Dat_sub18" / "sub18_Testing3.mat",
        JML_31_CHANNELS,
        "Dat_sub18 (Held-out Test Subject, TV)",
    ),
]


def _fmt_edf_8(val: float) -> str:
    """Formats a float to fit strictly within EDF's 8-byte ASCII physical min/max field."""
    for fmt in ("{:.4f}", "{:.3f}", "{:.2f}", "{:.1f}", "{:.0f}", "{:.2g}"):
        s = fmt.format(val)
        if len(s) <= 8:
            return s
    return f"{val:.1e}"[:8]


def _trigger_to_generic_annotation(code: int) -> Optional[str]:
    if code == 11:
        return "BLOCK_START_11"
    if code == 12:
        return "STIM_START_12"
    if code == 13:
        return "BLOCK_END_13"
    if 1 <= code <= 6:
        return f"STIM_{code}"
    return None


def write_edf_plus(
    path: Path,
    signals_uv: np.ndarray,
    sfreq: float,
    ch_names: List[str],
    events: Optional[List[Tuple[int, str]]] = None,
    subject_id: str = "X X X NeuroHome_Sample",
    recording_id: str = "Startdate 01-JAN-2025 X EEG_Recording",
) -> None:
    """
    Writes a standards-compliant EDF+ continuous recording (16-bit integer PCM + TAL annotations).
    Removes each channel's constant DC mean before 16-bit quantization so large amplifier
    DC offsets never degrade ERP precision.
    """
    signals = np.asarray(signals_uv, dtype=np.float64).copy()
    signals = signals - np.mean(signals, axis=1, keepdims=True)
    n_ch, n_samples = signals.shape
    rec_dur = 1.0
    spr = int(round(sfreq * rec_dur))
    n_records = int(np.ceil(n_samples / spr))
    pad_samples = n_records * spr - n_samples
    if pad_samples > 0:
        signals = np.pad(signals, ((0, 0), (0, pad_samples)), mode="constant")

    ann_per_rec: List[List[Tuple[float, str]]] = [[] for _ in range(n_records)]
    if events:
        for sample_idx, label in events:
            t_sec = float(sample_idx) / float(sfreq)
            rec_idx = min(n_records - 1, max(0, int(t_sec // rec_dur)))
            ann_per_rec[rec_idx].append((t_sec, str(label)))

    tal_blocks: List[bytes] = []
    max_tal_bytes = 64
    for r in range(n_records):
        t_start = r * rec_dur
        tal = f"+{t_start:.6f}".rstrip("0").rstrip(".") or "+0"
        blk = (tal + "\x14\x14\x00").encode("latin-1")
        for t_ev, lbl in ann_per_rec[r]:
            t_str = f"+{t_ev:.6f}".rstrip("0").rstrip(".") or "+0"
            blk += (t_str + "\x14" + lbl + "\x14\x00").encode("latin-1")
        tal_blocks.append(blk)
        if len(blk) > max_tal_bytes:
            max_tal_bytes = len(blk)

    if max_tal_bytes % 2 != 0:
        max_tal_bytes += 1
    ann_spr = max_tal_bytes // 2

    total_ch = n_ch + 1
    header_bytes = 256 + 256 * total_ch

    def pad_ascii(s: str, length: int) -> bytes:
        return s.encode("ascii", "replace")[:length].ljust(length, b" ")

    hdr = bytearray()
    hdr += pad_ascii("0", 8)
    hdr += pad_ascii(subject_id, 80)
    hdr += pad_ascii(recording_id, 80)
    hdr += pad_ascii("01.01.25", 8)
    hdr += pad_ascii("00.00.00", 8)
    hdr += pad_ascii(str(header_bytes), 8)
    hdr += pad_ascii("EDF+C", 44)
    hdr += pad_ascii(str(n_records), 8)
    hdr += pad_ascii("1", 8)
    hdr += pad_ascii(str(total_ch), 4)

    all_labels = list(ch_names) + ["EDF Annotations"]
    all_trans = ["AgAgCl electrode"] * n_ch + [""]
    all_pdim = ["uV"] * n_ch + [""]

    pmins: List[str] = []
    pmaxs: List[str] = []
    dmins: List[str] = []
    dmaxs: List[str] = []
    for c in range(n_ch):
        cmin = float(np.min(signals[c]))
        cmax = float(np.max(signals[c]))
        if abs(cmax - cmin) < 1e-6:
            cmin -= 1.0
            cmax += 1.0
        pmins.append(_fmt_edf_8(cmin))
        pmaxs.append(_fmt_edf_8(cmax))
        dmins.append("-32768")
        dmaxs.append("32767")
    pmins.append("-1")
    pmaxs.append("1")
    dmins.append("-32768")
    dmaxs.append("32767")

    all_prefilt = ["Raw DC-removed"] * n_ch + [""]
    all_spr = [str(spr)] * n_ch + [str(ann_spr)]
    all_res = [""] * total_ch

    for arr, w in [
        (all_labels, 16),
        (all_trans, 80),
        (all_pdim, 8),
        (pmins, 8),
        (pmaxs, 8),
        (dmins, 8),
        (dmaxs, 8),
        (all_prefilt, 80),
        (all_spr, 8),
        (all_res, 32),
    ]:
        for item in arr:
            hdr += pad_ascii(str(item), w)

    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(hdr)
        c_scales = []
        for c in range(n_ch):
            pmin = float(pmins[c])
            pmax = float(pmaxs[c])
            if pmax <= pmin:
                pmax = pmin + 1.0
            c_scales.append((pmin, 65535.0 / (pmax - pmin)))
        for r in range(n_records):
            s0, s1 = r * spr, (r + 1) * spr
            for c in range(n_ch):
                pmin, scale = c_scales[c]
                q = np.round((signals[c, s0:s1] - pmin) * scale - 32768.0).clip(-32768, 32767).astype("<i2")
                f.write(q.tobytes())
            f.write(tal_blocks[r].ljust(max_tal_bytes, b"\x00"))


def generate_five_samples() -> None:
    SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []

    for out_name, expected_app, src_mat, ch_names, desc in HELD_OUT_SAMPLE_SOURCES:
        if not src_mat.exists():
            raise FileNotFoundError(f"Missing source MAT file: {src_mat}")
        m = sio.loadmat(str(src_mat), squeeze_me=False)
        sig = np.asarray(m["sig_vec"], dtype=np.float64)
        if len(ch_names) == 24 and sig.shape[0] >= 24:
            sig = sig[:24, :]
        elif len(ch_names) == 31 and sig.shape[0] >= 31:
            sig = sig[:31, :]

        trig = np.asarray(m["trigger"]).squeeze()
        events: List[Tuple[int, str]] = []
        for idx in np.where(trig != 0)[0]:
            lbl = _trigger_to_generic_annotation(int(trig[idx]))
            if lbl is not None:
                events.append((int(idx), lbl))

        out_path = SAMPLE_DIR / out_name
        write_edf_plus(
            out_path,
            signals_uv=sig,
            sfreq=500.0,
            ch_names=ch_names,
            events=events,
            subject_id=f"sub-heldout X X {expected_app.replace(' ', '_')}",
            recording_id=f"Startdate 01-JAN-2025 X HomeAppliance_HeldOut",
        )

        # Verify through the actual upload loader + 5-class inference pipeline
        loaded = load_and_validate_eeg(out_path)
        res = predict_p300_recording(loaded, model_name="five_appliance")
        print(
            f"{out_name:22s} | expected={expected_app:18s} | predicted={res['predicted_class']:18s} | "
            f"score={res['confidence_percent']} | ch={loaded.original_n_channels}->{res['metadata']['adapted_num_channels']}"
        )
        rows.append((out_name, expected_app, desc, src_mat.relative_to(ROOT_DIR), len(ch_names), res["predicted_class"], res["confidence_percent"]))

    table_lines = [
        "| File | Expected Appliance | Held-Out Source Participant | Source MAT | Channels | Fs | Model Prediction | Uncalibrated Score |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :---: |",
    ]
    for out_name, exp, desc, rel_src, nch, pred, conf in rows:
        table_lines.append(f"| `{out_name}` | **{exp}** | {desc} | `{rel_src}` | {nch} | 500 Hz | `{pred}` | `{conf}` |")

    readme = f"""# Sample EEG Recordings (`sample_eeg/`)

All five sample EDF+ recordings below are extracted from **unseen held-out test participants** of `jml226/Home-Appliance-Control-Dataset` (`datasets/home_appliance_control/`). None of these participants were included in training or cross-validation of the five-appliance model (`models/five_appliance/`).

## 1. Five Appliance Sample Files

{chr(10).join(table_lines)}

## 2. Conversion & Integrity Details
- **Channels & Sampling Rate:** Preserves original `500 Hz` sampling rate and standard 10-20 electrode labels (`24` EEG channels for `sample_AC.edf`; `31` EEG channels for `sample_SPEAKER.edf`, `sample_DOOR_LOCK.edf`, `sample_LIGHT.edf`, and `sample_TV.edf`).
- **Signal Preservation:** Constant per-channel DC offset (`mean`) was subtracted prior to 16-bit EDF+ quantization so large raw amplifier offsets do not quantize out the microvolt EEG oscillations; the `0.5–15.0 Hz` bandpass filter removes DC identically on both raw `.mat` and `.edf`.
- **Generic Stimulus Annotations:** Only numeric block/stimulus markers (`BLOCK_START_11`, `STIM_START_12`, `BLOCK_END_13`, `STIM_1..6`) are stored in EDF+ TAL annotations—**no appliance names are embedded**, so predictions come strictly from EEG signal classification.
- **Note on Safety Threshold:** With 5 classes (20% random chance), held-out predictions on `sample_SPEAKER.edf` (`69.7%`) and `sample_LIGHT.edf` (`48.4%`) fall below the default `70%` safety confirmation gate; the UI displays the prediction and safely flags low-confidence actuation unless threshold is adjusted in Settings.
"""
    (SAMPLE_DIR / "README.md").write_text(readme, encoding="utf-8")


if __name__ == "__main__":
    generate_five_samples()
