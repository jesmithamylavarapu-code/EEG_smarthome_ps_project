"""
End-to-End Integration & Unit Tests for NeuroHome P300 EEG Upload,
Five-Appliance Classification, Multi-Format Loading, Anatomical Channel Adaptation,
Safety Confirmation Gate, and Regression Checks for Existing Modules.
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import mne
import numpy as np
import pandas as pd
import scipy.io as sio

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(ROOT_DIR / "imagined_speech") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "imagined_speech"))

from generate_sample_eeg import write_edf_plus
from hal_controller import hal
from p300_eeg_loader import (
    CANONICAL_31_CHANNELS,
    COMMON_24_CHANNELS,
    EEGValidationError,
    load_and_validate_eeg,
)
from p300_pipeline import predict_p300_recording
from imagined_speech.predict import predict_eeg as predict_speech_eeg
from signal_to_image.predict import predict_concept as predict_image_concept


def write_bdf_plus(
    path: Path,
    signals_uv: np.ndarray,
    sfreq: float,
    ch_names: list[str],
    events: list[tuple[int, str]],
) -> None:
    """Writes a 24-bit BioSemi BDF+ file with TAL annotations for testing .bdf ingestion."""
    signals = np.asarray(signals_uv, dtype=np.float64).copy()
    signals = signals - np.mean(signals, axis=1, keepdims=True)
    n_ch, n_samples = signals.shape
    rec_dur = 1.0
    spr = int(round(sfreq * rec_dur))
    n_records = int(np.ceil(n_samples / spr))
    pad_samples = n_records * spr - n_samples
    if pad_samples > 0:
        signals = np.pad(signals, ((0, 0), (0, pad_samples)), mode="constant")

    ann_per_rec: list[list[tuple[float, str]]] = [[] for _ in range(n_records)]
    for sample_idx, label in events:
        t_sec = float(sample_idx) / float(sfreq)
        rec_idx = min(n_records - 1, max(0, int(t_sec // rec_dur)))
        ann_per_rec[rec_idx].append((t_sec, str(label)))

    tal_blocks: list[bytes] = []
    max_tal_bytes = 63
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
    while max_tal_bytes % 3 != 0:
        max_tal_bytes += 1
    ann_spr = max_tal_bytes // 3

    total_ch = n_ch + 1
    header_bytes = 256 + 256 * total_ch

    def pad_ascii(s: str, length: int) -> bytes:
        return s.encode("ascii", "replace")[:length].ljust(length, b" ")

    hdr = bytearray()
    hdr += b"\xffBIOSEMI"
    hdr += pad_ascii("sub-01 X X BDF_Test", 80)
    hdr += pad_ascii("Startdate 01-JAN-2025 X Test", 80)
    hdr += pad_ascii("01.01.25", 8)
    hdr += pad_ascii("00.00.00", 8)
    hdr += pad_ascii(str(header_bytes), 8)
    hdr += pad_ascii("BDF+C", 44)
    hdr += pad_ascii(str(n_records), 8)
    hdr += pad_ascii("1", 8)
    hdr += pad_ascii(str(total_ch), 4)

    all_labels = list(ch_names) + ["BDF Annotations"]
    all_trans = ["Active Electrode"] * n_ch + [""]
    all_pdim = ["uV"] * n_ch + [""]
    pmins, pmaxs, dmins, dmaxs = [], [], [], []
    for c in range(n_ch):
        cmin, cmax = float(np.min(signals[c])), float(np.max(signals[c]))
        if abs(cmax - cmin) < 1e-6:
            cmin -= 1.0
            cmax += 1.0
        pmins.append(f"{cmin:.3f}"[:8])
        pmaxs.append(f"{cmax:.3f}"[:8])
        dmins.append("-8388608")
        dmaxs.append("8388607")
    pmins.append("-1"); pmaxs.append("1"); dmins.append("-8388608"); dmaxs.append("8388607")

    for arr, w in [
        (all_labels, 16), (all_trans, 80), (all_pdim, 8),
        (pmins, 8), (pmaxs, 8), (dmins, 8), (dmaxs, 8),
        (["HP:0.5Hz"] * n_ch + [""], 80),
        ([str(spr)] * n_ch + [str(ann_spr)], 8),
        ([""] * total_ch, 32),
    ]:
        for item in arr:
            hdr += pad_ascii(str(item), w)

    with open(path, "wb") as f:
        f.write(hdr)
        c_scales = []
        for c in range(n_ch):
            pmin = float(pmins[c]); pmax = float(pmaxs[c])
            c_scales.append((pmin, 16777215.0 / (pmax - pmin)))
        for r in range(n_records):
            s0, s1 = r * spr, (r + 1) * spr
            for c in range(n_ch):
                pmin, scale = c_scales[c]
                q = np.round((signals[c, s0:s1] - pmin) * scale - 8388608.0).clip(-8388608, 8388607).astype("<i4")
                raw_bytes = q.view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
                f.write(raw_bytes)
            f.write(tal_blocks[r].ljust(max_tal_bytes, b"\x00"))


class TestP300UploadPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.tmp_path = Path(cls.tmpdir.name)

        # Load Data/sample_subject.mat for multi-format oddball fixture conversions
        mat_path = ROOT_DIR / "Data" / "sample_subject.mat"
        mat = sio.loadmat(str(mat_path))
        cls.raw_sig = np.asarray(mat["Data"]["signal"][0, 0], dtype=np.float64)
        cls.raw_trig = np.asarray(mat["Data"]["trigger"][0, 0]).squeeze()
        flash_idx = np.where((cls.raw_trig >= 1) & (cls.raw_trig <= 6))[0]
        flash_map = {1: "FLASH_TV", 2: "FLASH_DOOR_LOCK", 3: "FLASH_LIGHT", 4: "FLASH_SPEAKER", 5: "FLASH_AC", 6: "FLASH_HELP"}
        cls.events = [(int(i), flash_map[int(cls.raw_trig[i])]) for i in flash_idx]
        cls.sfreq = 500.0

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    def _run_upload_pipeline(self, file_path: Path, model_name: str = "five_appliance", sampling_rate: float | None = None):
        loaded = load_and_validate_eeg(file_path, original_filename=file_path.name, override_sfreq=sampling_rate)
        return predict_p300_recording(loaded, model_name=model_name, confidence_threshold=0.70)

    def test_01_all_five_sample_edfs_five_appliance_model(self):
        expected = [
            ("sample_AC.edf", "ac", "AC", "AC selected"),
            ("sample_SPEAKER.edf", "speaker", "BLUETOOTH SPEAKER", "Bluetooth Speaker selected"),
            ("sample_DOOR_LOCK.edf", "door", "DOOR LOCK", "Door Lock selected"),
            ("sample_LIGHT.edf", "light", "ELECTRIC LIGHT", "Electric Light selected"),
            ("sample_TV.edf", "tv", "TELEVISION", "TV selected"),
        ]
        for fname, exp_target, exp_cls, exp_tts in expected:
            fpath = ROOT_DIR / "sample_eeg" / fname
            self.assertTrue(fpath.exists(), f"Missing {fpath}")
            res = self._run_upload_pipeline(fpath, model_name="five_appliance")
            self.assertEqual(res["status"], "PREDICTED", fname)
            self.assertEqual(res["target"], exp_target, fname)
            self.assertEqual(res["predicted_class"], exp_cls, fname)
            self.assertEqual(res["voice_announcement"], exp_tts, fname)
            self.assertFalse(res["confidence_is_calibrated"])
            self.assertTrue(res["requires_confirmation"])

    def test_02_valid_bdf_format(self):
        bdf_path = self.tmp_path / "test_light.bdf"
        write_bdf_plus(bdf_path, self.raw_sig[:, :20000], self.sfreq, CANONICAL_31_CHANNELS, [e for e in self.events if e[0] < 19500])
        res = self._run_upload_pipeline(bdf_path, model_name="pyraconvtnet")
        self.assertEqual(res["status"], "PREDICTED")
        self.assertEqual(res["target"], "light")
        self.assertEqual(res["metadata"]["file_format"], "BDF")

    def test_03_valid_eeglab_set_format(self):
        set_path = self.tmp_path / "test_light.set"
        sub_sig = self.raw_sig[:, :20000].astype(np.float32)
        sub_ev = [e for e in self.events if e[0] < 19500]
        chanlocs = np.array([[(c,) for c in CANONICAL_31_CHANNELS]], dtype=[("labels", "O")])
        ev_arr = np.array([[(lbl, float(idx + 1), 1.0) for idx, lbl in sub_ev]], dtype=[("type", "O"), ("latency", "O"), ("duration", "O")])
        eeg_struct = {
            "setname": "neurohome_test",
            "nbchan": 31,
            "trials": 1,
            "pnts": sub_sig.shape[1],
            "srate": self.sfreq,
            "xmin": 0.0,
            "xmax": (sub_sig.shape[1] - 1) / self.sfreq,
            "data": sub_sig,
            "chanlocs": chanlocs,
            "event": ev_arr,
        }
        sio.savemat(str(set_path), {"EEG": eeg_struct})
        res = self._run_upload_pipeline(set_path, model_name="pyraconvtnet")
        self.assertEqual(res["status"], "PREDICTED")
        self.assertEqual(res["target"], "light")
        self.assertEqual(res["metadata"]["file_format"], "SET")

    def test_04_valid_fif_format(self):
        fif_path = self.tmp_path / "test_light_raw.fif"
        sub_sig = self.raw_sig[:, :20000] * 1e-6
        info = mne.create_info(CANONICAL_31_CHANNELS, self.sfreq, ch_types="eeg")
        raw = mne.io.RawArray(sub_sig, info, verbose="ERROR")
        sub_ev = [e for e in self.events if e[0] < 19500]
        ann = mne.Annotations(
            onset=[idx / self.sfreq for idx, _ in sub_ev],
            duration=[0.0] * len(sub_ev),
            description=[lbl for _, lbl in sub_ev],
        )
        raw.set_annotations(ann, verbose="ERROR")
        raw.save(str(fif_path), overwrite=True, verbose="ERROR")
        res = self._run_upload_pipeline(fif_path, model_name="pyraconvtnet")
        self.assertEqual(res["status"], "PREDICTED")
        self.assertEqual(res["target"], "light")
        self.assertEqual(res["metadata"]["file_format"], "FIF")

    def test_05_valid_mat_formats(self):
        # Legacy Data/sample_subject.mat on oddball model
        res = self._run_upload_pipeline(ROOT_DIR / "Data" / "sample_subject.mat", model_name="pyraconvtnet")
        self.assertEqual(res["status"], "PREDICTED")
        self.assertEqual(res["target"], "light")
        self.assertEqual(res["metadata"]["file_format"], "MAT")

        # Raw jml226 sig_vec MAT file on five_appliance model
        door_mat = ROOT_DIR / "datasets" / "home_appliance_control" / "Doorlock" / "Dat_sub03" / "sub03_Testing3.mat"
        res_door = self._run_upload_pipeline(door_mat, model_name="five_appliance")
        self.assertEqual(res_door["status"], "PREDICTED")
        self.assertEqual(res_door["target"], "door")
        self.assertEqual(res_door["metadata"]["file_format"], "MAT")

    def test_06_valid_csv_format(self):
        csv_path = self.tmp_path / "test_light.csv"
        n_pts = 15000
        df = pd.DataFrame(self.raw_sig[:, :n_pts].T, columns=CANONICAL_31_CHANNELS)
        df.insert(0, "time", np.arange(n_pts) / self.sfreq)
        trig = np.zeros(n_pts, dtype=int)
        for idx, val in enumerate(self.raw_trig[:n_pts]):
            if 1 <= val <= 6:
                trig[idx] = int(val)
        df["trigger"] = trig
        df.to_csv(csv_path, index=False)

        res = self._run_upload_pipeline(csv_path, model_name="pyraconvtnet")
        self.assertEqual(res["status"], "PREDICTED")
        self.assertEqual(res["target"], "light")
        self.assertEqual(res["metadata"]["file_format"], "CSV")

    def test_07_channel_configurations_16_32_64(self):
        sub_sig = self.raw_sig[:, :15000]
        sub_ev = [e for e in self.events if e[0] < 14500]

        # 16-channel 10-20 recording -> spherical-spline adaptation
        ch16_names = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC1", "FC2", "C3", "Cz", "C4", "P3", "Pz", "P4", "T7"]
        idx16 = [CANONICAL_31_CHANNELS.index(c) for c in ch16_names]
        edf16 = self.tmp_path / "test_16ch.edf"
        write_edf_plus(edf16, sub_sig[idx16], self.sfreq, ch16_names, sub_ev)
        r16 = self._run_upload_pipeline(edf16, model_name="pyraconvtnet")
        self.assertEqual(r16["metadata"]["original_num_channels"], 16)
        self.assertIn("spherical_spline", r16["metadata"]["channel_adaptation"])

        # 32-channel recording -> anatomical selection
        ch32_names = CANONICAL_31_CHANNELS + ["Oz"]
        sig32 = np.vstack([sub_sig, sub_sig[18:19] * 0.8])
        edf32 = self.tmp_path / "test_32ch.edf"
        write_edf_plus(edf32, sig32, self.sfreq, ch32_names, sub_ev)
        r32 = self._run_upload_pipeline(edf32, model_name="pyraconvtnet")
        self.assertEqual(r32["metadata"]["original_num_channels"], 32)
        self.assertIn("anatomical_10_20_selection", r32["metadata"]["channel_adaptation"])

        # 64-channel shuffled montage -> anatomical selection
        montage = mne.channels.make_standard_montage("colin27_1020")
        extra_chs = [c for c in montage.ch_names if c not in CANONICAL_31_CHANNELS][:33]
        ch64_names = extra_chs + CANONICAL_31_CHANNELS
        sig64 = np.vstack([np.zeros((33, sub_sig.shape[1])), sub_sig])
        edf64 = self.tmp_path / "test_64ch.edf"
        write_edf_plus(edf64, sig64, self.sfreq, ch64_names, sub_ev)
        r64 = self._run_upload_pipeline(edf64, model_name="pyraconvtnet")
        self.assertEqual(r64["status"], "PREDICTED")
        self.assertEqual(r64["target"], "light")
        self.assertEqual(r64["metadata"]["original_num_channels"], 64)
        self.assertIn("anatomical_10_20_selection", r64["metadata"]["channel_adaptation"])

        # 5-channel invalid montage rejected
        edf5 = self.tmp_path / "test_5ch.edf"
        write_edf_plus(edf5, sub_sig[:5], self.sfreq, CANONICAL_31_CHANNELS[:5], sub_ev)
        with self.assertRaises(EEGValidationError):
            self._run_upload_pipeline(edf5)

    def test_08_invalid_empty_corrupted_and_bad_sfreq(self):
        bad_pdf = self.tmp_path / "report.pdf"
        bad_pdf.write_bytes(b"%PDF-1.4 fake pdf")
        with self.assertRaises(EEGValidationError):
            self._run_upload_pipeline(bad_pdf)

        spoof = self.tmp_path / "spoof.edf"
        spoof.write_bytes(b"%PDF-1.4 disguised")
        with self.assertRaises(EEGValidationError):
            self._run_upload_pipeline(spoof)

        empty = self.tmp_path / "empty.edf"
        empty.write_bytes(b"")
        with self.assertRaises(EEGValidationError):
            self._run_upload_pipeline(empty)

        corrupt = self.tmp_path / "corrupt.edf"
        corrupt.write_bytes(b"0       bad header bytes garbage")
        with self.assertRaises(EEGValidationError):
            self._run_upload_pipeline(corrupt)

        low_fs_csv = self.tmp_path / "low_fs.csv"
        df = pd.DataFrame(np.random.randn(200, 31), columns=CANONICAL_31_CHANNELS)
        df.insert(0, "time", np.arange(200) / 20.0)
        df.to_csv(low_fs_csv, index=False)
        with self.assertRaises(EEGValidationError):
            self._run_upload_pipeline(low_fs_csv)

    def test_09_paradigm_mismatch_physionet_and_untriggered_csv(self):
        phys_edf = ROOT_DIR / "Data" / "physionet_s01_rc01.edf"
        res = self._run_upload_pipeline(phys_edf, model_name="five_appliance")
        self.assertEqual(res["status"], "INCONCLUSIVE")
        self.assertTrue(res["is_inconclusive"])
        self.assertEqual(res["metadata"]["sampling_frequency_hz"], 2048.0)

        apple_csv = ROOT_DIR / "signal_to_image" / "data" / "sample_apple_eeg.csv"
        res2 = self._run_upload_pipeline(apple_csv, model_name="five_appliance", sampling_rate=128.0)
        self.assertEqual(res2["status"], "INCONCLUSIVE")

    def test_10_oddball_models_and_hal_confirmation(self):
        mat_path = ROOT_DIR / "Data" / "sample_subject.mat"
        for mname in ("pyraconvtnet", "eegtcnet", "xdawn"):
            r = self._run_upload_pipeline(mat_path, model_name=mname)
            self.assertEqual(r["target"], "light")

        # HAL confirmation executes in Simulation Mode cleanly
        hal_res = hal.execute_device_action("door", "UNLOCK", source="Test Confirm")
        self.assertTrue(hal_res["success"])
        self.assertTrue(hal_res["is_prototype"])

    def test_11_existing_modules_and_ui_regression(self):
        html = (ROOT_DIR / "imagined_speech" / "static" / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="p300MicBtn"', html)
        self.assertIn('id="p300UploadEegBtn"', html)
        self.assertIn('id="p300EegFileInput"', html)
        self.assertIn('value="five_appliance"', html)
        self.assertIn('id="tile_help"', html)
        self.assertIn("Run P300 Oddball ERP Trial", html)

        # Imagined Speech module
        speech_csv = sorted((ROOT_DIR / "imagined_speech").glob("**/*.npz"))
        self.assertTrue(len(speech_csv) > 0)
        d = np.load(ROOT_DIR / "imagined_speech" / "data" / "eegis_split_8class.npz", allow_pickle=True)
        sp_res = predict_speech_eeg(d["X_test"][0])
        self.assertIn("word", sp_res)

        # Signal-to-Image module
        img_res = predict_image_concept(ROOT_DIR / "signal_to_image" / "data" / "sample_cat_eeg.csv")
        self.assertIn("predicted_concept", img_res)


if __name__ == "__main__":
    unittest.main(verbosity=2)
