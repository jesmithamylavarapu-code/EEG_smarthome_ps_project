"""
Automated Test Suite for the Imagined-Speech EEG Module.

Verifies all 10 essential criteria:
  1. Valid EEG input (CSV file and NumPy array)
  2. Correct channel count validation (14 channels)
  3. Incorrect channel count rejection
  4. Missing / NaN / Infinite value detection
  5. Incorrect temporal shape rejection
  6. Model loading and checkpoint integrity
  7. Successful end-to-end inference
  8. Confidence score output bounds (0.0 to 1.0)
  9. Low-confidence prediction fallback ("UNCERTAIN")
  10. Coverage of all supported word classes
"""

import sys
import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch

# Ensure module path is accessible
MODULE_DIR = Path(__file__).resolve().parent.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import (
    CHANNELS,
    NUM_CHANNELS,
    EXPECTED_SAMPLES,
    COMMUNICATION_CLASSES,
    ALL_CLASSES_WITH_REST,
    UNCERTAIN_LABEL
)
from preprocessing import validate_eeg_input, preprocess_eeg, load_raw_eeg
from model import EEGNet, DeepEEGNet, build_model, save_checkpoint, load_checkpoint
from predict import predict_eeg, get_inference_model


class TestImaginedSpeechModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        """Create a temporary mock trained model checkpoint for testing."""
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.test_model_path = Path(cls.temp_dir.name) / "test_model.pt"

        # Initialize mock model with 8 communication classes
        model = DeepEEGNet(num_classes=8, channels=NUM_CHANNELS, samples=EXPECTED_SAMPLES)
        save_checkpoint(
            path=cls.test_model_path,
            model=model,
            model_name="DeepEEGNet",
            class_map=COMMUNICATION_CLASSES,
            extra_metadata={"test_mode": True}
        )

        # Generate a valid synthetic 14-channel 128-sample EEG signal
        t = np.linspace(0, 1.0, EXPECTED_SAMPLES)
        cls.valid_numpy_eeg = np.zeros((NUM_CHANNELS, EXPECTED_SAMPLES), dtype=np.float32)
        for i in range(NUM_CHANNELS):
            # Alpha + Beta simulated rhythmic oscillation with DC offset around 4200
            cls.valid_numpy_eeg[i] = 4200.0 + 15.0 * np.sin(2 * np.pi * 10 * t + i) + 5.0 * np.cos(2 * np.pi * 20 * t)

        # Create valid temporary CSV file
        df = pd.DataFrame(cls.valid_numpy_eeg.T, columns=CHANNELS)
        cls.valid_csv_path = Path(cls.temp_dir.name) / "valid_sample.csv"
        df.to_csv(cls.valid_csv_path, index=False)

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    # 1. Valid EEG input
    def test_01_valid_eeg_input(self):
        """Test validation passes for valid NumPy array and CSV file."""
        is_valid_np, err_np = validate_eeg_input(self.valid_numpy_eeg)
        self.assertTrue(is_valid_np, f"NumPy validation failed: {err_np}")
        self.assertIsNone(err_np)

        is_valid_csv, err_csv = validate_eeg_input(self.valid_csv_path)
        self.assertTrue(is_valid_csv, f"CSV validation failed: {err_csv}")
        self.assertIsNone(err_csv)

    # 2. Correct channel count
    def test_02_correct_channel_count(self):
        """Test preprocessing preserves and verifies 14 channels."""
        tensor = preprocess_eeg(self.valid_numpy_eeg, to_tensor=True)
        # Expected tensor shape: (1, 1, 14, 128)
        self.assertEqual(tensor.shape[2], NUM_CHANNELS)
        self.assertEqual(tensor.shape[3], EXPECTED_SAMPLES)

    # 3. Incorrect channel count
    def test_03_incorrect_channel_count(self):
        """Test error raised when channel count is not 14 (e.g., 10 or 16)."""
        bad_channels_10 = np.zeros((10, EXPECTED_SAMPLES), dtype=np.float32)
        is_valid, err = validate_eeg_input(bad_channels_10)
        self.assertFalse(is_valid)
        self.assertIn("channel", err.lower())

        bad_channels_16 = np.zeros((16, EXPECTED_SAMPLES), dtype=np.float32)
        is_valid_16, _ = validate_eeg_input(bad_channels_16)
        self.assertFalse(is_valid_16)

        with self.assertRaises(ValueError):
            load_raw_eeg(bad_channels_10)

    # 4. Missing / NaN / Inf values
    def test_04_missing_values_detection(self):
        """Test error raised when signal contains NaN or Infinite values."""
        nan_eeg = self.valid_numpy_eeg.copy()
        nan_eeg[3, 20] = np.nan
        is_valid_nan, err_nan = validate_eeg_input(nan_eeg)
        self.assertFalse(is_valid_nan)
        self.assertIn("nan", err_nan.lower())

        inf_eeg = self.valid_numpy_eeg.copy()
        inf_eeg[5, 50] = np.inf
        is_valid_inf, err_inf = validate_eeg_input(inf_eeg)
        self.assertFalse(is_valid_inf)
        self.assertIn("infinite", err_inf.lower())

    # 5. Incorrect input shape
    def test_05_incorrect_input_shape(self):
        """Test error raised when temporal samples != 128 (e.g. 50 samples)."""
        bad_time = np.zeros((NUM_CHANNELS, 50), dtype=np.float32)
        is_valid, err = validate_eeg_input(bad_time)
        self.assertFalse(is_valid)
        self.assertIn("samples", err.lower())

        with self.assertRaises(ValueError):
            load_raw_eeg(bad_time)

    # 6. Model loading
    def test_06_model_loading(self):
        """Test model loads cleanly from checkpoint and rejects non-existent files."""
        model, checkpoint = load_checkpoint(self.test_model_path)
        self.assertIsInstance(model, DeepEEGNet)
        self.assertEqual(checkpoint['num_classes'], 8)
        self.assertEqual(checkpoint['class_map'], COMMUNICATION_CLASSES)

        fake_path = Path("non_existent_model_checkpoint.pt")
        with self.assertRaises(FileNotFoundError):
            load_checkpoint(fake_path)

    # 7. Successful inference
    def test_07_successful_inference(self):
        """Test end-to-end inference produces a dictionary with valid word and confidence."""
        res = predict_eeg(
            eeg_data=self.valid_csv_path,
            model_path=self.test_model_path,
            confidence_threshold=0.0  # Force word prediction
        )
        self.assertIsInstance(res, dict)
        self.assertIn("word", res)
        self.assertIn("confidence", res)
        self.assertIn("class_id", res)
        self.assertIn(res["word"], list(COMMUNICATION_CLASSES.values()))

    # 8. Confidence output bounds
    def test_08_confidence_output_bounds(self):
        """Test confidence is a float strictly between 0.0 and 1.0."""
        res = predict_eeg(
            eeg_data=self.valid_numpy_eeg,
            model_path=self.test_model_path,
            confidence_threshold=0.0
        )
        conf = res["confidence"]
        self.assertIsInstance(conf, float)
        self.assertGreaterEqual(conf, 0.0)
        self.assertLessEqual(conf, 1.0)

    # 9. Low-confidence prediction fallback
    def test_09_low_confidence_prediction(self):
        """Test that predictions below threshold output 'UNCERTAIN'."""
        # Setting an impossible threshold of 0.9999 ensures UNCERTAIN output
        res = predict_eeg(
            eeg_data=self.valid_numpy_eeg,
            model_path=self.test_model_path,
            confidence_threshold=0.9999
        )
        self.assertEqual(res["word"], UNCERTAIN_LABEL)
        self.assertTrue(res["is_uncertain"])
        self.assertIsNone(res["class_id"])

    # 10. All supported word classes
    def test_10_all_supported_word_classes(self):
        """Test that all 8 communication words are registered in class definitions."""
        expected_words = {"HELP", "BATH", "PAIN", "THANK YOU", "HUNGER", "NO", "THIRST", "YES"}
        registered_words = set(COMMUNICATION_CLASSES.values())
        self.assertEqual(expected_words, registered_words)

        # Also verify 9-class mapping includes REST
        all_words = set(ALL_CLASSES_WITH_REST.values())
        self.assertTrue("REST" in all_words)
        self.assertEqual(all_words, expected_words.union({"REST"}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
