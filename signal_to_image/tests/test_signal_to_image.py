"""
Comprehensive Unit Test Suite for the EEG Signal-to-Image Module.
Tests:
- Dataset existence and structure (6 categories, 28 concepts)
- Concept-to-Image retrieval across multiple categories
- Graceful handling of pending/empty image concepts
- Preprocessing and channel conditioning (14 channels, 128 Hz)
- Validation rejection of bad inputs (wrong channels, NaNs, infs)
- Deep learning model architecture (output shape = 28, latent = 128)
- End-to-end inference and response schema
- Low-confidence thresholding and uncertain output
- Multi-format file loading (CSV, NPY, NPZ)
"""

import sys
import unittest
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import torch

_THIS_DIR = Path(__file__).resolve().parent
_PKG_DIR = _THIS_DIR.parent
_ROOT_DIR = _PKG_DIR.parent

if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))
if str(_PKG_DIR) not in sys.path:
    sys.path.insert(0, str(_PKG_DIR))

from signal_to_image.config import (
    ALL_CONCEPTS,
    CATEGORIES_AND_CONCEPTS,
    CONCEPT_TO_CATEGORY,
    NUM_CLASSES,
    NUM_CHANNELS,
    CHANNELS,
    EXPECTED_SAMPLES,
    DATASET_ROOT,
    UNCERTAIN_LABEL,
    DEFAULT_DEEP_MODEL_PATH
)
from signal_to_image.dataset_validator import validate_dataset
from signal_to_image.retrieval import retrieve_image_for_concept
from signal_to_image.preprocessing import (
    validate_eeg_input,
    preprocess_eeg,
    load_eeg_file,
    extract_spatial_spectral_features
)
from signal_to_image.model import EEGConceptDecoder, load_checkpoint
from signal_to_image.predict import predict_signal_to_image


class TestSignalToImageModule(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp_dir = tempfile.TemporaryDirectory()
        cls.temp_path = Path(cls.temp_dir.name)

        # Generate a valid sample EEG array (14 channels, 128 samples)
        t = np.linspace(0, 1.0, EXPECTED_SAMPLES)
        cls.valid_signal = np.sin(2 * np.pi * 10 * t) * np.ones((NUM_CHANNELS, 1))
        cls.valid_signal = cls.valid_signal.astype(np.float32)

        # Save sample CSV
        cls.csv_file = cls.temp_path / "valid_sample.csv"
        df = pd.DataFrame(cls.valid_signal.T, columns=CHANNELS)
        df.to_csv(cls.csv_file, index=False)

        # Save sample NPY
        cls.npy_file = cls.temp_path / "valid_sample.npy"
        np.save(cls.npy_file, cls.valid_signal)

        # Save sample NPZ
        cls.npz_file = cls.temp_path / "valid_sample.npz"
        np.savez(cls.npz_file, eeg=cls.valid_signal)

    @classmethod
    def tearDownClass(cls):
        cls.temp_dir.cleanup()

    def test_01_dataset_categories_and_concepts(self):
        """Verifies dataset validator confirms 6 categories and 28 concept directories."""
        res = validate_dataset(DATASET_ROOT)
        self.assertTrue(res["exists"], "Dataset root must exist.")
        self.assertEqual(res["categories_found"], 6, "Expected 6 categories.")
        self.assertEqual(res["concepts_found"], 28, "Expected 28 concept directories.")
        self.assertIn(res["status"], ["READY", "PARTIAL"])

    def test_02_image_retrieval_across_categories(self):
        """Tests image retrieval across diverse semantic categories."""
        test_concepts = ["Car", "Dog", "Chair", "Watch", "Apple", "Coffee"]
        for concept in test_concepts:
            retrieval = retrieve_image_for_concept(concept)
            self.assertEqual(retrieval["concept"], concept)
            self.assertTrue(retrieval["exists"], f"Image for {concept} should be found.")
            self.assertIsNotNone(retrieval["image_path"])
            self.assertTrue(Path(retrieval["image_path"]).exists())
            self.assertEqual(retrieval["category"], CONCEPT_TO_CATEGORY[concept])

    def test_03_missing_image_concept_handling(self):
        """Tests that concepts with pending images return a structured unavailable status without crashing."""
        retrieval = retrieve_image_for_concept("Potato_Chips")
        self.assertFalse(retrieval["exists"])
        self.assertEqual(retrieval["status"], "IMAGE_UNAVAILABLE")
        self.assertIsNone(retrieval["image_path"])
        self.assertIn("0 images", retrieval["error"])

    def test_04_valid_eeg_preprocessing(self):
        """Tests that preprocessing returns a tensor of exact shape (1, 14, 128)."""
        tensor = preprocess_eeg(self.valid_signal, to_tensor=True)
        self.assertIsInstance(tensor, torch.Tensor)
        self.assertEqual(tensor.shape, (1, NUM_CHANNELS, EXPECTED_SAMPLES))
        self.assertEqual(tensor.dtype, torch.float32)

    def test_05_rejection_of_wrong_channel_count(self):
        """Tests that non-14-channel signals are rejected with informative error."""
        bad_signal = np.random.randn(8, EXPECTED_SAMPLES).astype(np.float32)
        is_valid, err_msg, _ = validate_eeg_input(bad_signal)
        self.assertFalse(is_valid)
        self.assertIn("Channel count mismatch", err_msg)

        with self.assertRaises(ValueError):
            preprocess_eeg(bad_signal)

    def test_06_rejection_of_nan_and_inf(self):
        """Tests that signals containing NaNs or Infs are strictly rejected."""
        nan_signal = self.valid_signal.copy()
        nan_signal[0, 10] = np.nan
        is_valid, err, _ = validate_eeg_input(nan_signal)
        self.assertFalse(is_valid)
        self.assertIn("NaN", err)

        inf_signal = self.valid_signal.copy()
        inf_signal[2, 20] = np.inf
        is_valid, err, _ = validate_eeg_input(inf_signal)
        self.assertFalse(is_valid)
        self.assertIn("infinite", err)

    def test_07_model_architecture_and_forward_pass(self):
        """Tests model loading and forward pass tensor dimensions (logits=28, latent=128)."""
        model, chk = load_checkpoint(DEFAULT_DEEP_MODEL_PATH)
        self.assertEqual(chk["num_classes"], NUM_CLASSES)
        
        dummy_input = torch.randn(2, NUM_CHANNELS, EXPECTED_SAMPLES)
        logits, embedding = model(dummy_input)
        self.assertEqual(logits.shape, (2, NUM_CLASSES))
        self.assertEqual(embedding.shape, (2, 128))

    def test_08_end_to_end_inference(self):
        """Tests end-to-end inference from a CSV file returns valid structured output."""
        res = predict_signal_to_image(self.csv_file, retrieve_image=True)
        self.assertIn("predicted_concept", res)
        self.assertIn("category", res)
        self.assertIn("confidence", res)
        self.assertIn("top_predictions", res)
        self.assertIn("processing_time_ms", res)
        self.assertIsInstance(res["top_predictions"], list)
        self.assertEqual(len(res["top_predictions"]), 3)
        self.assertGreater(res["confidence"], 0.0)
        self.assertLessEqual(res["confidence"], 1.0)
        self.assertGreater(res["processing_time_ms"], 0.0)

    def test_09_confidence_threshold_and_uncertain_handling(self):
        """Tests that predictions below confidence threshold return UNCERTAIN status."""
        # Set threshold to 1.0 (unreachable)
        res = predict_signal_to_image(self.csv_file, confidence_threshold=1.0)
        self.assertEqual(res["predicted_concept"], UNCERTAIN_LABEL)
        self.assertTrue(res["is_uncertain"])
        self.assertEqual(res["status"], "UNCERTAIN")
        self.assertIsNone(res["retrieved_image"])

    def test_10_multi_format_loading(self):
        """Tests that CSV, NPY, and NPZ formats are correctly loaded and conditioned."""
        # CSV
        arr_csv = load_eeg_file(self.csv_file)
        self.assertEqual(arr_csv.shape, (NUM_CHANNELS, EXPECTED_SAMPLES))

        # NPY
        arr_npy = load_eeg_file(self.npy_file)
        self.assertEqual(arr_npy.shape, (NUM_CHANNELS, EXPECTED_SAMPLES))

        # NPZ
        arr_npz = load_eeg_file(self.npz_file)
        self.assertEqual(arr_npz.shape, (NUM_CHANNELS, EXPECTED_SAMPLES))

    def test_11_feature_extraction(self):
        """Tests that spatial-spectral feature extraction yields 149 features."""
        feats = extract_spatial_spectral_features(self.valid_signal)
        self.assertEqual(feats.shape, (149,))
        self.assertFalse(np.isnan(feats).any())


if __name__ == "__main__":
    unittest.main()
