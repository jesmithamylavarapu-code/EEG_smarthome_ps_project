"""
EEG Signal-to-Image Module: Visual Concept Decoding and Original Image Retrieval.
Part of the Multimodal EEG/BCI System.
"""

from signal_to_image.config import (
    ALL_CONCEPTS,
    CATEGORIES_AND_CONCEPTS,
    CONCEPT_TO_CATEGORY,
    NUM_CLASSES,
    NUM_CHANNELS,
    SAMPLING_RATE,
    EXPECTED_SAMPLES,
    DEFAULT_CONFIDENCE_THRESHOLD,
    UNCERTAIN_LABEL
)
from signal_to_image.preprocessing import (
    preprocess_eeg,
    validate_eeg_input,
    extract_spatial_spectral_features
)
from signal_to_image.model import EEGConceptDecoder, load_checkpoint
from signal_to_image.retrieval import retrieve_image_for_concept
from signal_to_image.predict import predict_signal_to_image
from signal_to_image.dataset_validator import validate_dataset

__version__ = "1.0.0"
__all__ = [
    "predict_signal_to_image",
    "preprocess_eeg",
    "validate_eeg_input",
    "extract_spatial_spectral_features",
    "retrieve_image_for_concept",
    "validate_dataset",
    "EEGConceptDecoder",
    "load_checkpoint",
    "ALL_CONCEPTS",
    "CATEGORIES_AND_CONCEPTS",
    "CONCEPT_TO_CATEGORY",
    "NUM_CLASSES",
    "NUM_CHANNELS",
    "SAMPLING_RATE",
    "EXPECTED_SAMPLES",
    "DEFAULT_CONFIDENCE_THRESHOLD",
    "UNCERTAIN_LABEL"
]
