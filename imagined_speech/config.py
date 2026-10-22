"""
Configuration parameters for the Imagined-Speech EEG Module.
Supports the EEGIS (Electroencephalogram Imagined Speech) dataset and
is designed to be easily extensible to additional compatible EEG datasets.
"""

import os
from pathlib import Path

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent
DEFAULT_DATA_DIR = WORKSPACE_ROOT / "EEGIS - Electroencephalogram Imagined Speech dataset" / "raw"
DEFAULT_CACHE_DIR = PROJECT_ROOT / "data"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"

# Ensure directories exist
DEFAULT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Hardware / Signal Specifications
SAMPLING_RATE = 128  # Hz (EEGIS recorded with Emotiv EPOC+ at 128 Hz)
SEGMENT_DURATION = 1.0  # seconds
EXPECTED_SAMPLES = int(SAMPLING_RATE * SEGMENT_DURATION)  # 128 samples

# Standard 14 EEG Channels (Emotiv EPOC+ 10-20 system layout)
CHANNELS = [
    'AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1',
    'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4'
]
NUM_CHANNELS = len(CHANNELS)  # 14

# Preprocessing Filter Settings
FILTER_LOWCUT = 0.5   # Hz (high-pass cutoff to remove slow DC drift)
FILTER_HIGHCUT = 40.0  # Hz (low-pass cutoff; eliminates 50/60Hz AC line noise & high-freq muscle artifacts)
FILTER_ORDER = 4      # Butterworth bandpass filter order

# Class Dictionaries
# EEGIS Original Word Classes
# Note: Raw dataset folder encoding:
#   class_0 : Rest state (negative / baseline condition)
#   class_1 : Ayuda -> HELP
#   class_2 : Baño  -> BATH
#   class_3 : Dolor -> PAIN
#   class_4 : Gracias -> THANK YOU
#   class_5 : Hambre  -> HUNGER
#   class_6 : No      -> NO
#   class_7 : Sed     -> THIRST
#   class_8 : Sí      -> YES

# Communication-only classes (8 communication words)
COMMUNICATION_CLASSES = {
    0: "HELP",
    1: "BATH",
    2: "PAIN",
    3: "THANK YOU",
    4: "HUNGER",
    5: "NO",
    6: "THIRST",
    7: "YES"
}

# Raw folder mapping when training on communication classes (8 classes)
FOLDER_TO_COMMUNICATION_CLASS = {
    "class_1": ("HELP", 0),
    "class_2": ("BATH", 1),
    "class_3": ("PAIN", 2),
    "class_4": ("THANK YOU", 3),
    "class_5": ("HUNGER", 4),
    "class_6": ("NO", 5),
    "class_7": ("THIRST", 6),
    "class_8": ("YES", 7),
}

# All classes including REST (9 classes)
ALL_CLASSES_WITH_REST = {
    0: "REST",
    1: "HELP",
    2: "BATH",
    3: "PAIN",
    4: "THANK YOU",
    5: "HUNGER",
    6: "NO",
    7: "THIRST",
    8: "YES"
}

FOLDER_TO_ALL_CLASSES = {
    "class_0": ("REST", 0),
    "class_1": ("HELP", 1),
    "class_2": ("BATH", 2),
    "class_3": ("PAIN", 3),
    "class_4": ("THANK YOU", 4),
    "class_5": ("HUNGER", 5),
    "class_6": ("NO", 6),
    "class_7": ("THIRST", 7),
    "class_8": ("YES", 8),
}

# Default training mode:
# If INCLUDE_REST is False, trains on the 8 communication words.
# If INCLUDE_REST is True, trains on 9 classes (REST + 8 communication words).
INCLUDE_REST = False

# Inference / Robustness Parameters
CONFIDENCE_THRESHOLD = 0.35  # Threshold below which output is flagged as "UNCERTAIN"
UNCERTAIN_LABEL = "UNCERTAIN"
REST_LABEL = "REST"

# Training Defaults
BATCH_SIZE = 32
LEARNING_RATE = 0.002
WEIGHT_DECAY = 1e-3
EPOCHS = 40
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SPLIT_GAP_CHUNKS = 4  # Boundary safety gap between split blocks to prevent overlapping chunk leakage
RANDOM_SEED = 42

# Default Best Model Path (High-Accuracy Spatial-Spectral Ensemble)
DEFAULT_MODEL_PATH = DEFAULT_MODEL_DIR / "ensemble_speech_decoder.pkl"
DEFAULT_CNN_MODEL_PATH = DEFAULT_MODEL_DIR / "best_speech_decoder.pt"
