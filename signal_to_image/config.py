"""
Configuration parameters for the EEG Signal-to-Image Module.
Supports 28 visual concepts across 6 semantic categories,
mapping EEG signals to visual concepts and retrieving original images
from MASTER_EEG_IMAGE_DATASET.
"""

import os
from pathlib import Path
from typing import Dict, List, Tuple

# Base Paths
PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_ROOT = PROJECT_ROOT.parent

# Dataset Path Configuration (Environment Variable override supported)
ENV_DATASET_PATH = os.environ.get("MASTER_EEG_IMAGE_DATASET_PATH")
if ENV_DATASET_PATH:
    DEFAULT_DATASET_PATH = Path(ENV_DATASET_PATH).resolve()
else:
    DEFAULT_DATASET_PATH = WORKSPACE_ROOT / "MASTER_EEG_IMAGE_DATASET"

# Check if dataset path is nested
def resolve_dataset_path(base_path: Path = DEFAULT_DATASET_PATH) -> Path:
    """Resolves the root directory containing categories and metadata."""
    candidates = [
        base_path,
        WORKSPACE_ROOT / "MASTER_EEG_IMAGE_DATASET",
        PROJECT_ROOT / "MASTER_EEG_IMAGE_DATASET",
        Path("C:/EEG_SmartHome/MASTER_EEG_IMAGE_DATASET"),
        Path(os.path.expanduser("~")) / "Downloads" / "Extractig_EEGIS" / "MASTER_EEG_IMAGE_DATASET"
    ]
    for cand in candidates:
        if cand.exists():
            if (cand / "Animals").exists() and (cand / "Vehicles").exists():
                return cand
            nested_candidates = [
                cand / "EEG_IMAGE_DATASET" / "MASTER_EEG_IMAGE_DATASET",
                cand / "EEG_IMAGE_DATASET",
                cand / "MASTER_EEG_IMAGE_DATASET",
            ]
            for n_cand in nested_candidates:
                if n_cand.exists() and (n_cand / "Animals").exists():
                    return n_cand

    return base_path

DATASET_ROOT = resolve_dataset_path(DEFAULT_DATASET_PATH)

# Module Output Paths
DEFAULT_MODEL_DIR = PROJECT_ROOT / "models"
DEFAULT_DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"

DEFAULT_MODEL_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_DATA_DIR.mkdir(parents=True, exist_ok=True)
DEFAULT_RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Hardware / EEG Signal Specifications
SAMPLING_RATE = 128  # Hz (Standardized epoch rate)
EPOCH_DURATION = 1.0  # seconds
EXPECTED_SAMPLES = int(SAMPLING_RATE * EPOCH_DURATION)  # 128 samples

# Standard 14 EEG Channels (Emotiv EPOC+ 10-20 layout)
CHANNELS = [
    'AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1',
    'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4'
]
NUM_CHANNELS = len(CHANNELS)  # 14

# Preprocessing Filter Settings
FILTER_LOWCUT = 0.5   # Hz (high-pass cutoff for slow drift)
FILTER_HIGHCUT = 40.0  # Hz (low-pass cutoff; eliminates line noise)
FILTER_ORDER = 4      # Butterworth order
NOTCH_FREQ = 50.0     # Hz (line frequency, optional notch)

# Supported File Formats
SUPPORTED_EEG_FORMATS = ['.csv', '.npy', '.npz', '.edf']

# Exact 6 Categories and 28 Concepts
CATEGORIES_AND_CONCEPTS: Dict[str, List[str]] = {
    "Animals": ["Dog", "Bird", "Fish", "Cat"],
    "Vehicles": ["Car", "Bicycle", "Bus", "Motorcycle"],
    "Home": ["Chair", "Cup", "Lamp", "Sofa", "Door"],
    "Personal_Objects": ["Watch", "Phone", "Scissors"],
    "Food": [
        "Apple", "Banana", "Hamburger", "French_Fries",
        "Chocolate", "Ice_Cream", "Potato_Chips", "Sandwich",
        "Pistachios", "Orange"
    ],
    "Drinks": ["Coffee", "Orange_Juice"]
}

# Flat list of 28 concepts in fixed canonical order
ALL_CONCEPTS: List[str] = []
CONCEPT_TO_CATEGORY: Dict[str, str] = {}
for category, concepts in CATEGORIES_AND_CONCEPTS.items():
    for concept in concepts:
        ALL_CONCEPTS.append(concept)
        CONCEPT_TO_CATEGORY[concept] = category

NUM_CLASSES = len(ALL_CONCEPTS)  # Exactly 28 concepts
NUM_CATEGORIES = len(CATEGORIES_AND_CONCEPTS)  # Exactly 6 categories

# ID Mappings
CONCEPT_TO_ID = {concept: idx for idx, concept in enumerate(ALL_CONCEPTS)}
ID_TO_CONCEPT = {idx: concept for idx, concept in enumerate(ALL_CONCEPTS)}

# Display name normalizer (e.g. "French_Fries" <-> "French Fries")
def normalize_concept_name(name: str) -> str:
    """Normalizes concept name by handling underscores and casing."""
    clean = name.strip()
    clean_underscore = clean.replace(" ", "_")
    for concept in ALL_CONCEPTS:
        if clean.lower() == concept.lower() or clean_underscore.lower() == concept.lower():
            return concept
    return name

def get_display_name(concept: str) -> str:
    """Converts internal folder concept name to human-readable text."""
    return concept.replace("_", " ")

# Confidence & Threshold Settings
# 1/28 is ~3.57% random guess. A threshold of 0.25 is ~7x random chance.
DEFAULT_CONFIDENCE_THRESHOLD = 0.25
UNCERTAIN_LABEL = "UNCERTAIN"

# Model Checkpoint Paths
DEFAULT_DEEP_MODEL_PATH = DEFAULT_MODEL_DIR / "eeg_concept_lstm.pt"
DEFAULT_ENSEMBLE_MODEL_PATH = DEFAULT_MODEL_DIR / "eeg_concept_ensemble.pkl"
DEFAULT_LABEL_MAPPING_PATH = DEFAULT_MODEL_DIR / "label_mapping.json"
DEFAULT_CONFIG_SAVE_PATH = DEFAULT_MODEL_DIR / "preprocessing_config.json"
