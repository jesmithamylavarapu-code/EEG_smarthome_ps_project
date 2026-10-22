"""
Concept-to-Image Retrieval Engine for MASTER_EEG_IMAGE_DATASET.
Retrieves the original visual stimuli images corresponding to decoded EEG concepts.
Does NOT generate artificial images; uses verified real images from the dataset.
"""

import os
import sys
from pathlib import Path
from typing import Dict, Any, Optional, List

_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import pandas as pd
from PIL import Image

try:
    from signal_to_image.config import (
        DATASET_ROOT,
        resolve_dataset_path,
        CONCEPT_TO_CATEGORY,
        ALL_CONCEPTS,
        normalize_concept_name,
        get_display_name
    )
except ImportError:
    from config import (
        DATASET_ROOT,
        resolve_dataset_path,
        CONCEPT_TO_CATEGORY,
        ALL_CONCEPTS,
        normalize_concept_name,
        get_display_name
    )

VALID_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

# Cache for metadata.csv
_CACHED_METADATA_DF: Optional[pd.DataFrame] = None
_CACHED_METADATA_PATH: Optional[Path] = None


def get_metadata_df(dataset_root: Path = DATASET_ROOT) -> Optional[pd.DataFrame]:
    """Loads and caches metadata.csv if present in dataset root."""
    global _CACHED_METADATA_DF, _CACHED_METADATA_PATH
    dataset_root = resolve_dataset_path(dataset_root)
    meta_path = dataset_root / "metadata.csv"
    
    if _CACHED_METADATA_DF is not None and _CACHED_METADATA_PATH == meta_path:
        return _CACHED_METADATA_DF
        
    if meta_path.exists():
        try:
            df = pd.read_csv(meta_path)
            _CACHED_METADATA_DF = df
            _CACHED_METADATA_PATH = meta_path
            return df
        except Exception:
            return None
    return None


def retrieve_image_for_concept(
    concept: str,
    dataset_root: Path = DATASET_ROOT,
    sample_index: int = 0
) -> Dict[str, Any]:
    """
    Retrieves the verified original image for a predicted concept.
    
    Args:
        concept: The predicted concept name (e.g. "Car", "Dog", "French_Fries").
        dataset_root: Root directory of MASTER_EEG_IMAGE_DATASET.
        sample_index: Index of image if multiple images exist (default 0 for representative).
        
    Returns:
        Dict containing retrieval status, file paths, image dimensions, and metadata.
    """
    dataset_root = resolve_dataset_path(Path(dataset_root))
    norm_concept = normalize_concept_name(concept)
    category = CONCEPT_TO_CATEGORY.get(norm_concept)
    
    if not category:
        return {
            "concept": norm_concept,
            "display_name": get_display_name(norm_concept),
            "category": "Unknown",
            "exists": False,
            "image_path": None,
            "relative_path": None,
            "dimensions": None,
            "status": "UNKNOWN_CONCEPT",
            "error": f"Concept '{norm_concept}' is not one of the 28 recognized concepts."
        }
        
    concept_dir = dataset_root / category / norm_concept
    if not concept_dir.exists():
        return {
            "concept": norm_concept,
            "display_name": get_display_name(norm_concept),
            "category": category,
            "exists": False,
            "image_path": None,
            "relative_path": None,
            "dimensions": None,
            "status": "FOLDER_NOT_FOUND",
            "error": f"Concept directory not found at: {concept_dir}"
        }
        
    # Find all available images in the concept folder
    image_files = sorted([
        f for f in concept_dir.iterdir()
        if f.is_file() and f.suffix.lower() in VALID_IMAGE_EXTENSIONS
    ])
    
    if not image_files:
        return {
            "concept": norm_concept,
            "display_name": get_display_name(norm_concept),
            "category": category,
            "exists": False,
            "image_path": None,
            "relative_path": None,
            "dimensions": None,
            "status": "IMAGE_UNAVAILABLE",
            "error": f"Concept '{norm_concept}' in category '{category}' currently has 0 images in the dataset."
        }
        
    # Select chosen image index (clamped to bounds)
    idx = max(0, min(sample_index, len(image_files) - 1))
    selected_img_path = image_files[idx]
    rel_path = selected_img_path.relative_to(dataset_root)
    
    # Extract dimensions using PIL
    dimensions = None
    try:
        with Image.open(selected_img_path) as img:
            dimensions = [img.width, img.height]
    except Exception:
        dimensions = None
        
    # Retrieve matching metadata if available
    metadata_info = None
    df = get_metadata_df(dataset_root)
    if df is not None and not df.empty:
        try:
            # Query by concept and original_file / filename
            matches = df[(df['concept'].str.lower() == norm_concept.lower())]
            if not matches.empty:
                # Try exact file match
                file_match = matches[matches['original_file'] == selected_img_path.name]
                if not file_match.empty:
                    metadata_info = file_match.iloc[0].to_dict()
                else:
                    metadata_info = matches.iloc[0].to_dict()
        except Exception:
            metadata_info = None

    return {
        "concept": norm_concept,
        "display_name": get_display_name(norm_concept),
        "category": category,
        "exists": True,
        "image_path": str(selected_img_path),
        "relative_path": str(rel_path).replace("\\", "/"),
        "filename": selected_img_path.name,
        "dimensions": dimensions,
        "total_available_images": len(image_files),
        "metadata": metadata_info,
        "status": "RETRIEVED"
    }


def list_all_retrievable_concepts(dataset_root: Path = DATASET_ROOT) -> Dict[str, Any]:
    """Summarizes retrieval readiness for all 28 concepts."""
    dataset_root = resolve_dataset_path(dataset_root)
    readiness = {}
    total_retrievable = 0
    
    for concept in ALL_CONCEPTS:
        res = retrieve_image_for_concept(concept, dataset_root=dataset_root)
        readiness[concept] = {
            "category": res["category"],
            "exists": res["exists"],
            "image_count": res.get("total_available_images", 0),
            "filename": res.get("filename")
        }
        if res["exists"]:
            total_retrievable += 1
            
    return {
        "total_concepts": len(ALL_CONCEPTS),
        "retrievable_concepts": total_retrievable,
        "concepts": readiness
    }
