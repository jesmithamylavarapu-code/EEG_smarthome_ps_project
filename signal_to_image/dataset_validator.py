"""
Dataset Validation Utility for MASTER_EEG_IMAGE_DATASET.
Verifies all 6 categories, 28 concept directories, image availability,
and metadata.csv integrity.
"""

import sys
import argparse
from pathlib import Path
from typing import Dict, Any, List

_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

try:
    from signal_to_image.config import (
        CATEGORIES_AND_CONCEPTS,
        ALL_CONCEPTS,
        DATASET_ROOT,
        resolve_dataset_path,
        get_display_name
    )
except ImportError:
    from config import (
        CATEGORIES_AND_CONCEPTS,
        ALL_CONCEPTS,
        DATASET_ROOT,
        resolve_dataset_path,
        get_display_name
    )

VALID_IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}


def validate_dataset(dataset_path: Path = DATASET_ROOT) -> Dict[str, Any]:
    """
    Performs full structural validation of MASTER_EEG_IMAGE_DATASET.
    
    Returns:
        Dict containing validation status, per-category details, image counts,
        missing items, and metadata verification status.
    """
    dataset_path = resolve_dataset_path(Path(dataset_path))
    
    results: Dict[str, Any] = {
        "dataset_root": str(dataset_path),
        "exists": dataset_path.exists(),
        "categories_found": 0,
        "concepts_found": 0,
        "total_images": 0,
        "categories": {},
        "missing_folders": [],
        "empty_concepts": [],
        "metadata_exists": False,
        "metadata_rows": 0,
        "status": "NOT READY"
    }
    
    if not dataset_path.exists():
        results["error"] = f"Dataset path does not exist: {dataset_path}"
        return results
        
    # Check metadata.csv
    metadata_file = dataset_path / "metadata.csv"
    if metadata_file.exists():
        results["metadata_exists"] = True
        try:
            with open(metadata_file, "r", encoding="utf-8", errors="ignore") as f:
                results["metadata_rows"] = sum(1 for line in f if line.strip()) - 1
        except Exception:
            results["metadata_rows"] = 0

    # Validate categories and concepts
    total_images = 0
    categories_found = 0
    concepts_found = 0
    
    for category, concepts in CATEGORIES_AND_CONCEPTS.items():
        cat_dir = dataset_path / category
        cat_present = cat_dir.exists() and cat_dir.is_dir()
        if cat_present:
            categories_found += 1
            
        cat_info = {
            "exists": cat_present,
            "concepts": {}
        }
        
        for concept in concepts:
            concept_dir = cat_dir / concept
            is_present = concept_dir.exists() and concept_dir.is_dir()
            
            img_count = 0
            if is_present:
                concepts_found += 1
                images = [
                    f for f in concept_dir.iterdir()
                    if f.is_file() and f.suffix.lower() in VALID_IMAGE_EXTENSIONS
                ]
                img_count = len(images)
                total_images += img_count
                if img_count == 0:
                    results["empty_concepts"].append(f"{category}/{concept}")
            else:
                results["missing_folders"].append(f"{category}/{concept}")
                
            cat_info["concepts"][concept] = {
                "exists": is_present,
                "image_count": img_count
            }
            
        results["categories"][category] = cat_info

    results["categories_found"] = categories_found
    results["concepts_found"] = concepts_found
    results["total_images"] = total_images
    
    if concepts_found == 28 and categories_found == 6:
        results["status"] = "READY"
    elif concepts_found > 0:
        results["status"] = "PARTIAL"
    else:
        results["status"] = "INVALID"
        
    return results


def print_validation_report(results: Dict[str, Any]) -> None:
    """Formats and prints the ASCII validation report."""
    print("=" * 45)
    print("         DATASET VALIDATION REPORT")
    print("=" * 45)
    print(f"Path          : {results.get('dataset_root')}")
    print(f"Categories    : {results.get('categories_found')} / 6")
    print(f"Concepts      : {results.get('concepts_found')} / 28")
    print(f"Total Images  : {results.get('total_images')}")
    print(f"Metadata CSV  : {'Found (' + str(results.get('metadata_rows')) + ' rows)' if results.get('metadata_exists') else 'Not Found'}")
    print("=" * 45)
    
    for category, cat_data in results.get("categories", {}).items():
        cat_disp = category.replace("_", " ")
        print(f"\n{cat_disp}")
        for concept, info in cat_data.get("concepts", {}).items():
            disp = get_display_name(concept)
            count = info.get("image_count", 0)
            if info.get("exists") and count > 0:
                print(f"  [x] {disp:<16} : {count:>3} image(s)")
            elif info.get("exists") and count == 0:
                print(f"  [!] {disp:<16} :   0 image(s) [Pending Images]")
            else:
                print(f"  [ ] {disp:<16} : MISSING FOLDER")
                
    print("\n" + "=" * 45)
    status = results.get("status", "UNKNOWN")
    print(f"DATASET STATUS: {status}")
    if results.get("empty_concepts"):
        print(f"Note: {len(results['empty_concepts'])} concepts have empty image folders ({', '.join(results['empty_concepts'])}).")
    print("=" * 45)


def main():
    parser = argparse.ArgumentParser(description="Validate MASTER_EEG_IMAGE_DATASET")
    parser.add_argument("--path", "-p", type=str, default=str(DATASET_ROOT), help="Path to dataset root")
    args = parser.parse_args()
    
    res = validate_dataset(Path(args.path))
    print_validation_report(res)
    if res["status"] not in ("READY", "PARTIAL"):
        sys.exit(1)


if __name__ == "__main__":
    main()
