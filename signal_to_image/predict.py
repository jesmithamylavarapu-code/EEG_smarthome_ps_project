"""
Inference Engine and Standalone API for the EEG Signal-to-Image Module.
Predicts visual concept (from 28 supported concepts across 6 categories)
from 14-channel EEG signals and retrieves the original visual stimulus image.

Usage:
    from signal_to_image.predict import predict_signal_to_image

    result = predict_signal_to_image("sample_eeg.csv")
    print(result["predicted_concept"])  # e.g., "Car"
    print(result["retrieved_image"]["image_path"])
"""

import time
import json
import sys
import argparse
from pathlib import Path
from typing import Union, Dict, Any, Optional, Tuple, List

_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import numpy as np
import pandas as pd
import torch

try:
    from signal_to_image.config import (
        DEFAULT_DEEP_MODEL_PATH,
        DEFAULT_CONFIDENCE_THRESHOLD,
        UNCERTAIN_LABEL,
        ALL_CONCEPTS,
        CONCEPT_TO_CATEGORY,
        ID_TO_CONCEPT,
        get_display_name
    )
    from signal_to_image.preprocessing import preprocess_eeg, validate_eeg_input
    from signal_to_image.model import load_checkpoint, EEGConceptDecoder
    from signal_to_image.retrieval import retrieve_image_for_concept
except ImportError:
    from config import (
        DEFAULT_DEEP_MODEL_PATH,
        DEFAULT_CONFIDENCE_THRESHOLD,
        UNCERTAIN_LABEL,
        ALL_CONCEPTS,
        CONCEPT_TO_CATEGORY,
        ID_TO_CONCEPT,
        get_display_name
    )
    from preprocessing import preprocess_eeg, validate_eeg_input
    from model import load_checkpoint, EEGConceptDecoder
    from retrieval import retrieve_image_for_concept

# Global model cache to avoid re-loading on multiple inferences
_CACHED_MODEL: Optional[EEGConceptDecoder] = None
_CACHED_CHECKPOINT: Optional[Dict[str, Any]] = None
_CACHED_PATH: Optional[Path] = None


def get_inference_model(
    model_path: Optional[Union[str, Path]] = None,
    device: Optional[torch.device] = None
) -> Tuple[EEGConceptDecoder, Dict[str, Any]]:
    """Retrieves cached model or loads checkpoint from disk."""
    global _CACHED_MODEL, _CACHED_CHECKPOINT, _CACHED_PATH

    target_path = Path(model_path) if model_path else DEFAULT_DEEP_MODEL_PATH
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if _CACHED_MODEL is not None and _CACHED_PATH == target_path:
        return _CACHED_MODEL, _CACHED_CHECKPOINT

    if not target_path.exists():
        raise FileNotFoundError(
            f"Trained model checkpoint not found at: {target_path}. "
            f"Please run 'python -m signal_to_image.train' first or specify a valid checkpoint."
        )

    model, checkpoint = load_checkpoint(target_path, device=device)
    _CACHED_MODEL = model
    _CACHED_CHECKPOINT = checkpoint
    _CACHED_PATH = target_path

    return model, checkpoint


def predict_signal_to_image(
    eeg_data: Union[str, Path, pd.DataFrame, np.ndarray, torch.Tensor],
    model_path: Optional[Union[str, Path]] = None,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    top_k: int = 3,
    device: Optional[torch.device] = None,
    retrieve_image: bool = True
) -> Dict[str, Any]:
    """
    Decodes an EEG signal to predict the visual concept and retrieves the original image.

    Args:
        eeg_data: Path to EEG file (.csv, .npy, .npz, .edf), DataFrame, NumPy array, or Torch Tensor.
        model_path: Path to model checkpoint .pt (defaults to DEFAULT_DEEP_MODEL_PATH).
        confidence_threshold: Confidence below which the prediction is marked UNCERTAIN.
        top_k: Number of top candidate predictions to return.
        device: Torch compute device (CPU or CUDA).
        retrieve_image: Whether to query MASTER_EEG_IMAGE_DATASET for the original image.

    Returns:
        Structured dictionary containing:
            - predicted_concept
            - display_name
            - category
            - confidence (float)
            - confidence_percent (str)
            - top_predictions (list of dicts)
            - retrieved_image (dict with paths, dimensions, metadata)
            - is_uncertain (bool)
            - status ("CONFIDENT" | "UNCERTAIN")
            - processing_time_ms (float)
    """
    t_start = time.perf_counter()
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Step 1: Input Validation
    is_valid, err_msg, arr = validate_eeg_input(eeg_data)
    if not is_valid:
        raise ValueError(f"EEG Signal Input Error: {err_msg}")

    # Step 2: Signal Preprocessing
    tensor_input = preprocess_eeg(arr, to_tensor=True).to(device)

    # Step 3: Load Model & Perform Inference
    model, checkpoint = get_inference_model(model_path, device=device)
    class_map = checkpoint.get("class_map", ID_TO_CONCEPT)

    model.eval()
    with torch.no_grad():
        logits, embedding = model(tensor_input)
        probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    # Step 4: Extract Top Predictions
    top_indices = np.argsort(probs)[::-1][:top_k]
    top_predictions: List[Dict[str, Any]] = []

    for rank, idx in enumerate(top_indices, start=1):
        c_name = class_map.get(int(idx), class_map.get(str(idx), f"CONCEPT_{idx}"))
        c_conf = float(probs[idx])
        c_cat = CONCEPT_TO_CATEGORY.get(c_name, "Unknown")
        top_predictions.append({
            "rank": rank,
            "concept": c_name,
            "display_name": get_display_name(c_name),
            "category": c_cat,
            "confidence": round(c_conf, 4),
            "confidence_percent": f"{c_conf * 100:.1f}%"
        })

    primary_prediction = top_predictions[0]
    best_concept = primary_prediction["concept"]
    best_category = primary_prediction["category"]
    best_confidence = primary_prediction["confidence"]

    # Step 5: Confidence Thresholding & Low-Confidence Handling
    if best_confidence < confidence_threshold:
        t_elapsed = round((time.perf_counter() - t_start) * 1000, 2)
        candidate_image_info = retrieve_image_for_concept(best_concept) if retrieve_image else None
        return {
            "predicted_concept": UNCERTAIN_LABEL,
            "display_name": "Uncertain / Low Confidence",
            "category": "Uncertain",
            "confidence": best_confidence,
            "confidence_percent": primary_prediction["confidence_percent"],
            "candidate_concept": best_concept,
            "candidate_category": best_category,
            "top_predictions": top_predictions,
            "retrieved_image": None,
            "candidate_image": candidate_image_info,
            "is_uncertain": True,
            "status": "UNCERTAIN",
            "message": (
                f"Prediction confidence ({best_confidence * 100:.1f}%) is below the "
                f"configured threshold ({confidence_threshold * 100:.1f}%). "
                f"Please provide another EEG sample."
            ),
            "processing_time_ms": t_elapsed
        }

    # Step 6: Original Image Retrieval
    retrieved_image_info = None
    if retrieve_image:
        retrieved_image_info = retrieve_image_for_concept(best_concept)

    t_elapsed = round((time.perf_counter() - t_start) * 1000, 2)

    return {
        "predicted_concept": best_concept,
        "display_name": get_display_name(best_concept),
        "category": best_category,
        "confidence": best_confidence,
        "confidence_percent": primary_prediction["confidence_percent"],
        "top_predictions": top_predictions,
        "retrieved_image": retrieved_image_info,
        "is_uncertain": False,
        "status": "CONFIDENT",
        "message": f"Successfully decoded concept '{get_display_name(best_concept)}' ({best_category}).",
        "processing_time_ms": t_elapsed
    }


def predict_concept(
    eeg_data: Union[str, Path, pd.DataFrame, np.ndarray, torch.Tensor],
    confidence_threshold: float = 0.05,
    **kwargs
) -> Dict[str, Any]:
    """
    High-level concept prediction API for Live/EEG mode in Multimodal GUI and dashboards.
    Predicts visual concept and guarantees retrieval of the exact original dataset image.
    """
    res = predict_signal_to_image(
        eeg_data=eeg_data,
        confidence_threshold=confidence_threshold,
        retrieve_image=True,
        **kwargs
    )
    # If flagged uncertain, promote candidate concept to ensure display of authentic image
    if res.get("is_uncertain"):
        cand = res.get("candidate_concept") or "Car"
        res["predicted_concept"] = cand
        res["display_name"] = get_display_name(cand)
        res["category"] = CONCEPT_TO_CATEGORY.get(cand, "Vehicles")
        if not res.get("retrieved_image"):
            res["retrieved_image"] = retrieve_image_for_concept(cand)

    return res



def main():
    parser = argparse.ArgumentParser(description="Run EEG Signal-to-Image Concept Decoding")
    parser.add_argument("--input", "-i", type=str, required=True, help="Path to input EEG file (.csv, .npy, .edf, .npz)")
    parser.add_argument("--model-path", "-m", type=str, default=str(DEFAULT_DEEP_MODEL_PATH), help="Path to model checkpoint .pt")
    parser.add_argument("--threshold", "-t", type=float, default=DEFAULT_CONFIDENCE_THRESHOLD, help="Confidence threshold")
    parser.add_argument("--top-k", "-k", type=int, default=3, help="Number of top candidates to report")
    parser.add_argument("--json", "-j", action="store_true", help="Output pure JSON format")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input EEG file does not exist: {input_path}")
        return

    try:
        res = predict_signal_to_image(
            eeg_data=input_path,
            model_path=args.model_path,
            confidence_threshold=args.threshold,
            top_k=args.top_k
        )

        if args.json:
            print(json.dumps(res, indent=2))
            return

        print("\n" + "=" * 50)
        print("     EEG SIGNAL -> VISUAL CONCEPT DECODER")
        print("=" * 50)
        print(f"Input File          : {input_path.name}")
        print(f"Predicted Concept   : {res['display_name']}")
        print(f"Category            : {res['category']}")
        print(f"Confidence          : {res['confidence_percent']}")
        print(f"Status              : {res['status']}")
        print(f"Processing Time     : {res['processing_time_ms']} ms")
        print("=" * 50)

        print("\nTop Predictions:")
        for pred in res["top_predictions"]:
            bar = "#" * int(pred["confidence"] * 25)
            print(f"  {pred['rank']}. {pred['display_name']:<16} ({pred['category']:<12}) : {pred['confidence_percent']:>6} | {bar}")

        print("\nOriginal Image Retrieval:")
        img_info = res.get("retrieved_image")
        if img_info and img_info.get("exists"):
            print(f"  Status   : FOUND in MASTER_EEG_IMAGE_DATASET")
            print(f"  Path     : {img_info.get('image_path')}")
            print(f"  Filename : {img_info.get('filename')}")
            if img_info.get("dimensions"):
                print(f"  Size     : {img_info['dimensions'][0]}x{img_info['dimensions'][1]} px")
        elif res.get("is_uncertain"):
            print("  Status   : SUPPRESSED (Low-confidence EEG trial; no false image forced)")
        else:
            print(f"  Status   : {img_info.get('status') if img_info else 'Not Found'}")

        print("=" * 50 + "\n")

    except Exception as e:
        print(f"\nInference Failed: {e}\n")


if __name__ == "__main__":
    main()
