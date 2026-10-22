"""
Inference API and CLI for the Imagined-Speech EEG Module.

Exposes a clean, standalone function `predict_eeg` for seamless integration into
external multimodal EEG frontends and pipelines.

Example usage:
    from predict import predict_eeg

    result = predict_eeg("input_sample.csv")
    print(result["word"])  # e.g., "PAIN"
    print(result["confidence"])  # e.g., 0.87
"""

import argparse
import json
from pathlib import Path
from typing import Union, Dict, Any, Optional, Tuple
import numpy as np
import pandas as pd
import torch

try:
    from imagined_speech.config import (
        DEFAULT_MODEL_PATH,
        CONFIDENCE_THRESHOLD,
        UNCERTAIN_LABEL,
        REST_LABEL,
        CHANNELS,
        NUM_CHANNELS,
        EXPECTED_SAMPLES
    )
    from imagined_speech.preprocessing import preprocess_eeg, validate_eeg_input, extract_eeg_features
    from imagined_speech.model import load_checkpoint
except ImportError:
    from config import (
        DEFAULT_MODEL_PATH,
        CONFIDENCE_THRESHOLD,
        UNCERTAIN_LABEL,
        REST_LABEL,
        CHANNELS,
        NUM_CHANNELS,
        EXPECTED_SAMPLES
    )
    from preprocessing import preprocess_eeg, validate_eeg_input, extract_eeg_features
    from model import load_checkpoint

DEFAULT_ENSEMBLE_PATH = Path(DEFAULT_MODEL_PATH).parent / "ensemble_speech_decoder.pkl"

# Global cached model and metadata to avoid reloading on repeated API calls
_CACHED_MODEL: Any = None
_CACHED_CHECKPOINT: Optional[Dict[str, Any]] = None
_CACHED_MODEL_PATH: Optional[Path] = None
_MODEL_TYPE: str = "pt"  # 'pt' or 'pkl'


def get_inference_model(
    model_path: Optional[Union[str, Path]] = None,
    device: Optional[torch.device] = None
) -> Tuple[Any, Dict[str, Any]]:
    """
    Returns cached model instance or loads it if not yet in memory.
    Supports both PyTorch (.pt) deep networks and Spatial-Spectral Ensembles (.pkl).
    """
    global _CACHED_MODEL, _CACHED_CHECKPOINT, _CACHED_MODEL_PATH, _MODEL_TYPE

    # Determine default path: prefer high-accuracy ensemble if present
    if model_path is None:
        if DEFAULT_ENSEMBLE_PATH.exists():
            model_path = DEFAULT_ENSEMBLE_PATH
        else:
            model_path = DEFAULT_MODEL_PATH

    model_path = Path(model_path)
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    if _CACHED_MODEL is not None and _CACHED_MODEL_PATH == model_path:
        return _CACHED_MODEL, _CACHED_CHECKPOINT

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model checkpoint not found at: {model_path}."
        )

    if model_path.suffix == ".pkl":
        import pickle
        with open(model_path, "rb") as f:
            bundle = pickle.load(f)
        _CACHED_MODEL = bundle['model']
        _CACHED_CHECKPOINT = bundle
        _MODEL_TYPE = "pkl"
    else:
        model, checkpoint = load_checkpoint(model_path, device=device)
        _CACHED_MODEL = model
        _CACHED_CHECKPOINT = checkpoint
        _MODEL_TYPE = "pt"

    _CACHED_MODEL_PATH = model_path
    return _CACHED_MODEL, _CACHED_CHECKPOINT


def predict_eeg(
    eeg_data: Union[str, Path, pd.DataFrame, np.ndarray, torch.Tensor],
    model_path: Optional[Union[str, Path]] = None,
    confidence_threshold: float = CONFIDENCE_THRESHOLD,
    device: Optional[torch.device] = None,
    return_all_probabilities: bool = False
) -> Dict[str, Any]:
    """
    Predicts the imagined speech word from a 14-channel 128Hz EEG signal.
    Automatically applies spatial-spectral feature extraction for ensemble models,
    or CNN tensor preprocessing for deep neural models.
    """
    # Step 1: Input Validation
    is_valid, err_msg = validate_eeg_input(eeg_data)
    if not is_valid:
        raise ValueError(f"EEG Signal Error: {err_msg}")

    # Step 2: Load model
    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model, checkpoint = get_inference_model(model_path, device=device)
    class_map = checkpoint['class_map']

    # Step 3 & 4: Preprocessing and Forward Inference
    if _MODEL_TYPE == "pkl":
        scaler = checkpoint['scaler']
        features = extract_eeg_features(eeg_data)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        feats_s = scaler.transform(features)
        
        # Softmax probabilities
        probs_matrix = model.predict_proba(feats_s)
        probs = probs_matrix[0]
        class_id = int(np.argmax(probs))
        confidence = float(probs[class_id])
    else:
        tensor_input = preprocess_eeg(eeg_data, to_tensor=True).to(device)
        model.eval()
        with torch.no_grad():
            logits = model(tensor_input)
            probs_t = torch.softmax(logits, dim=1).squeeze(0)
            conf, pred_idx = torch.max(probs_t, dim=0)
            confidence = float(conf.item())
            class_id = int(pred_idx.item())
            probs = probs_t.cpu().numpy()

    candidate_word = class_map.get(class_id, f"CLASS_{class_id}")

    # Build probabilities dictionary
    prob_dict = {
        class_map[i]: float(probs[i])
        for i in range(len(class_map))
    }

    # Step 5: Confidence thresholding
    if confidence < confidence_threshold:
        return {
            "word": UNCERTAIN_LABEL,
            "confidence": round(confidence, 4),
            "class_id": None,
            "candidate_word": candidate_word,
            "is_uncertain": True,
            "is_rest": False,
            "probabilities": prob_dict if return_all_probabilities else None
        }

    is_rest = (candidate_word == REST_LABEL)

    result = {
        "word": candidate_word,
        "confidence": round(confidence, 4),
        "class_id": class_id,
        "is_uncertain": False,
        "is_rest": is_rest
    }
    if return_all_probabilities:
        result["probabilities"] = prob_dict

    return result


def main():
    parser = argparse.ArgumentParser(description="Run EEG Imagined Speech Inference")
    parser.add_argument("--input", "-i", type=str, required=True, help="Path to input EEG CSV file")
    parser.add_argument("--model-path", "-m", type=str, default=str(DEFAULT_MODEL_PATH), help="Path to trained model .pt")
    parser.add_argument("--threshold", "-t", type=float, default=CONFIDENCE_THRESHOLD, help="Confidence threshold")
    parser.add_argument("--all-probs", "-a", action="store_true", help="Include all class probabilities in output")
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: Input file does not exist: {input_path}")
        return

    try:
        res = predict_eeg(
            eeg_data=input_path,
            model_path=args.model_path,
            confidence_threshold=args.threshold,
            return_all_probabilities=args.all_probs
        )

        print("\n" + "=" * 45)
        print("     EEG IMAGINED SPEECH PREDICTION")
        print("=" * 45)
        print(f"Input File    : {input_path.name}")
        print(f"PREDICTED WORD: {res['word']}")
        print(f"Confidence    : {res['confidence'] * 100:.2f}%")
        print(f"Status        : {'UNCERTAIN / LOW CONFIDENCE' if res.get('is_uncertain') else 'CONFIDENT'}")
        if res.get('is_rest'):
            print("State         : REST / BACKGROUND")
        print("=" * 45)

        if args.all_probs and res.get("probabilities"):
            print("\nClass Probabilities:")
            for w, p in sorted(res["probabilities"].items(), key=lambda x: x[1], reverse=True):
                bar = "#" * int(p * 30)
                print(f"  {w:<12}: {p * 100:>5.1f}% | {bar}")
            print()

        # Output pure JSON for programmatic consumers if needed
        print("JSON Output:")
        print(json.dumps(res, indent=2))

    except Exception as e:
        print(f"\nPrediction failed: {e}")


if __name__ == "__main__":
    main()
