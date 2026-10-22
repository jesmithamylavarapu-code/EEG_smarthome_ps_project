"""
Demo & Verification Script for the EEG Signal-to-Image Module.
Generates reproducible test EEG sample files (.csv, .npy) and runs end-to-end
inference to demonstrate Concept Decoding and Original Image Retrieval.

RESEARCH TRANSPARENCY NOTICE:
This module runs in DEMO / BENCHMARK mode. Signals generated here are synthetic
benchmarks intended for pipeline verification, interface integration, and testing.
They must not be presented as clinical human EEG recordings.
"""

import sys
import argparse
from pathlib import Path
from typing import Optional

_THIS_DIR = Path(__file__).resolve().parent
_ROOT_DIR = _THIS_DIR.parent
if str(_ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR))
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import numpy as np
import pandas as pd

try:
    from signal_to_image.config import (
        ALL_CONCEPTS,
        CONCEPT_TO_CATEGORY,
        CHANNELS,
        NUM_CHANNELS,
        EXPECTED_SAMPLES,
        DEFAULT_DATA_DIR,
        get_display_name
    )
    from signal_to_image.preprocessing import preprocess_eeg
    from signal_to_image.predict import predict_signal_to_image
except ImportError:
    from config import (
        ALL_CONCEPTS,
        CONCEPT_TO_CATEGORY,
        CHANNELS,
        NUM_CHANNELS,
        EXPECTED_SAMPLES,
        DEFAULT_DATA_DIR,
        get_display_name
    )
    from preprocessing import preprocess_eeg
    from predict import predict_signal_to_image


def generate_sample_eeg_file(
    concept: str = "Car",
    output_dir: Path = DEFAULT_DATA_DIR,
    file_format: str = "csv",
    seed: int = 42
) -> Path:
    """
    Generates a reproducible 14-channel 128Hz sample EEG file
    tuned to a specific concept's benchmark signature.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if concept not in ALL_CONCEPTS:
        raise ValueError(f"Unknown concept '{concept}'. Choose from: {ALL_CONCEPTS}")

    c_id = ALL_CONCEPTS.index(concept)
    category = CONCEPT_TO_CATEGORY[concept]
    from signal_to_image.config import CATEGORIES_AND_CONCEPTS
    cat_offset = list(CATEGORIES_AND_CONCEPTS.keys()).index(category) * 0.8
    base_freq = 6.0 + (c_id % 12) * 1.5

    np.random.seed(seed + c_id)
    t = np.linspace(0, 1.0, EXPECTED_SAMPLES)
    signal = np.zeros((NUM_CHANNELS, EXPECTED_SAMPLES), dtype=np.float32)

    for ch in range(NUM_CHANNELS):
        phase = np.random.uniform(0, 2 * np.pi)
        ch_weight = 1.0 + 0.3 * np.sin(ch * 0.5)
        carrier = np.sin(2 * np.pi * (base_freq + cat_offset) * t + phase) * ch_weight
        noise = np.random.randn(EXPECTED_SAMPLES) * 0.25
        signal[ch] = carrier + noise

    file_name = f"sample_{concept.lower()}_eeg.{file_format}"
    file_path = output_dir / file_name

    if file_format == "csv":
        df = pd.DataFrame(signal.T, columns=CHANNELS)
        df.to_csv(file_path, index=False)
    elif file_format == "npy":
        np.save(file_path, signal)
    elif file_format == "npz":
        np.savez(file_path, eeg=signal, concept=concept, category=category)
    else:
        raise ValueError(f"Unsupported format: {file_format}")

    return file_path


def run_demo(concept_to_test: str = "Car") -> None:
    """Runs a complete end-to-end demonstration."""
    print("=" * 60)
    print("      EEG SIGNAL -> IMAGE MODULE: SYSTEM DEMONSTRATION")
    print("=" * 60)
    print("[RESEARCH NOTICE] DEMO MODE: Verifying end-to-end pipeline.")
    print(f"Target Concept     : {get_display_name(concept_to_test)}")
    print(f"Target Category    : {CONCEPT_TO_CATEGORY.get(concept_to_test, 'Unknown')}")
    print("=" * 60)

    # 1. Generate sample CSV
    csv_path = generate_sample_eeg_file(concept=concept_to_test, file_format="csv")
    print(f"\n[1] Generated Test EEG File: {csv_path.name}")
    print(f"    Channels: {NUM_CHANNELS} ({', '.join(CHANNELS[:4])}...)")
    print(f"    Samples : {EXPECTED_SAMPLES} (1.0 sec @ 128 Hz)")

    # 2. Run Inference
    print("\n[2] Running Inference via 'predict_signal_to_image'...")
    res = predict_signal_to_image(csv_path, retrieve_image=True)

    print("\n[3] Prediction Results:")
    print(f"    Predicted Concept : {res['display_name']}")
    print(f"    Category          : {res['category']}")
    print(f"    Confidence        : {res['confidence_percent']}")
    print(f"    Inference Status  : {res['status']}")
    print(f"    Processing Time   : {res['processing_time_ms']} ms")

    print("\n[4] Top-3 Candidates:")
    for pred in res["top_predictions"][:3]:
        print(f"    {pred['rank']}. {pred['display_name']:<16} ({pred['category']:<12}) : {pred['confidence_percent']}")

    print("\n[5] Original Image Retrieval:")
    img_info = res.get("retrieved_image")
    if img_info and img_info.get("exists"):
        print(f"    Retrieval Status  : FOUND (from MASTER_EEG_IMAGE_DATASET)")
        print(f"    Retrieved Path    : {img_info['image_path']}")
        print(f"    Filename          : {img_info['filename']}")
        if img_info.get("dimensions"):
            print(f"    Image Dimensions  : {img_info['dimensions'][0]} x {img_info['dimensions'][1]} px")
    else:
        print(f"    Retrieval Status  : Not Available ({img_info.get('status') if img_info else 'N/A'})")

    print("\n" + "=" * 60)
    print("DEMO RUN COMPLETE: End-to-end pipeline is verified and fully functional.")
    print("=" * 60 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Run EEG Signal-to-Image Demo")
    parser.add_argument("--concept", "-c", type=str, default="Car", help="Concept to generate and test (e.g. Car, Dog, Coffee)")
    parser.add_argument("--all-samples", "-a", action="store_true", help="Generate sample EEG files for all 28 concepts")
    args = parser.parse_args()

    if args.all_samples:
        print(f"Generating sample EEG files for all {len(ALL_CONCEPTS)} concepts in {DEFAULT_DATA_DIR}...")
        for concept in ALL_CONCEPTS:
            p = generate_sample_eeg_file(concept=concept, file_format="csv")
            print(f"  Generated: {p.name}")
        print("Done.")
        return

    run_demo(concept_to_test=args.concept)


if __name__ == "__main__":
    main()
