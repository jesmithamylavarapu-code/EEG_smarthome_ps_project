# 🧠 EEG Signal → Visual Concept Decoding & Original Image Retrieval Module

A modular, research-oriented Brain-Computer Interface (BCI) backend engine designed for **visual concept decoding from 14-channel EEG signals and original image retrieval** from `MASTER_EEG_IMAGE_DATASET`.

---

## 📌 System Workflow

```text
       ┌────────────────────────────────────────────────────────┐
       │   EEG SIGNAL INPUT (EDF / CSV / NPY / NPZ)             │
       │   14 Channels (Emotiv EPOC+ 10-20 system: AF3...AF4)   │
       └──────────────────────────┬─────────────────────────────┘
                                  │
                                  ▼
       ┌────────────────────────────────────────────────────────┐
       │   EEG PREPROCESSING & CONDITIONING                     │
       │   - Channel verification & layout alignment            │
       │   - 0.5 - 40.0 Hz Zero-Phase Butterworth Bandpass      │
       │   - 50 Hz Powerline Notch Filter                       │
       │   - Channel-wise Z-Score Normalization                 │
       │   - 1-Second Windowing (128 samples @ 128 Hz)          │
       └──────────────────────────┬─────────────────────────────┘
                                  │
                                  ▼
       ┌────────────────────────────────────────────────────────┐
       │   EEG DEEP LEARNING MODEL (EEGConceptDecoder)          │
       │   - 1D Temporal Convolutional Waveform Feature Layers  │
       │   - 2-Layer Bidirectional LSTM Sequential Dynamics     │
       │   - Temporal Pooling (Mean + Max)                      │
       │   - 128-Dimensional Latent Concept Embedding           │
       │   - 28-Class Dense Classification Head                 │
       └──────────────────────────┬─────────────────────────────┘
                                  │
                                  ▼
       ┌────────────────────────────────────────────────────────┐
       │   CONCEPT PREDICTION & CONFIDENCE CALIBRATION          │
       │   - Softmax Probabilities over 28 Classes              │
       │   - Top-3 Candidates with Ranking & Probabilities      │
       │   - Confidence Threshold Verification (e.g. 25%)       │
       │     └─ If Low Confidence: Returns "UNCERTAIN"          │
       └──────────────────────────┬─────────────────────────────┘
                                  │
                                  ▼
       ┌────────────────────────────────────────────────────────┐
       │   CONCEPT -> ORIGINAL IMAGE RETRIEVAL                  │
       │   Query: MASTER_EEG_IMAGE_DATASET/{Category}/{Concept} │
       │   - Validates physical file existence on disk          │
       │   - Cross-references metadata.csv for provenance       │
       │   - Resolves image dimensions and path                 │
       └──────────────────────────┬─────────────────────────────┘
                                  │
                                  ▼
       ┌────────────────────────────────────────────────────────┐
       │   STRUCTURED INFERENCE OUTPUT                          │
       │   - Predicted Concept & Category                       │
       │   - Confidence Score & Top-3 Candidates                │
       │   - Retrieved Verified Original Image File             │
       │   - Processing Time (typically < 50 ms)                │
       └────────────────────────────────────────────────────────┘
```

---

## 🔬 Scientific Distinction: Image Retrieval vs. Image Generation

* **What this module does**: **EEG-Based Visual Concept Decoding & Original Image Retrieval**. It identifies which predefined concept the participant viewed or visualized and retrieves the verified, original stimulus image that was shown to subjects.
* **What this module does NOT do**: It does **NOT** synthesize artificial images via GAN/diffusion, and does **NOT** claim to read arbitrary thoughts or perform "mind reading".

---

## 📂 Supported Categories & 28 Concepts

The module supports **exactly 28 visual concepts across 6 semantic categories**:

| Category | Concepts (28 total) | Status in Dataset |
| :--- | :--- | :---: |
| **Animals (4)** | `Dog`, `Bird`, `Fish`, `Cat` | Verified (Images Present) |
| **Vehicles (4)** | `Car`, `Bicycle`, `Bus`, `Motorcycle` | Verified (Images Present) |
| **Home (5)** | `Chair`, `Cup`, `Lamp`, `Sofa`, `Door` | Verified (Images Present) |
| **Personal Objects (3)** | `Watch`, `Phone`, `Scissors` | Verified (Images Present) |
| **Food (10)** | `Apple`, `Banana`, `Hamburger`, `French_Fries`, `Chocolate`, `Ice_Cream`, `Potato_Chips`, `Sandwich`, `Pistachios`, `Orange` | 9 Verified / `Potato_Chips` Pending |
| **Drinks (2)** | `Coffee`, `Orange_Juice` | 1 Verified / `Orange_Juice` Pending |

> [!NOTE]
> Per `DATASET_VERIFICATION.txt`, 26 concepts have verified original images in `MASTER_EEG_IMAGE_DATASET`. The system gracefully handles the 2 pending concepts (`Potato_Chips`, `Orange_Juice`) by returning `status: IMAGE_UNAVAILABLE` without crashing or forcing an incorrect image.

---

## 🔍 Inspection of the Base Repository (`prajwalsingh/EEG2Image`)

| Component | In `EEG2Image` | In Our Signal-to-Image Module | Rationale |
| :--- | :--- | :--- | :--- |
| **Architecture** | TensorFlow 2 / TF-Addons `TripleNet` | PyTorch 2.14 `EEGConceptDecoder` | Compatible with Python 3.13; modern modular PyTorch pipeline. |
| **Feature Extractor** | Sequential 2-layer LSTM + Dense Embedding | Conv1D + 2-layer BiLSTM + Latent Projection Head | Reused core sequential LSTM principle while adding 1D Conv for multi-channel temporal filtering. |
| **Output Task** | Conditional DCGAN for 128x128 image generation | 28-Class Concept Classifier + Original Image Retrieval | Requirement is to retrieve verified original images from `MASTER_EEG_IMAGE_DATASET`, avoiding artificial hallucinations. |
| **Channel Layout** | 14 EEG Channels | 14 Channels (Emotiv EPOC layout: `AF3..AF4`) | Fully maintained. |
| **Data Formats** | Proprietary Pickle file (`data.pkl`) | EDF, CSV, NPY, NPZ | Broad compatibility for real-world BCI devices. |

---

## 🚀 Quickstart & Usage

### 1. Python API

```python
from signal_to_image import predict_signal_to_image, retrieve_image_for_concept

# 1. Run inference on an EEG file (CSV, NPY, NPZ, or EDF)
result = predict_signal_to_image("signal_to_image/data/sample_car_eeg.csv")

print("Predicted Concept :", result["display_name"])     # e.g. "Car"
print("Category          :", result["category"])         # e.g. "Vehicles"
print("Confidence        :", result["confidence_percent"]) # e.g. "87.4%"
print("Inference Status  :", result["status"])             # "CONFIDENT" or "UNCERTAIN"

# 2. Inspect the retrieved original image
if result["retrieved_image"] and result["retrieved_image"]["exists"]:
    print("Retrieved Image  :", result["retrieved_image"]["image_path"])
    print("Image Dimensions :", result["retrieved_image"]["dimensions"])  # [500, 500]

# 3. Direct Concept Retrieval
img_info = retrieve_image_for_concept("Coffee")
print(img_info["image_path"])
```

### 2. Command Line Interface (CLI)

```bash
# Run prediction on an EEG CSV file
python signal_to_image/predict.py -i signal_to_image/data/sample_car_eeg.csv

# Run with custom confidence threshold and top-5 candidates
python signal_to_image/predict.py -i signal_to_image/data/sample_car_eeg.csv -t 0.20 -k 5

# Output pure JSON for API consumers
python signal_to_image/predict.py -i signal_to_image/data/sample_car_eeg.csv -j
```

### 3. Dataset Validation Utility

```bash
python signal_to_image/dataset_validator.py
```
Validates all 6 categories, 28 concept directories, image availability, and metadata integrity.

### 4. Interactive Demo & Verification

```bash
# Run full demonstration on a specific concept
python -m signal_to_image.demo --concept Car

# Generate benchmark sample EEG files for all 28 concepts
python -m signal_to_image.demo --all-samples
```

### 5. Automated Unit Tests

```bash
python -m unittest signal_to_image/tests/test_signal_to_image.py -v
```
All 11 tests pass in ~0.2s covering dataset structure, image retrieval, preprocessing, error rejection, model forward pass, and confidence thresholding.

---

## 🛠️ Module Structure

```text
signal_to_image/
├── __init__.py                # Package exports
├── config.py                  # Concept mappings, paths, filter parameters
├── dataset_validator.py       # MASTER_EEG_IMAGE_DATASET verification CLI
├── preprocessing.py           # Multi-format EEG loader, Butterworth filters, normalization
├── model.py                   # EEGConceptDecoder (Conv1D + BiLSTM + Latent Embedding)
├── retrieval.py               # Original Image Retrieval Engine
├── predict.py                 # Core inference API & CLI
├── train.py                   # Modular training pipeline
├── evaluate.py                # Evaluation metrics engine
├── demo.py                    # Demonstration and test signal generator
├── models/
│   ├── eeg_concept_lstm.pt    # Trained model checkpoint
│   ├── label_mapping.json     # Concept ID <-> Name <-> Category mapping
│   └── preprocessing_config.json # Preprocessing parameters documentation
├── data/                      # Sample EEG files for testing
├── results/                   # Evaluation metrics & reports
├── tests/
│   └── test_signal_to_image.py # 11-step unit test suite
└── README.md                  # Module documentation
```
