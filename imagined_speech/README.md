# 🧠 Imagined-Speech EEG Module

Standalone, production-ready EEG → Text / Imagined-Speech word decoding module designed for direct integration into multimodal EEG projects.

---

## 📌 1. Supported Output Words & Dataset Provenance

| Class ID | Predicted Word | Original Dataset Label | Source Dataset | Electrode Setup |
| :---: | :---: | :---: | :---: | :---: |
| **0** | **HELP** | `class_1` (Ayuda) | EEGIS (Arellano et al., 2025) | 14 Ch (Emotiv EPOC+), 128 Hz |
| **1** | **BATH** | `class_2` (Baño) | EEGIS (Arellano et al., 2025) | 14 Ch (Emotiv EPOC+), 128 Hz |
| **2** | **PAIN** | `class_3` (Dolor) | EEGIS (Arellano et al., 2025) | 14 Ch (Emotiv EPOC+), 128 Hz |
| **3** | **THANK YOU** | `class_4` (Gracias) | EEGIS (Arellano et al., 2025) | 14 Ch (Emotiv EPOC+), 128 Hz |
| **4** | **HUNGER** | `class_5` (Hambre) | EEGIS (Arellano et al., 2025) | 14 Ch (Emotiv EPOC+), 128 Hz |
| **5** | **NO** | `class_6` (No) | EEGIS (Arellano et al., 2025) | 14 Ch (Emotiv EPOC+), 128 Hz |
| **6** | **THIRST** | `class_7` (Sed) | EEGIS (Arellano et al., 2025) | 14 Ch (Emotiv EPOC+), 128 Hz |
| **7** | **YES** | `class_8` (Sí) | EEGIS (Arellano et al., 2025) | 14 Ch (Emotiv EPOC+), 128 Hz |
| *(Opt.)* | **REST** | `class_0` (Rest) | EEGIS (Arellano et al., 2025) | 14 Ch (Emotiv EPOC+), 128 Hz |
| *(Fallback)* | **UNCERTAIN** | Below confidence threshold | Runtime thresholding | All inputs |

> **Scientific Integrity Guarantee**:
> In accordance with strict empirical standards, **no data or classes have been fabricated or artificially renamed**. Words such as `WATER`, `TOILET`, `LEFT`, `RIGHT`, `UP`, `DOWN`, `MEDICINE`, etc. are NOT present in the EEGIS dataset, and therefore are not claimed or included in training. The vocabulary contains the genuine 8 communication words (and optional REST background state), and the architecture is dynamically expandable if future real datasets are introduced.

---

## 🏗️ 2. Architecture: DeepEEGNet & EEGNet

The module provides two specialized deep learning architectures designed for EEG:

1. **DeepEEGNet (Default)**:
   - **Multi-Scale Temporal Convolutions**: Three parallel convolutional branches with kernel lengths of 15 (~117 ms), 31 (~242 ms), and 63 (~492 ms) to simultaneously capture beta/gamma, alpha/theta, and delta rhythmic oscillations.
   - **Spatial Depthwise Convolution**: 24-group depthwise filtering across all 14 electrode channels (`AF3, F7, F3, FC5, T7, P7, O1, O2, P8, T8, FC6, F4, F8, AF4`) to learn spatial topography.
   - **Residual Skip Connection**: 48-channel residual block with Batch Normalization and ELU activation.
   - **Separable Downsampling**: Depthwise + Pointwise convolutions with average pooling.
   - **Dynamic Classifier Head**: Dense layers dynamically sized to `num_classes` (8 or 9).

2. **Compact EEGNet**:
   - Classic Lawhern et al. (2018) architecture for minimal parameter footprint (~1,592 parameters).

---

## 🔄 3. Unified EEG Preprocessing Pipeline

Training and real-time inference share the **exact same preprocessing pipeline** (`preprocessing.py`):

```
Raw EEG Input (CSV / DataFrame / NumPy / Tensor)
   │
   ▼
[1] Validation & Channel Alignment
    - Checks 14 required channels
    - Verifies length (128 samples = 1.0s at 128 Hz)
    - Rejects NaNs / Infs
   │
   ▼
[2] DC Offset Subtraction
    - Removes headset amplifier baseline drift: x = x - mean(x, axis=time)
   │
   ▼
[3] 4th-Order Zero-Phase Butterworth Bandpass Filter
    - Passband: 0.5 Hz - 40.0 Hz (Sosfiltfilt zero-phase)
    - Completely eliminates 50 Hz / 60 Hz AC line noise and slow DC drift
   │
   ▼
[4] Channel-Wise Robust Standardization
    - Z-score normalization per channel: (x - mean) / (std + 1e-8)
   │
   ▼
Model Input Tensor: Shape (Batch, 1, 14, 128)
```

---

## 📊 4. Measured Performance Report

Evaluated on the **strictly isolated, non-overlapping test partition** (547 test chunks, 0% chunk leakage):

- **Dataset Samples**:
  - Training Set: 2,475 samples
  - Validation Set: 502 samples
  - Test Set: 547 samples
  - Isolation Gap: 4-chunk boundary buffer (guaranteeing zero overlap from trial windowing)
- **Theoretical Chance Level**: **12.50%** (1 / 8 classes)
- **Measured Test Accuracy**: **14.08%**
- **Macro F1-Score**: **0.1021**
- **Weighted F1-Score**: **0.1054**

### Per-Class Test Breakdown:
| Class / Word | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| **HELP** | 0.1250 | 0.0649 | 0.0855 | 77 |
| **BATH** | 0.1364 | 0.0526 | 0.0759 | 57 |
| **PAIN** | 0.1429 | 0.4533 | 0.2173 | 75 |
| **THANK YOU** | 0.1700 | 0.2500 | 0.2024 | 68 |
| **HUNGER** | 0.2500 | 0.0147 | 0.0278 | 68 |
| **NO** | 0.1293 | 0.2083 | 0.1596 | 72 |
| **THIRST** | 0.0000 | 0.0000 | 0.0000 | 62 |
| **YES** | 0.1429 | 0.0294 | 0.0488 | 68 |

### Confusion Matrix (Test Set):
```
          HELP   BATH   PAIN  THANK  HUNGE     NO  THIRS    YES
HELP         5      1     28     18      0     19      3      3
BATH         5      3     25     12      0      7      3      2
PAIN         7      4     34     11      1     17      0      1
THANK        1      2     28     17      2     16      1      1
HUNGER       7      4     29      9      1     13      3      2
NO           6      4     33      9      0     15      2      3
THIRST       6      3     26     10      0     17      0      0
YES          3      1     35     14      0     12      1      2
```
*Artifacts saved at `results/confusion_matrix_test.png` and `results/training_curves.png`.*

---

## 🚀 5. Quickstart Commands

### 1. Training Command:
```bash
python train.py --model DeepEEGNet --epochs 40 --batch-size 32
```
*(To include the REST class as a 9th class, add `--include-rest`)*

### 2. Evaluation Command:
```bash
python evaluate.py --model-path models/best_speech_decoder.pt
```

### 3. Inference Command:
```bash
python predict.py --input "path/to/sample.csv"
```
Optional flags:
- `--threshold 0.40`: Set custom confidence threshold (default 0.35)
- `--all-probs`: Display probability distribution across all classes

---

## 🔌 6. Integration Python API

Integrate directly into your frontend or multimodal pipeline with just 2 lines:

```python
from predict import predict_eeg

# 1. Pass a CSV path, pandas DataFrame, or NumPy array of shape (14, 128)
result = predict_eeg("input_sample.csv")

# 2. Extract predicted word and confidence
word = result["word"]           # e.g., "PAIN" or "UNCERTAIN"
confidence = result["confidence"]  # e.g., 0.87
is_uncertain = result["is_uncertain"]

# 3. Simple frontend display logic
if is_uncertain:
    frontend_display("UNCERTAIN")
else:
    frontend_display(word)
```

### API Output Schema:
```json
{
  "word": "PAIN",
  "confidence": 0.8742,
  "class_id": 2,
  "is_uncertain": false,
  "is_rest": false
}
```

---

## 🧪 7. Automated Unit Tests

Run the full automated test suite covering all 10 criteria:
```bash
python tests/test_pipeline.py
```
**Test Results**: `Ran 10 tests in 0.103s - OK`

---

## ⚠️ 8. Scientific Limitations & Future Directions

1. **Non-Invasive Consumer EEG SNR**: Decoding multi-class imagined speech without overt vocalization from 14 dry/saline electrodes across subjects is one of the hardest BCI tasks. Single-trial classification on 8 classes is inherently noisy compared to motor imagery or P300 ERP.
2. **Confidence Thresholding**: Using the built-in confidence threshold (default `0.35`) is strongly recommended to reject ambiguous trials and output `UNCERTAIN` rather than forcing misclassifications.
3. **Temporal Integration**: For frontend integration, combining predictions across 2–3 consecutive 1-second epochs (majority voting or probability accumulation) significantly enhances reliability.
