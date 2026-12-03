# NeuroHome: Multimodal Assistive Brain-Computer Interface (BCI)

NeuroHome integrates three EEG assistive paradigms and hardware control layers into a unified FastAPI + web dashboard (`server.py` / `imagined_speech/app.py`):

1. **P300 Smart Home Appliance Controller** (`#pageP300`): Visual oddball simulation, Microphone / Hands-Free Voice Control, **Multi-Format EEG File Upload & Classification**, confirmation-gated actuation, and emergency `HELP` buzzer.
2. **Imagined Speech (EEG → Text)** (`#pageSpeech`): 8-class communication decoder (`HELP`, `BATH`, `PAIN`, `THANK YOU`, `HUNGER`, `NO`, `THIRST`, `YES`) on 14-channel 128 Hz EEGIS data.
3. **Thought-to-Image (EEG → Image)** (`#pageImage`): Concept LSTM decoder + deterministic image retrieval from `MASTER_EEG_IMAGE_DATASET`.
4. **Hardware Abstraction Layer (`hal_controller.py`)**: Runs in **Simulation Mode** (Virtual GPIO relays) by default and supports optional **ESP32 Serial** control.

---

## 1. How to Run the Application

Activate the virtual environment (`eeg_env`) and launch the FastAPI gateway:

```powershell
cd C:\EEG_SmartHome
.\eeg_env\Scripts\python.exe server.py
```

Open your browser to `http://localhost:8000` and select the **P300 Smart Home** tab.

---

## 2. How to Upload EEG Files

1. Open the **P300 Smart Home** section.
2. Click the **`📤 Upload EEG`** button immediately beside **`🎙️ Mic ON`**.
3. Select an EEG recording from your computer (e.g., any of the five held-out `.edf` files in `sample_eeg/`).
4. Optionally choose the classification model (`Five-Appliance xDAWN+sLDA (69-Subject)` default, `PyraConvTNet`, `EEG-TCNet + LSTM`, or `xDAWN + sLDA`) or supply a custom sampling rate (`Hz`) for headerless CSV/MAT files.
5. View the uploaded filename, progress bar, extracted metadata (channels, sampling rate, duration, channel adaptation), predicted appliance, and **uncalibrated model score** in the **Matched Target** box.
6. Confirm the intended action (`Turn ON`, `Turn OFF`, `LOCK`, `UNLOCK`, or `Cancel`) when prompted. Unconfirmed or low-confidence predictions never actuate hardware automatically.

---

## 3. Supported EEG File Formats

Implemented in `p300_eeg_loader.py`:

| Format | Extension | Reader | Metadata & Notes |
| :--- | :---: | :--- | :--- |
| EDF / EDF+ | `.edf` | `mne.io.read_raw_edf` | Reads channels, sampling rate, and TAL annotations automatically. |
| BDF / BDF+ | `.bdf` | `mne.io.read_raw_bdf` | Reads 24-bit BioSemi recordings and TAL annotations. |
| EEGLAB SET | `.set` | `mne.io.read_raw_eeglab` | Reads continuous EEGLAB structures and `EEG.event` markers. |
| Neuromag FIF | `.fif` | `mne.io.read_raw_fif` | Reads MNE FIF recordings and `Annotations` / `STIM` channels. |
| MATLAB | `.mat` | `scipy.io.loadmat` | Supports `Data.signal`/`Data.trigger`, `jml226` `sig_vec`/`sig`/`trig`, or `signal`/`eeg`/`data` + `trigger`/`fs`. |
| CSV | `.csv` | `pandas.read_csv` | Supports 10-20 channel headers, optional `time` and `trigger`/`event` columns, and `# sfreq: <Hz>` comment metadata. |

### Channel Adaptation (16, 24, 31, 32, 64 Channels)
- Non-EEG auxiliary channels (`EOG`, `ECG`, `EMG`, `EARL`, `EARR`, `STIM`, `Status`) are excluded automatically.
- **24-channel Five-Appliance model (`five_appliance`)**: Anatomically selects `COMMON_24_CHANNELS` (`FP1..O2`) from 24/31/32/64-channel recordings, or projects partial 10-20 montages (>= 14 sites) via spherical-spline interpolation.
- **31-channel Oddball P300 models**: Anatomically selects canonical 31 channels from 32/64-channel recordings, or projects 16-channel montages (>= 14 known 10-20 sites) via **MNE spherical-spline spatial interpolation**.
- Arbitrary documents (`.pdf`, `.png`, `.jpg`, `.zip`), empty files, NaN/Inf signals, flatlines, and invalid sampling rates (`< 64 Hz` or `> 8192 Hz`) are rejected with clear errors.

---

## 4. EEG Processing & Classification Workflow

Implemented in `p300_pipeline.py` and `five_appliance_pipeline.py`:

1. **File Loading & Validation**: Extracts signals (in µV), sampling frequency, channel names/types, and stimulus markers (`11/12/13` block markers and `1..6` stimulus markers).
2. **Paradigm Check**: Verifies stimulus-locked Smart Home flash triggers. Recordings without appliance markers (e.g., `Data/physionet_s01_rc01.edf` P300 character speller) return **`INCONCLUSIVE`** instead of a false prediction.
3. **Preprocessing**: Zero-phase 4th-order Butterworth bandpass (`0.5–15.0 Hz`), resampling to `125 Hz`, epoch extraction (`-100 ms` to `+700 ms`, `100` timepoints), pre-stimulus baseline correction (`-100 ms` to `0 ms`), and per-epoch/per-channel standardization.
4. **Model Inference**: By default (`five_appliance`), scores epochs using the 69-participant cross-subject `xDAWN + sLDA` 5-class classifier (`models/five_appliance/xdawn_5class.pkl`) across `AC`, `BLUETOOTH SPEAKER`, `DOOR LOCK`, `ELECTRIC LIGHT`, and `TELEVISION` (with optional single-subject oddball P300 models `PyraConvTNet`, `EEG-TCNet + LSTM`, and `xDAWN + sLDA`).
5. **Voice & Confirmation**: Announces `"<Appliance> selected"` via `audio_service.py` and requests explicit user confirmation before Virtual HAL / ESP32 execution.

---

## 5. Model Training Instructions

To download and train the **69-participant 5-appliance cross-subject pipeline** (`AC`, `Bluetooth Speaker`, `Door Lock`, `Electric Light`, `Television`):

```powershell
.\eeg_env\Scripts\python.exe download_five_appliance_dataset.py
.\eeg_env\Scripts\python.exe five_appliance_pipeline.py
```

Saved artifacts in `models/five_appliance/`:
- `models/five_appliance/xdawn_5class.pkl` (selected model)
- `models/five_appliance/pyraconvtnet_5class.pt`
- `models/five_appliance/eegtcnet_5class.pt`
- `models/five_appliance/config.json`
- `models/five_appliance/evaluation_report.json`

To retrain and evaluate the three **oddball P300 binary target-vs-nontarget models** (`PyraConvTNet`, `EEG-TCNet + LSTM`, `xDAWN + sLDA`):

```powershell
.\eeg_env\Scripts\python.exe p300_pipeline.py
```

Saved artifacts in `models/`:
- `models/p300_pyraconvtnet.pt`
- `models/p300_eegtcnet.pt`
- `models/p300_xdawn_slda.pkl`
- `models/p300_label_mapping.json`
- `models/p300_eval_metrics.json`

---

## 6. Sample EEG Recordings

Generate all five sample EDF+ recordings from **unseen held-out test participants** of `jml226/Home-Appliance-Control-Dataset`:

```powershell
.\eeg_env\Scripts\python.exe generate_sample_eeg.py
```

See [sample_eeg/README.md](sample_eeg/README.md) for full provenance and metrics:
- `sample_eeg/sample_AC.edf` (24 ch, 500 Hz, held-out `AirConditioner/Dat_sub1`) → **Air Conditioner**
- `sample_eeg/sample_SPEAKER.edf` (31 ch, 500 Hz, held-out `BluetoothSpeaker/Dat_sub04`) → **Bluetooth Speaker**
- `sample_eeg/sample_DOOR_LOCK.edf` (31 ch, 500 Hz, held-out `Doorlock/Dat_sub03`) → **Door Lock**
- `sample_eeg/sample_LIGHT.edf` (31 ch, 500 Hz, held-out `ElectricLight/Dat_sub02`) → **Electric Light**
- `sample_eeg/sample_TV.edf` (31 ch, 500 Hz, held-out `TV/Dat_sub18`) → **Television**

---

## 7. Running End-to-End Tests

```powershell
.\eeg_env\Scripts\python.exe -m unittest tests/test_p300_upload_pipeline.py -v
```
