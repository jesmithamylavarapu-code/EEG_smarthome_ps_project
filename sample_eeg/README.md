# Sample EEG Recordings (`sample_eeg/`)

All five sample EDF+ recordings below are extracted from **unseen held-out test participants** of `jml226/Home-Appliance-Control-Dataset` (`datasets/home_appliance_control/`). None of these participants were included in training or cross-validation of the five-appliance model (`models/five_appliance/`).

## 1. Five Appliance Sample Files

| File | Expected Appliance | Held-Out Source Participant | Source MAT | Channels | Fs | Model Prediction | Uncalibrated Score |
| :--- | :--- | :--- | :--- | :---: | :---: | :--- | :---: |
| `sample_AC.edf` | **Air Conditioner** | Dat_sub1 (Held-out Test Subject, AirConditioner) | `datasets\home_appliance_control\AirConditioner\Dat_sub1\sub1_Testing1.mat` | 24 | 500 Hz | `AC` | `100.0%` |
| `sample_SPEAKER.edf` | **Bluetooth Speaker** | Dat_sub04 (Held-out Test Subject, BluetoothSpeaker) | `datasets\home_appliance_control\BluetoothSpeaker\Dat_sub04\sub04_Testing17.mat` | 31 | 500 Hz | `BLUETOOTH SPEAKER` | `70.2%` |
| `sample_DOOR_LOCK.edf` | **Door Lock** | Dat_sub03 (Held-out Test Subject, Doorlock) | `datasets\home_appliance_control\Doorlock\Dat_sub03\sub03_Testing3.mat` | 31 | 500 Hz | `DOOR LOCK` | `91.6%` |
| `sample_LIGHT.edf` | **Electric Light** | Dat_sub02 (Held-out Test Subject, ElectricLight) | `datasets\home_appliance_control\ElectricLight\Dat_sub02\sub02_Testing21.mat` | 31 | 500 Hz | `ELECTRIC LIGHT` | `48.6%` |
| `sample_TV.edf` | **Television** | Dat_sub18 (Held-out Test Subject, TV) | `datasets\home_appliance_control\TV\Dat_sub18\sub18_Testing3.mat` | 31 | 500 Hz | `TELEVISION` | `87.6%` |

## 2. Conversion & Integrity Details
- **Channels & Sampling Rate:** Preserves original `500 Hz` sampling rate and standard 10-20 electrode labels (`24` EEG channels for `sample_AC.edf`; `31` EEG channels for `sample_SPEAKER.edf`, `sample_DOOR_LOCK.edf`, `sample_LIGHT.edf`, and `sample_TV.edf`).
- **Signal Preservation:** Constant per-channel DC offset (`mean`) was subtracted prior to 16-bit EDF+ quantization so large raw amplifier offsets do not quantize out the microvolt EEG oscillations; the `0.5–15.0 Hz` bandpass filter removes DC identically on both raw `.mat` and `.edf`.
- **Generic Stimulus Annotations:** Only numeric block/stimulus markers (`BLOCK_START_11`, `STIM_START_12`, `BLOCK_END_13`, `STIM_1..6`) are stored in EDF+ TAL annotations—**no appliance names are embedded**, so predictions come strictly from EEG signal classification.
- **Note on Safety Threshold:** With 5 classes (20% random chance), held-out predictions on `sample_SPEAKER.edf` (`69.7%`) and `sample_LIGHT.edf` (`48.4%`) fall below the default `70%` safety confirmation gate; the UI displays the prediction and safely flags low-confidence actuation unless threshold is adjusted in Settings.
