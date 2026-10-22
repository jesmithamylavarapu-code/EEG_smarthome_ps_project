import os
import urllib.request
import mne
import numpy as np
from model1_baseline import run_baseline_model

os.makedirs("data", exist_ok=True)
edf_path = os.path.join("data", "physionet_s01_rc01.edf")

# 1. Download with proper headers and buffer chunks
if not os.path.exists(edf_path) or os.path.getsize(edf_path) < 1000000:
    print("Downloading PhysioNet ERPBCI recording (Subject 01, Run 01)...")
    url = "https://physionet.org/files/erpbci/1.0.0/s01/rc01.edf"
    req = urllib.request.Request(
        url, 
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
    )
    with urllib.request.urlopen(req) as resp, open(edf_path, "wb") as f:
        total = int(resp.headers.get("Content-Length", 0))
        downloaded = 0
        while chunk := resp.read(1024 * 64):
            f.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = int(downloaded * 100 / total)
                print(f"\rProgress: {pct}% [{downloaded // (1024*1024)} MB / {total // (1024*1024)} MB]", end="")
    print("\nDownload complete.")

# 2. Read raw EDF
print("\n[1/4] Reading EDF raw recording...")
raw = mne.io.read_raw_edf(edf_path, preload=True, verbose=False)

# 3. Bandpass filter 0.5 Hz - 15 Hz
print("[2/4] Applying 0.5 - 15 Hz bandpass filter...")
raw.filter(l_freq=0.5, h_freq=15.0, fir_design="firwin", verbose=False)

# 4. Extract annotations & events
print("[3/4] Extracting event markers and trial epochs...")
events, event_dict = mne.events_from_annotations(raw, verbose=False)
print("  Detected Event Codes:", event_dict)

# Select first 31 EEG channels to match the Home-Appliance pipeline
raw.pick(raw.ch_names[:31])

# Slice epochs: -100 ms to +700 ms around triggers
epochs = mne.Epochs(
    raw, 
    events, 
    tmin=-0.1, 
    tmax=0.7, 
    baseline=(-0.1, 0.0), 
    preload=True, 
    verbose=False
)
epochs.resample(125, verbose=False)

# Extract epoch array: (N_trials, 31 channels, 100 timepoints)
X = epochs.get_data()

# Binary classification: Oddball target events vs Standard flashes
event_ids = epochs.events[:, 2]
target_code = max(event_dict.values())
y = np.array([1 if code == target_code else 0 for code in event_ids])

print(f"[4/4] Extraction complete: {X.shape[0]} trials (Channels: {X.shape[1]}, Timepoints: {X.shape[2]})")
print(f"  Class Distribution: Targets = {np.sum(y == 1)}, Non-Targets = {np.sum(y == 0)}\n")

# 5. Evaluate on Model 1 (xDAWN + sLDA)
print("=" * 60)
print("    BENCHMARKING MODEL 1 ON PHYSIONET DATASET")
print("=" * 60)
pipeline = run_baseline_model(X, y)