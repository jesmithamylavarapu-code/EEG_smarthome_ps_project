import os
import numpy as np
import scipy.io as sio

os.makedirs('data', exist_ok=True)

# Dataset specifications matching Home-Appliance dataset
fs = 500  # 500 Hz
n_channels = 31
duration_sec = 180  # 3 minutes of continuous recording
n_samples = fs * duration_sec

# 1. Generate realistic pink background EEG noise (1/f)
white = np.random.randn(n_channels, n_samples)
b_pink = np.array([0.049922035, -0.095993537, 0.050612699, -0.004408786])
a_pink = np.array([1.0, -2.494956002, 2.017265875, -0.522189400])
from scipy.signal import lfilter

signal = lfilter(b_pink, a_pink, white, axis=1) * 12.0  # ~10-15 uV noise

# 2. Embed standard P300 ERP Template (positive deflection peaking at 320 ms)
t_erp = np.linspace(0, 0.8, int(0.8 * fs))
p300_wave = 18.0 * np.exp(-(((t_erp - 0.32) / 0.08) ** 2))  # 18 uV peak

# Stronger response on parietal/central channels (Pz, Cz: indices 10 to 18)
channel_weights = np.ones((n_channels, 1)) * 0.2
channel_weights[10:20] = 1.0
erp_matrix = channel_weights @ p300_wave[np.newaxis, :]

# 3. Create Trial Sequence and Triggers
# Target appliance = 3 (Electric Light)
triggers = np.zeros(n_samples, dtype=np.int32)
target_appliance = 3

triggers[int(1.0 * fs)] = 11  # Block Start
triggers[int(2.0 * fs)] = target_appliance  # Target Identity
triggers[int(3.0 * fs)] = 12  # Stimulus Sequence Start

# Flash sequence: appliances 1 to 6 flash periodically
current_sample = int(4.0 * fs)
while current_sample + int(1.2 * fs) < n_samples:
  app_flash = np.random.choice([1, 2, 3, 4, 5, 6])
  triggers[current_sample] = app_flash

  # If target appliance flashes, inject P300 wave
  if app_flash == target_appliance:
    signal[:, current_sample : current_sample + len(t_erp)] += erp_matrix

  current_sample += int(0.625 * fs)  # Inter-stimulus interval

# 4. Save into standard MATLAB format expected by the pipeline
data_dict = {
    'Data': {
        'signal': signal,
        'trigger': triggers[np.newaxis, :],
    }
}

sio.savemat('data/sample_subject.mat', data_dict)
print('Dataset created successfully at data/sample_subject.mat')