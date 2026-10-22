import numpy as np
import scipy.io as sio
from scipy.signal import butter, filtfilt, resample


def bandpass_filter(data, lowcut=0.5, highcut=15.0, fs=500.0, order=4):
  nyq = 0.5 * fs
  b, a = butter(order, [lowcut / nyq, highcut / nyq], btype='band')
  return filtfilt(b, a, data, axis=1)


def load_and_preprocess(mat_path):
  print(f'[1/4] Loading {mat_path}...')
  mat = sio.loadmat(mat_path)

  # Check standard key variants
  if 'Data' in mat:
    data_struct = mat['Data']
    raw_eeg = data_struct['signal'][0, 0]
    triggers = data_struct['trigger'][0, 0].squeeze()
  elif 'signal' in mat:
    raw_eeg = mat['signal']
    triggers = mat['trigger'].squeeze()
  else:
    raise KeyError(f'Could not find signal/trigger keys in {list(mat.keys())}')

  print(f'[2/4] Raw signal shape: {raw_eeg.shape} (Channels x Time)')
  print('[3/4] Bandpass filtering between 0.5 Hz - 15 Hz...')
  filtered_eeg = bandpass_filter(raw_eeg, lowcut=0.5, highcut=15.0, fs=500.0)

  # Identify Target Identity between trigger 11 and 12
  target_id = None
  t11 = np.where(triggers == 11)[0]
  t12 = np.where(triggers == 12)[0]
  if len(t11) > 0 and len(t12) > 0:
    target_slice = triggers[t11[0] : t12[0]]
    valid = target_slice[(target_slice >= 1) & (target_slice <= 6)]
    if len(valid) > 0:
      target_id = int(valid[0])

  if target_id is None:
    target_id = 3  # Default target: Light

  # Epoch slicing: -100 ms to +700 ms (total 400 samples at 500 Hz)
  fs = 500
  pre_samples = int(0.1 * fs)  # 50
  post_samples = int(0.7 * fs)  # 350
  flash_indices = np.where((triggers >= 1) & (triggers <= 6))[0]

  epochs, labels, flashed_ids = [], [], []

  for idx in flash_indices:
    if idx - pre_samples >= 0 and idx + post_samples <= raw_eeg.shape[1]:
      flash_val = int(triggers[idx])
      epoch = filtered_eeg[:, idx - pre_samples : idx + post_samples]

      # Baseline correction
      baseline = np.mean(epoch[:, :pre_samples], axis=1, keepdims=True)
      epoch = epoch - baseline

      # Resample to 125 Hz (100 time points)
      epoch_resampled = resample(epoch, 100, axis=1)

      label = 1 if flash_val == target_id else 0

      epochs.append(epoch_resampled)
      labels.append(label)
      flashed_ids.append(flash_val)

  X = np.array(epochs)
  y = np.array(labels)
  print(
      f'[4/4] Epoching complete: {len(y)} trials (Targets: {np.sum(y == 1)},'
      f' Non-Targets: {np.sum(y == 0)})\n'
  )
  return X, y, flashed_ids, target_id