import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset


class DeepConvBlock(nn.Module):  #[cite: 1]

  def __init__(self, in_chan, out_chan, n_electrodes=31, pool_size=2):
    super().__init__()
    self.net = nn.Sequential(
        nn.Conv2d(
            in_chan, out_chan, kernel_size=(1, 5), padding=(0, 2), bias=False
        ),  #[cite: 1]
        nn.Conv2d(
            out_chan, out_chan, kernel_size=(n_electrodes, 1), bias=False
        ),  #[cite: 1]
        nn.BatchNorm2d(out_chan),  #[cite: 1]
        nn.ELU(),  #[cite: 1]
        nn.AvgPool2d(kernel_size=(1, pool_size)),  #[cite: 1]
        nn.Dropout(0.3),
    )

  def forward(self, x):
    return self.net(x)


class PyraConvTNet(nn.Module):  #[cite: 1]

  def __init__(self, n_channels=31, n_classes=2):
    super().__init__()
    # Stage convolutions (C2, C3, C4)
    self.stage1 = DeepConvBlock(
        1, 16, n_electrodes=n_channels, pool_size=2
    )  # C2[cite: 1]
    self.stage2 = DeepConvBlock(16, 32, n_electrodes=1, pool_size=2)  # C3
    self.stage3 = DeepConvBlock(32, 64, n_electrodes=1, pool_size=2)  # C4

    # Feature Pyramid Network (FPN) Lateral Projections
    self.lat4 = nn.Conv2d(64, 32, kernel_size=1)  #[cite: 1]
    self.lat3 = nn.Conv2d(32, 32, kernel_size=1)  #[cite: 1]
    self.lat2 = nn.Conv2d(16, 32, kernel_size=1)  #[cite: 1]
    self.fpn_conv = nn.Conv2d(
        32, 32, kernel_size=3, padding=1
    )  # P2 output[cite: 1]

    # Transformer Encoder Block
    encoder_layer = nn.TransformerEncoderLayer(
        d_model=32, nhead=4, dim_feedforward=64, dropout=0.3, batch_first=True
    )  #[cite: 1]
    self.transformer = nn.TransformerEncoder(
        encoder_layer, num_layers=2
    )  #[cite: 1]

    # Final Classifier
    self.classifier = nn.Sequential(
        nn.Flatten(),  #[cite: 1]
        nn.Linear(32, 16),
        nn.ELU(),
        nn.Linear(16, n_classes),  #[cite: 1]
    )

  def forward(self, x):
    c2 = self.stage1(x)
    c3 = self.stage2(c2)
    c4 = self.stage3(c3)

    p4 = self.lat4(c4)  #[cite: 1]
    p3 = self.lat3(c3) + nn.functional.interpolate(
        p4, size=c3.shape[-2:], mode="nearest"
    )  #[cite: 1]
    p2 = self.lat2(c2) + nn.functional.interpolate(
        p3, size=c2.shape[-2:], mode="nearest"
    )  #[cite: 1]
    fused = self.fpn_conv(p2)  #[cite: 1]

    tokens = fused.squeeze(2).permute(0, 2, 1)  #[cite: 1]
    trans_out = self.transformer(tokens)  #[cite: 1]
    return self.classifier(trans_out.mean(dim=1))  #[cite: 1]


class EEGDataset(Dataset):

  def __init__(self, X, y):
    self.X = torch.tensor(X[:, np.newaxis, :, :], dtype=torch.float32)
    self.y = torch.tensor(y, dtype=torch.long)

  def __len__(self):
    return len(self.y)

  def __getitem__(self, idx):
    return self.X[idx], self.y[idx]


def train_pyraconvtnet(X, y, epochs=15, batch_size=32):
  print("=" * 60)
  print("       RUNNING MODEL 3: PyraConvTNet (DeepConvNet + FPN + Attention)")
  print("=" * 60)

  dataset = EEGDataset(X, y)
  loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

  # Address class imbalance with inverse weighting
  n_pos = max(1, np.sum(y == 1))
  n_neg = max(1, np.sum(y == 0))
  weights = torch.tensor([1.0, float(n_neg / n_pos)], dtype=torch.float32)

  model = PyraConvTNet(n_channels=X.shape[1], n_classes=2)  #[cite: 1]
  criterion = nn.CrossEntropyLoss(weight=weights)
  optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

  model.train()
  for ep in range(epochs):
    total_loss = 0.0
    for batch_x, batch_y in loader:
      optimizer.zero_grad()
      out = model(batch_x)
      loss = criterion(out, batch_y)
      loss.backward()
      optimizer.step()
      total_loss += loss.item()

    if (ep + 1) % 5 == 0 or ep == 0:
      print(f"  Epoch [{ep+1}/{epochs}] - Loss: {total_loss / len(loader):.4f}")

  print("  [Model 3 Training Complete]\n")
  return model