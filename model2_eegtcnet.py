import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import numpy as np


class EEGTCNetLSTM(nn.Module):
    """
    Base Paper Architecture:
    Temporal Conv + Spatial Depthwise Conv (EEG-TCNet front-end) -> LSTM layers -> Dense Classifier
    """
    def __init__(self, n_channels=31, n_classes=2):
        super().__init__()
        # 1. Temporal Convolution (Filter bank)
        self.conv1 = nn.Conv2d(1, 16, kernel_size=(1, 16), padding=(0, 8), bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        
        # 2. Depthwise Spatial Convolution across 31 EEG channels
        self.depthwise = nn.Conv2d(16, 32, kernel_size=(n_channels, 1), groups=16, bias=False)
        self.bn2 = nn.BatchNorm2d(32)
        self.elu = nn.ELU()
        self.pool = nn.AvgPool2d(kernel_size=(1, 4))
        self.drop = nn.Dropout(0.3)
        
        # 3. Two stacked LSTM layers (from base paper Section 4.6)
        self.lstm = nn.LSTM(input_size=32, hidden_size=30, num_layers=2, batch_first=True)
        
        # 4. Dense Output
        self.fc = nn.Linear(30, n_classes)

    def forward(self, x):
        # x: (Batch, 1, 31, Timepoints)
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.depthwise(x)
        x = self.bn2(x)
        x = self.elu(x)
        x = self.pool(x)
        x = self.drop(x)
        
        # Reshape to sequence for LSTM: (Batch, Time, Channels)
        x = x.squeeze(2).permute(0, 2, 1)
        lstm_out, _ = self.lstm(x)
        
        # Take last time step and classify
        out = self.fc(lstm_out[:, -1, :])
        return out


class TorchEEGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X[:, np.newaxis, :, :], dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def train_model2(X, y, epochs=15, batch_size=32):
    print("=" * 60)
    print("       RUNNING MODEL 2: EEG-TCNet + LSTM (Base Paper)")
    print("=" * 60)

    dataset = TorchEEGDataset(X, y)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    n_pos = max(1, np.sum(y == 1))
    n_neg = max(1, np.sum(y == 0))
    weights = torch.tensor([1.0, float(n_neg / n_pos)], dtype=torch.float32)

    model = EEGTCNetLSTM(n_channels=X.shape[1], n_classes=2)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    model.train()
    for ep in range(epochs):
        total_loss = 0.0
        for bx, by in loader:
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  Epoch [{ep+1}/{epochs}] - Loss: {total_loss / len(loader):.4f}")

    print("  [Model 2 Training Complete]\n")
    return model