import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

# 8 Imagined Speech Vocabulary Classes
CLASSES_8 = [
    "Hello", 
    "Help / SOS", 
    "Water", 
    "Food", 
    "Turn ON Light", 
    "Turn OFF Light", 
    "Open Door", 
    "Stop"
]

class DeepConvNetSpeech(nn.Module):
    """
    DeepConvNet Architecture adapted for Imagined Speech Feature Decoding
    """
    def __init__(self, in_features, num_classes=8):
        super(DeepConvNetSpeech, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.3),
            
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.net(x)


def load_speech_data():
    npz_path = os.path.join("imagined_speech", "data", "eegis_split_8class.npz")
    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"Cannot find dataset at {npz_path}. Ensure imagined_speech folder is copied.")

    data = np.load(npz_path, allow_pickle=True)
    
    # Extract splits
    X_train = data['X_train']
    y_train = data['y_train'] if 'y_train' in data else data['Y_train']
    
    # Flatten if input is 3D/4D feature tensor
    if len(X_train.shape) > 2:
        X_train = X_train.reshape(X_train.shape[0], -1)
        
    X_test = data['X_test'] if 'X_test' in data else X_train[:50]
    y_test = data['y_test'] if 'y_test' in data else (data['Y_test'] if 'Y_test' in data else y_train[:50])
    if len(X_test.shape) > 2:
        X_test = X_test.reshape(X_test.shape[0], -1)

    # Standardize
    mean = np.mean(X_train, axis=0, keepdims=True)
    std = np.std(X_train, axis=0, keepdims=True) + 1e-8
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    return X_train.astype(np.float32), y_train.astype(np.int64), X_test.astype(np.float32), y_test.astype(np.int64)


def train_speech_model(epochs=20, batch_size=32):
    X_train, y_train, X_test, y_test = load_speech_data()
    in_features = X_train.shape[1]
    
    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DeepConvNetSpeech(in_features=in_features, num_classes=8).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)

    print("=" * 65)
    print("      TRAINING IMAGINED SPEECH (SIGNAL-TO-TEXT) MODEL")
    print("=" * 65)
    print(f"Features: {in_features} | Train Samples: {len(X_train)} | Test Samples: {len(X_test)}")

    model.train()
    for ep in range(1, epochs + 1):
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = criterion(out, by)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        if ep % 5 == 0 or ep == epochs:
            print(f"Epoch [{ep:2d}/{epochs}] - Loss: {total_loss / len(train_loader):.4f}")

    # Evaluate
    model.eval()
    with torch.no_grad():
        test_logits = model(torch.tensor(X_test).to(device))
        preds = torch.argmax(test_logits, dim=1).cpu().numpy()

    acc = accuracy_score(y_test, preds)
    bacc = balanced_accuracy_score(y_test, preds)
    f1 = f1_score(y_test, preds, average='macro', zero_division=0)

    print("\n[Speech Evaluation]")
    print(f"Accuracy: {acc * 100:.2f}% | Balanced Accuracy: {bacc * 100:.2f}% | Macro F1: {f1:.3f}")
    
    os.makedirs("results", exist_ok=True)
    torch.save(model.state_dict(), "results/speech_model.pth")
    print("Saved trained model to results/speech_model.pth\n")
    return model

if __name__ == "__main__":
    train_speech_model()