import torch
import torch.nn as nn
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from torchsummary import summary
import os

# --------------------------
# Configuration
# --------------------------
BATCH_SIZE = 10000
EPOCHS = 100
LR = 1e-3
SPLIT_DATASET = True  
MODEL_PATH = "models/dnn_sumenergy.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")


# --------------------------
# Load data
# --------------------------
print("Loading features and targets...")
X = np.load("layer_energy_features_final.npy")  # shape: (N, 28)
with open("pickles/trueE_target.pickle", "rb") as f:
    y = pickle.load(f)
y = np.asarray(y).reshape(-1, 1)

# Normalize features
scaler = StandardScaler()
X = scaler.fit_transform(X)

# --------------------------
# Dataset Splitting or Loading
# --------------------------
if SPLIT_DATASET:
    print("Splitting dataset and saving splits...")
    X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42)
    X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

    os.makedirs("data_splits", exist_ok=True)
    np.save("data_splits/X_train.npy", X_train)
    np.save("data_splits/y_train.npy", y_train)
    np.save("data_splits/X_val.npy", X_val)
    np.save("data_splits/y_val.npy", y_val)
    np.save("data_splits/X_test.npy", X_test)
    np.save("data_splits/y_test.npy", y_test)
else:
    print("Loading dataset splits from disk...")
    X_train = np.load("data_splits/X_train.npy")
    y_train = np.load("data_splits/y_train.npy")
    X_val = np.load("data_splits/X_val.npy")
    y_val = np.load("data_splits/y_val.npy")
    X_test = np.load("data_splits/X_test.npy")
    y_test = np.load("data_splits/y_test.npy")

print(f"Dataset sizes — Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

# --------------------------
# Prepare DataLoaders
# --------------------------
train_loader = DataLoader(TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train)), batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val)), batch_size=BATCH_SIZE)
test_loader = DataLoader(TensorDataset(torch.FloatTensor(X_test), torch.FloatTensor(y_test)), batch_size=BATCH_SIZE)

# --------------------------
# Model definition
# --------------------------
# model = nn.Sequential(
#     nn.Linear(29, 256),
#     nn.ReLU(),
#     nn.Linear(256, 128),
#     nn.ReLU(),
#     nn.Dropout(0.2),
#     nn.Linear(128, 64),
#     nn.ReLU(),
#     nn.Linear(64, 32),
#     nn.ReLU(),
#     nn.Linear(32, 16),
#     nn.Tanh(),
#     nn.Linear(16, 1)
# ).to(DEVICE)

# model = nn.Sequential(
#     nn.Linear(29, 128),
#     nn.ReLU(),
#     nn.Linear(128, 128),
#     nn.ReLU(),
#     # nn.Dropout(0.2),
#     nn.Linear(128, 128),
#     nn.ReLU(),
#     nn.Linear(128, 64),
#     nn.ReLU(),
#     nn.Linear(64, 64),
#     nn.ReLU(),
#     nn.Linear(64, 1)
# ).to(DEVICE)


model = nn.Sequential(
    nn.Linear(29, 128),      # (29 + 1) * 512 = 15,360
    nn.ReLU(),
    nn.Linear(128, 256),     # (512 + 1) * 512 = 262,656
    nn.ReLU(),
    nn.Linear(256, 512),     # (512 + 1) * 256 = 131,328
    nn.ReLU(),
    nn.Linear(512, 512),     # (256 + 1) * 128 = 32,896
    nn.ReLU(),
    nn.Linear(512, 256),      # (128 + 1) * 64 = 8,256
    nn.ReLU(),
    nn.Linear(256, 128),         # (64 + 1) * 1 = 65
    nn.ReLU(),
    nn.Linear(128, 64),         # (32 + 1) *
    nn.ReLU(),
    nn.Linear(64, 1)          # (16 + 1) *
).to(DEVICE)


# Print model summary
summary(model, input_size=(29,))

# --------------------------
# Training
# --------------------------
loss_fn = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

best_val_loss = float("inf")

for epoch in range(EPOCHS):
    model.train()
    train_loss = 0.0
    for xb, yb in tqdm(train_loader, desc=f"Epoch {epoch+1:03d} Train", leave=False):
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        pred = model(xb)
        loss = loss_fn(pred, yb)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * len(xb)

    train_loss /= len(train_loader.dataset)

    model.eval()
    val_loss = 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            pred = model(xb)
            val_loss += loss_fn(pred, yb).item() * len(xb)
    val_loss /= len(val_loader.dataset)

    print(f"Epoch {epoch+1:03d}: Train Loss = {train_loss:.5f}, Val Loss = {val_loss:.5f}")

    if val_loss < best_val_loss:
        best_val_loss = val_loss
        os.makedirs("models", exist_ok=True)
        torch.save(model.state_dict(), MODEL_PATH)
        print(f"Model saved to {MODEL_PATH}")

# --------------------------
# Testing
# --------------------------
model.load_state_dict(torch.load(MODEL_PATH))
model.eval()

all_preds = []
with torch.no_grad():
    for xb, _ in test_loader:
        xb = xb.to(DEVICE)
        pred = model(xb)
        all_preds.append(pred.cpu().numpy())

y_pred = np.concatenate(all_preds, axis=0)
test_loss = np.mean((y_pred - y_test)**2)
print(f"Final Test Loss: {test_loss:.5f}")

np.save("dnn_test_predictions.npy", y_pred)
print("Saved predictions to dnn_test_predictions.npy")
