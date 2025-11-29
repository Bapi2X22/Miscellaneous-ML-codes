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
import torch.nn.functional as F

# --------------------------
# Configuration
# --------------------------
BATCH_SIZE = 10000
EPOCHS = 500
LR = 1e-3
MODEL_PATH = "models/dnn_sumenergy_simple.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# --------------------------
# Load features and targets
# --------------------------
print("Loading features and targets...")
features = np.load("/home/bbapi/layer_energy_features_final.npy")  # Shape: (N, N_features)
with open("pickles/trueE_target.pickle", "rb") as f:
    targets = pickle.load(f)
targets = np.asarray(targets).reshape(-1, 1)

# --------------------------
# Load train/valid indices
# --------------------------
with open("pickles/all_trainidx.pickle", "rb") as f:
    train_ids = pickle.load(f)

with open("pickles/all_valididx.pickle", "rb") as f:
    valid_ids = pickle.load(f)

# Ensure NumPy arrays
train_ids = np.array(train_ids)
valid_ids = np.array(valid_ids)

# --------------------------
# Slice features and targets
# --------------------------
X_train = features[train_ids]
X_val = features[valid_ids]
y_train = targets[train_ids]
y_val = targets[valid_ids]

# --------------------------
# Normalize features
# --------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# (Optional) Save the splits for reuse
os.makedirs("data_splits", exist_ok=True)
np.save("data_splits/X_train.npy", X_train)
np.save("data_splits/y_train.npy", y_train)
np.save("data_splits/X_val.npy", X_val)
np.save("data_splits/y_val.npy", y_val)

print(f"Dataset sizes — Train: {len(X_train)}, Val: {len(X_val)}")

# --------------------------
# Prepare DataLoaders
# --------------------------
train_loader = DataLoader(
    TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train)),
    batch_size=BATCH_SIZE,
    shuffle=True
)

test_loader = DataLoader(
    TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val)),  # X_val becomes test
    batch_size=BATCH_SIZE
)

# --------------------------
# Model
# --------------------------
class SimpleDNN(nn.Module):
    def __init__(self, input_dim, dropout_prob=0.2):
        super(SimpleDNN, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)
        self.fc2 = nn.Linear(64, 128)
        self.fc3 = nn.Linear(128, 128)
        self.fc4 = nn.Linear(128, 64)
        self.out = nn.Linear(64, 1)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = F.relu(self.fc4(x))
        x = self.out(x)
        return x

model = SimpleDNN(input_dim=features.shape[1]).to(DEVICE)

summary(model, input_size=(features.shape[1],))

# --------------------------
# Training
# --------------------------
# loss_fn = nn.MSELoss()
# optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# for epoch in range(EPOCHS):
#     model.train()
#     train_loss = 0.0
#     for xb, yb in tqdm(train_loader, desc=f"Epoch {epoch+1:03d} Train", leave=False):
#         xb, yb = xb.to(DEVICE), yb.to(DEVICE)
#         pred = model(xb)
#         loss = loss_fn(pred, yb)
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
#         train_loss += loss.item() * len(xb)

#     train_loss /= len(train_loader.dataset)
#     print(f"Epoch {epoch+1:03d}: Train Loss = {train_loss:.5f}")

# # Save final model
# os.makedirs("models", exist_ok=True)
# torch.save(model.state_dict(), MODEL_PATH)
# print(f"Model saved to {MODEL_PATH}")

# # --------------------------
# # Testing
# # --------------------------
# model.load_state_dict(torch.load(MODEL_PATH))
# model.eval()

# all_preds = []
# with torch.no_grad():
#     for xb, _ in test_loader:
#         xb = xb.to(DEVICE)
#         pred = model(xb)
#         all_preds.append(pred.cpu().numpy())

# y_pred = np.concatenate(all_preds, axis=0)
# test_loss = np.mean((y_pred - y_val) ** 2)  # y_val is test target now
# print(f"Final Test Loss: {test_loss:.5f}")

# np.save("dnn_test_predictions_simple.npy", y_pred)
# print("Saved predictions to dnn_test_predictions.npy")


# --------------------------
# Custom Loss Function
# --------------------------
def energy_fraction_loss(pred, target, weight=None):
    batch_size = pred.size(0)
    truth = target
    loss = torch.sum((pred - truth) ** 2 / (truth + 0.01)) / batch_size
    return loss

# --------------------------
# Training
# --------------------------
loss_fn = energy_fraction_loss  # <-- use custom loss
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

# for epoch in range(EPOCHS):
#     model.train()
#     train_loss = 0.0
#     for xb, yb in tqdm(train_loader, desc=f"Epoch {epoch+1:03d} Train", leave=False):
#         xb, yb = xb.to(DEVICE), yb.to(DEVICE)
#         pred = model(xb)
#         loss = loss_fn(pred, yb)  # <-- custom loss
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
#         train_loss += loss.item() * len(xb)

#     train_loss /= len(train_loader.dataset)
#     print(f"Epoch {epoch+1:03d}: Train Loss = {train_loss:.5f}")

# # Save final model
# os.makedirs("models", exist_ok=True)
# torch.save(model.state_dict(), MODEL_PATH)
# print(f"Model saved to {MODEL_PATH}")

# # --------------------------
# # Testing
# # --------------------------
# model.load_state_dict(torch.load(MODEL_PATH))
# model.eval()

# all_preds = []
# with torch.no_grad():
#     for xb, _ in test_loader:
#         xb = xb.to(DEVICE)
#         pred = model(xb)
#         all_preds.append(pred.cpu().numpy())

# y_pred = np.concatenate(all_preds, axis=0)

# # Compute test loss using the same custom loss
# test_loss = energy_fraction_loss(
#     torch.tensor(y_pred, dtype=torch.float32),
#     torch.tensor(y_val, dtype=torch.float32)
# ).item()

# print(f"Final Test Loss: {test_loss:.5f}")

# np.save("dnn_test_predictions_simple.npy", y_pred)
# print("Saved predictions to dnn_test_predictions.npy")

# train_losses = []
# valid_losses = []

# for epoch in range(EPOCHS):
#     # --------------------------
#     # Train
#     # --------------------------
#     model.train()
#     train_loss = 0.0
#     for xb, yb in tqdm(train_loader, desc=f"Epoch {epoch+1:03d} Train", leave=False):
#         xb, yb = xb.to(DEVICE), yb.to(DEVICE)
#         pred = model(xb)
#         loss = loss_fn(pred, yb)
#         optimizer.zero_grad()
#         loss.backward()
#         optimizer.step()
#         train_loss += loss.item() * len(xb)
#     train_loss /= len(train_loader.dataset)

#     # --------------------------
#     # Validation
#     # --------------------------
#     model.eval()
#     valid_loss = 0.0
#     with torch.no_grad():
#         for xb, yb in test_loader:
#             xb, yb = xb.to(DEVICE), yb.to(DEVICE)
#             pred = model(xb)
#             loss = loss_fn(pred, yb)
#             valid_loss += loss.item() * len(xb)
#     valid_loss /= len(test_loader.dataset)

#     # --------------------------
#     # Append & Save after each epoch
#     # --------------------------
#     train_losses.append(train_loss)
#     valid_losses.append(valid_loss)

#     print(f"Epoch {epoch+1:03d}: Train Loss = {train_loss:.5f} | Valid Loss = {valid_loss:.5f}")

#     np.save("loss_summary.npy", {
#         "train_losses": np.array(train_losses),
#         "valid_losses": np.array(valid_losses)
#     })


train_losses = []
valid_losses = []
best_val_loss = float("inf")  # start with a large number

for epoch in range(EPOCHS):
    # --------------------------
    # Train
    # --------------------------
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

    # --------------------------
    # Validation
    # --------------------------
    model.eval()
    valid_loss = 0.0
    with torch.no_grad():
        for xb, yb in test_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            valid_loss += loss.item() * len(xb)
    valid_loss /= len(test_loader.dataset)

    # --------------------------
    # Append & Save losses
    # --------------------------
    train_losses.append(train_loss)
    valid_losses.append(valid_loss)

    np.save("loss_summary.npy", {
        "train_losses": np.array(train_losses),
        "valid_losses": np.array(valid_losses)
    })

    # --------------------------
    # Save model only if best so far
    # --------------------------
    if valid_loss < best_val_loss:
        best_val_loss = valid_loss
        torch.save(model.state_dict(), MODEL_PATH)
        print(f"Epoch {epoch+1:03d}: New best model saved with val_loss={valid_loss:.5f}")

    else:
        print(f"Epoch {epoch+1:03d}: Train Loss={train_loss:.5f} | Val Loss={valid_loss:.5f}")

# --------------------------
# Final Prediction with Best Model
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
np.save("dnn_val_predictions.npy", y_pred)
print("Saved predictions to dnn_val_predictions.npy")



