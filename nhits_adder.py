import numpy as np
import torch
from tqdm import tqdm

# === Load existing layer_energy_features.npy ===
print("Loading existing features...")
layer_features = np.load("layer_energy_features.npy")  # shape (N, 28)
assert layer_features.shape[1] == 28, "Expected 28 features per event."

# === Load data to extract nhits ===
print("Loading full event data...")
data = torch.load("pickles/cartfeat.pt")

# === Extract nhits per event ===
print("Extracting nhits per event...")
nhits = [event.x.shape[0] for event in tqdm(data, desc="Counting hits", unit="event")]
nhits = np.array(nhits).reshape(-1, 1)  # shape (N, 1)

# === Append nhits to features ===
print("Appending nhits to feature matrix...")
full_features = np.concatenate([layer_features, nhits], axis=1)  # shape (N, 29)

# === Save updated features ===
np.save("layer_energy_features_with_nhits.npy", full_features)
print("✅ Saved updated features with nhits to: layer_energy_features_with_nhits.npy")

