import numpy as np
import torch
from tqdm import tqdm

# === Step 1: Load original 28-layer features ===
print("Loading original features from layer_energy_features.npy...")
features = np.load("layer_energy_features.npy")  # shape (N, 28)
print("Original feature shape:", features.shape)

# === Step 2: Load event data and compute nhits ===
print("Loading torch_geometric Data objects...")
data = torch.load("pickles/cartfeat.pt")  # list of Data
print("Extracting nhits from each event...")

nhits = np.array([event.x.shape[0] for event in tqdm(data, desc="Counting nhits")])  # shape (N,)
print("nhits shape:", nhits.shape)

# === Step 3: Normalize nhits and append ===
nhits_scaled = nhits / 1000.0  # Scale to be similar magnitude as layer energies
nhits_scaled = nhits_scaled[:, None]  # reshape to (N, 1)

features_with_hits = np.concatenate([features, nhits_scaled], axis=1)  # shape (N, 29)
print("Final feature shape after appending nhits:", features_with_hits.shape)

# === Step 4: Save new feature array ===
np.save("layer_energy_features_final.npy", features_with_hits)
print("Saved final feature array to layer_energy_features_final.npy")
