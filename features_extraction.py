import torch
import numpy as np
from tqdm import tqdm

# === Load data ===
print("Loading data from pickles/cartfeat.pt...")
data = torch.load("pickles/cartfeat.pt")  # list of torch_geometric.data.Data

# === Step 1: Get unique z-values from the first 10,000 events ===
print("Finding unique z-layers from the first 10,000 events...")
sample_z = np.concatenate([event.x[:, 2].cpu().numpy() for event in data[:10_000]])
unique_z = np.unique(sample_z)
assert len(unique_z) == 28, f"Expected 28 z-layers, got {len(unique_z)}"
print("Found unique z-layer values:", unique_z)

# Move unique_z to GPU
z_vals = torch.tensor(unique_z, dtype=torch.float32, device='cuda')  # (28,)
n_layers = len(unique_z)

# === Step 2: GPU feature extraction for a single event ===
def process_event(event):
    x = event.x.to(dtype=torch.float32, device='cuda')  # (n_rechits, 4)
    z = x[:, 2]
    e = x[:, 3]

    # Compute closest z-layer index for each rechit
    z_diff = torch.abs(z[:, None] - z_vals[None, :])  # (n_rechits, 28)
    z_indices = torch.argmin(z_diff, dim=1)  # (n_rechits,)

    # Sum energy per z-layer
    layer_sums = torch.zeros(n_layers, device='cuda')
    layer_sums.scatter_add_(0, z_indices, e)
    return layer_sums.cpu()

# === Step 3: Loop with tqdm ===
print("Processing events on GPU...")
features = []
for event in tqdm(data, desc="Extracting z-layer energy features", unit="event"):
    feat = process_event(event)
    features.append(feat)

# === Step 4: Save output ===
features = torch.stack(features)  # shape: (num_events, 28)
np.save("layer_energy_features.npy", features.numpy())
print("Saved handcrafted features to: layer_energy_features.npy")
