import os
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
from tqdm import tqdm

# Settings
SPLIT_DATASET = False  # Set to True to split the dataset again
TARGET_NAME = "true_energy"
DATA_DIR = "data_splits"
BATCH_SIZE = 100000  # For tqdm progress simulation

# --------------------------
# Load Features and Targets
# --------------------------
print("Loading features and targets...")
X = np.load("layer_energy_features_final.npy")  # shape: (N, 29)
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

    os.makedirs(DATA_DIR, exist_ok=True)
    np.save(f"{DATA_DIR}/X_train.npy", X_train)
    np.save(f"{DATA_DIR}/y_train.npy", y_train)
    np.save(f"{DATA_DIR}/X_val.npy", X_val)
    np.save(f"{DATA_DIR}/y_val.npy", y_val)
    np.save(f"{DATA_DIR}/X_test.npy", X_test)
    np.save(f"{DATA_DIR}/y_test.npy", y_test)
else:
    print("Loading dataset splits from disk...")
    X_train = np.load(f"{DATA_DIR}/X_train.npy")
    y_train = np.load(f"{DATA_DIR}/y_train.npy")
    X_val = np.load(f"{DATA_DIR}/X_val.npy")
    y_val = np.load(f"{DATA_DIR}/y_val.npy")
    X_test = np.load(f"{DATA_DIR}/X_test.npy")
    y_test = np.load(f"{DATA_DIR}/y_test.npy")

# --------------------------
# Train XGBoost Regressor on GPU
# --------------------------
print("Training XGBoost model on GPU...")
'''
model = XGBRegressor(
    n_estimators=600,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="gpu_hist",       # ✅ GPU training
    predictor="gpu_predictor",    # ✅ GPU inference
    objective="reg:squarederror",
    n_jobs=-1,
    random_state=42,
    verbosity=1,
    eval_metric="rmse"
)
'''
model = XGBRegressor(
    n_estimators=600,
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method='hist',         # modern GPU-compatible tree method
    device='cuda',              # <-- new key addition for GPU
    objective='reg:squarederror',
    n_jobs=-1,
    random_state=42,
    verbosity=1,
    eval_metric="rmse"
)

# Simulate tqdm progress over batches (optional visualization)
print("Fitting model (simulated tqdm)...")
for i in tqdm(range(0, len(X_train), BATCH_SIZE), desc="Training Batches"):
    end = min(i + BATCH_SIZE, len(X_train))
    model.fit(X_train[:end], y_train[:end], eval_set=[(X_val, y_val)], verbose=False)

# Full model fit (real training)
print("Final model fit on full training set...")
model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=True)

# --------------------------
# Evaluation
# --------------------------
print("Evaluating on test set...")
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Test MSE: {mse:.4f}")
print(f"Test R² Score: {r2:.4f}")

# Save test results
print("Saving test predictions...")
np.save(f"{DATA_DIR}/y_test_pred.npy", y_pred)

