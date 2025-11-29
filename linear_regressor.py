import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# --------------------------
# Load and Normalize Features
# --------------------------
print("Loading features...")
X = np.load("layer_energy_features_final.npy")
with open("pickles/trueE_target.pickle", "rb") as f:
    y = pickle.load(f)
y = np.asarray(y).reshape(-1, 1)

# Normalize inputs
scaler = StandardScaler()
X = scaler.fit_transform(X)

# --------------------------
# Load Data Splits
# --------------------------
print("Loading train/val/test splits...")
DATA_DIR = "data_splits"
X_train = np.load(f"{DATA_DIR}/X_train.npy")
y_train = np.load(f"{DATA_DIR}/y_train.npy")
X_val = np.load(f"{DATA_DIR}/X_val.npy")
y_val = np.load(f"{DATA_DIR}/y_val.npy")
X_test = np.load(f"{DATA_DIR}/X_test.npy")
y_test = np.load(f"{DATA_DIR}/y_test.npy")

# --------------------------
# Train Linear Regression
# --------------------------
print("Training vanilla Linear Regression...")
model = LinearRegression()
model.fit(X_train, y_train)

# --------------------------
# Evaluate
# --------------------------
print("Evaluating...")
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Test MSE: {mse:.4f}")
print(f"Test R² Score: {r2:.4f}")

# --------------------------
# Save Predictions
# --------------------------
np.save(f"{DATA_DIR}/y_test_pred_linear.npy", y_pred)
print(f"Saved predictions to {DATA_DIR}/y_test_pred_linear.npy")

# --------------------------
# Plot Prediction vs True
# --------------------------
plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.3, label="Predicted vs True")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', label="Ideal")
plt.xlabel("True Energy")
plt.ylabel("Predicted Energy")
plt.title("Linear Regression Performance")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(f"{DATA_DIR}/linear_regression_perf.png")

