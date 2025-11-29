import os
import numpy as np
import pickle
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor

# --------------------------
# Settings
# --------------------------
SPLIT_DATASET = False
TARGET_NAME = "true_energy"
DATA_DIR = "data_splits"
NUM_EPOCHS = 100
BATCH_SIZE = 100000  # Not used for batch fitting here, can be for tqdm simulation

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
# Training with tqdm Progress and Logging
# --------------------------
print("Training XGBoost model on GPU...")
model = XGBRegressor(
    n_estimators=1,  # we'll manually loop through boosting rounds
    learning_rate=0.05,
    max_depth=8,
    subsample=0.8,
    colsample_bytree=0.8,
    tree_method="hist",      # use "hist" with device='cuda'
    device="cuda",
    objective="reg:squarederror",
    random_state=42,
    verbosity=0,
    eval_metric="rmse"
)

# Track loss for plotting
train_rmse_list = []
val_rmse_list = []

# We will fit incrementally and update model manually
print("Fitting model with tqdm progress...")
for epoch in tqdm(range(NUM_EPOCHS), desc="Training Epochs"):
    model.n_estimators += 1  # Increment number of boosting rounds

    # Fit on training set
    model.fit(
        X_train, y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
        xgb_model=model.get_booster() if epoch > 0 else None
    )

    # Evaluation on train and val
    train_rmse = mean_squared_error(y_train, model.predict(X_train), squared=False)
    val_rmse = mean_squared_error(y_val, model.predict(X_val), squared=False)

    train_rmse_list.append(train_rmse)
    val_rmse_list.append(val_rmse)

# --------------------------
# Evaluation
# --------------------------
print("Evaluating on test set...")
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Test MSE: {mse:.4f}")
print(f"Test R² Score: {r2:.4f}")

# --------------------------
# Save Outputs
# --------------------------
print("Saving test predictions and losses...")
np.save(f"{DATA_DIR}/y_test_pred.npy", y_pred)
np.save(f"{DATA_DIR}/train_rmse.npy", np.array(train_rmse_list))
np.save(f"{DATA_DIR}/val_rmse.npy", np.array(val_rmse_list))

