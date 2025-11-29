# import os
# import numpy as np
# import pickle
# import matplotlib.pyplot as plt
# from sklearn.preprocessing import StandardScaler
# from xgboost import XGBRegressor, DMatrix, train as xgb_train

# # --------------------------
# # Config
# # --------------------------
# EPOCHS = 150
# DATA_DIR = "data_splits"
# PLOT_LOSS_CURVE = True
# DEVICE = "GPU"
# print(f"Using device: {DEVICE}")

# # --------------------------
# # Load features and targets
# # --------------------------
# print("Loading features and targets...")
# features = np.load("/home/bbapi/layer_energy_features_final.npy")  # (N, N_features)

# with open("pickles/trueE_target.pickle", "rb") as f:
#     targets = pickle.load(f)
# targets = np.asarray(targets).reshape(-1)

# # --------------------------
# # Load train/valid indices
# # --------------------------
# with open("pickles/all_trainidx.pickle", "rb") as f:
#     train_ids = pickle.load(f)

# with open("pickles/all_valididx.pickle", "rb") as f:
#     valid_ids = pickle.load(f)

# train_ids = np.array(train_ids)
# valid_ids = np.array(valid_ids)

# # --------------------------
# # Slice features and targets
# # --------------------------
# X_train = features[train_ids]
# X_val = features[valid_ids]
# y_train = targets[train_ids]
# y_val = targets[valid_ids]

# # --------------------------
# # Normalize features
# # --------------------------
# scaler = StandardScaler()
# X_train = scaler.fit_transform(X_train)
# X_val = scaler.transform(X_val)

# # Save splits
# os.makedirs(DATA_DIR, exist_ok=True)
# np.save(f"{DATA_DIR}/X_train.npy", X_train)
# np.save(f"{DATA_DIR}/y_train.npy", y_train)
# np.save(f"{DATA_DIR}/X_val.npy", X_val)
# np.save(f"{DATA_DIR}/y_val.npy", y_val)

# print(f"Dataset sizes — Train: {len(X_train)}, Val: {len(X_val)}")

# # --------------------------
# # Custom Objective & Metric
# # --------------------------
# def energy_fraction_objective(preds, dtrain):
#     labels = dtrain.get_label()
#     eps = 0.01
#     diff = preds - labels
#     denom = labels + eps
#     grad = (2 * diff) / denom
#     hess = 2.0 / denom
#     grad /= len(labels)
#     hess /= len(labels)
#     return grad, hess

# def energy_fraction_metric(preds, dtrain):
#     labels = dtrain.get_label()
#     eps = 0.01
#     loss = np.sum((preds - labels) ** 2 / (labels + eps)) / len(labels)
#     return 'energy_fraction_loss', loss

# # --------------------------
# # Prepare DMatrix
# # --------------------------
# dtrain = DMatrix(X_train, label=y_train)
# dval = DMatrix(X_val, label=y_val)

# # --------------------------
# # XGBoost Params
# # --------------------------
# params = {
#     "learning_rate": 0.005,
#     "max_depth": 8,
#     "subsample": 0.8,
#     "colsample_bytree": 0.8,
#     "tree_method": "gpu_hist",
#     "predictor": "gpu_predictor",
#     "objective": "reg:squarederror",
#     "verbosity": 0,
#     "random_state": 42
# }

# # --------------------------
# # Training with tracking
# # --------------------------
# evals_result = {}
# best_val_loss = float("inf")
# train_losses = []
# val_losses = []

# for round_idx in range(1, EPOCHS + 1):
#     booster = xgb_train(
#         params,
#         dtrain,
#         num_boost_round=1,  # one boosting step per loop
#         xgb_model=booster if round_idx > 1 else None,  # continue training
#         obj=energy_fraction_objective,
#         feval=energy_fraction_metric,
#         evals=[(dtrain, "train"), (dval, "val")],
#         evals_result=evals_result,
#         verbose_eval=False
#     )

#     # Extract latest losses
#     tr_loss = evals_result["train"]["energy_fraction_loss"][-1]
#     va_loss = evals_result["val"]["energy_fraction_loss"][-1]
#     train_losses.append(tr_loss)
#     val_losses.append(va_loss)

#     # Save to disk so you can track anytime
#     np.save("train_losses.npy", np.array(train_losses))
#     np.save("val_losses.npy", np.array(val_losses))

#     print(f"Epoch {round_idx}/{EPOCHS} | Train Loss: {tr_loss:.6f} | Val Loss: {va_loss:.6f}")

#     # Save best model + predictions
#     if va_loss < best_val_loss:
#         best_val_loss = va_loss
#         booster.save_model("best_model.json")
#         val_preds = booster.predict(dval)
#         np.save("best_val_predictions.npy", val_preds)

# # --------------------------
# # Plot losses
# # --------------------------
# if PLOT_LOSS_CURVE:
#     plt.figure(figsize=(8,5))
#     plt.plot(train_losses, label="Train Loss")
#     plt.plot(val_losses, label="Validation Loss")
#     plt.xlabel("Epoch")
#     plt.ylabel("Energy Fraction Loss")
#     plt.title("Training vs Validation Loss")
#     plt.legend()
#     plt.grid(True)
#     plt.tight_layout()
#     plt.savefig("loss_curve.png")

#!/usr/bin/env python3
import os
import numpy as np
import pickle
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

# --------------------------
# Config
# --------------------------
EPOCHS = 1500                     # number of boosting rounds (you can increase)
DATA_DIR = "data_splits"
PLOT_LOSS_CURVE = True
DEVICE = "GPU"                   # informational only
BEST_MODEL_PATH = os.path.join(DATA_DIR, "best_model.json")
BEST_PRED_PATH = os.path.join(DATA_DIR, "best_val_predictions.npy")
TRAIN_LOSS_PATH = os.path.join(DATA_DIR, "train_losses.npy")
VAL_LOSS_PATH = os.path.join(DATA_DIR, "val_losses.npy")
LOSS_PLOT_PATH = os.path.join(DATA_DIR, "loss_curve.png")

os.makedirs(DATA_DIR, exist_ok=True)
print(f"Using device: {DEVICE}")

# --------------------------
# Load features and targets
# --------------------------
print("Loading features and targets...")
features = np.load("/home/bbapi/layer_energy_features_final.npy")  # (N, N_features)
with open("pickles/trueE_target.pickle", "rb") as f:
    targets = pickle.load(f)
targets = np.asarray(targets).reshape(-1)  # 1D array of labels

# --------------------------
# Load train/valid indices
# --------------------------
with open("pickles/all_trainidx.pickle", "rb") as f:
    train_ids = pickle.load(f)
with open("pickles/all_valididx.pickle", "rb") as f:
    valid_ids = pickle.load(f)

train_ids = np.array(train_ids)
valid_ids = np.array(valid_ids)

# --------------------------
# Slice features and targets
# --------------------------
X_train = features[train_ids]
X_val   = features[valid_ids]
y_train = targets[train_ids]
y_val   = targets[valid_ids]

# --------------------------
# Normalize features (fit on train)
# --------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val   = scaler.transform(X_val)

# Save splits for later reuse
np.save(os.path.join(DATA_DIR, "X_train.npy"), X_train)
np.save(os.path.join(DATA_DIR, "y_train.npy"), y_train)
np.save(os.path.join(DATA_DIR, "X_val.npy"), X_val)
np.save(os.path.join(DATA_DIR, "y_val.npy"), y_val)

print(f"Dataset sizes — Train: {len(X_train)}, Val: {len(X_val)}")

# --------------------------
# Custom objective & metric for energy-fraction loss
# loss = (1/N) * sum_i ( (pred_i - label_i)^2 / (label_i + eps) )
# --------------------------
EPS = 0.01

def energy_fraction_objective(preds: np.ndarray, dtrain: xgb.DMatrix):
    labels = dtrain.get_label()
    # grads and hessians computed per-sample
    # loss_i = (pred - label)^2 / (label + eps)
    # dloss/dpred = 2*(pred - label) / (label + eps)
    # d2loss/dpred2 = 2 / (label + eps)
    denom = labels + EPS
    diff = preds - labels
    grad = (2.0 * diff) / denom
    hess = (2.0) / denom

    # XGBoost expects arrays, do not divide by N here — XGBoost uses per-sample grads.
    # However keeping scaling consistent with PyTorch formula (1/N) is optional because
    # scaling both grad and hess by 1/N is equivalent to scaling learning_rate.
    # We'll **not** divide by N so boosting behaves normally across datasets.
    return grad, hess

def energy_fraction_metric(preds: np.ndarray, dtrain: xgb.DMatrix):
    labels = dtrain.get_label()
    loss = np.mean(((preds - labels) ** 2) / (labels + EPS))
    return "energy_fraction_loss", float(loss)

# --------------------------
# Prepare DMatrix objects
# --------------------------
dtrain = xgb.DMatrix(X_train, label=y_train)
dval   = xgb.DMatrix(X_val,   label=y_val)

# --------------------------
# XGBoost parameters (GPU)
# --------------------------
params = {
    "learning_rate": 0.1,
    "max_depth": 8,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "tree_method": "gpu_hist",
    "predictor": "gpu_predictor",
    "objective": "reg:squarederror",  # will be overridden by custom objective
    "verbosity": 0,
    "random_state": 42
}

# --------------------------
# Training loop (1 boosting round per loop) with robust feval handling
# --------------------------
train_losses = []
val_losses = []
best_val_loss = float("inf")
booster = None  # will hold the current booster

# Some xgboost versions accept feval in xgb.train, some raise TypeError.
# We'll attempt with feval first; if that fails, we'll fallback to calling xgb.train()
# without feval and compute metric manually via booster.predict.
supports_feval = True

for round_idx in range(1, EPOCHS + 1):
    try:
        # If supports_feval True, use feval to record metric automatically
        if supports_feval:
            booster = xgb.train(
                params,
                dtrain,
                num_boost_round=1,
                xgb_model=booster,
                obj=energy_fraction_objective,
                feval=energy_fraction_metric,    # may raise TypeError on some versions
                evals=[(dtrain, "train"), (dval, "val")],
                verbose_eval=False
            )
            # If we reached here, feval worked.
            # Extract metric values from the returned booster history is not trivial,
            # so we'll compute preds manually (consistent).
            tr_preds = booster.predict(dtrain)
            val_preds = booster.predict(dval)
        else:
            # fallback path (shouldn't be reached first iteration)
            raise TypeError("feval not supported")
    except TypeError as e:
        # feval unsupported by this xgboost version — use fallback mode
        supports_feval = False
        if booster is None:
            booster = xgb.train(
                params,
                dtrain,
                num_boost_round=1,
                xgb_model=None,
                obj=energy_fraction_objective,
                evals=[(dtrain, "train"), (dval, "val")],
                verbose_eval=False
            )
        else:
            booster = xgb.train(
                params,
                dtrain,
                num_boost_round=1,
                xgb_model=booster,
                obj=energy_fraction_objective,
                evals=[(dtrain, "train"), (dval, "val")],
                verbose_eval=False
            )

        tr_preds = booster.predict(dtrain)
        val_preds = booster.predict(dval)

    # compute our energy-fraction metric manually for stable tracking
    tr_loss = np.mean(((tr_preds - y_train) ** 2) / (y_train + EPS))
    va_loss = np.mean(((val_preds - y_val) ** 2) / (y_val + EPS))

    train_losses.append(float(tr_loss))
    val_losses.append(float(va_loss))

    # save losses to disk after each epoch so you can inspect anytime
    np.save(TRAIN_LOSS_PATH, np.array(train_losses))
    np.save(VAL_LOSS_PATH, np.array(val_losses))

    print(f"Epoch {round_idx}/{EPOCHS} | Train Loss: {tr_loss:.6f} | Val Loss: {va_loss:.6f}")

    # Save best model + predictions when validation improves
    if va_loss < best_val_loss:
        best_val_loss = va_loss
        booster.save_model(BEST_MODEL_PATH)
        np.save(BEST_PRED_PATH, val_preds)
        print(f"  -> New best model saved (val_loss={va_loss:.6f})")

# --------------------------
# Final evaluation & plot
# --------------------------
print(f"Training finished. Best validation loss: {best_val_loss:.6f}")

# Plot loss curves
if PLOT_LOSS_CURVE:
    plt.figure(figsize=(8, 5))
    plt.plot(range(1, len(train_losses) + 1), train_losses, label="Train energy-fraction loss")
    plt.plot(range(1, len(val_losses) + 1),   val_losses,   label="Val energy-fraction loss")
    plt.xlabel("Epoch")
    plt.ylabel("Energy-fraction loss")
    plt.title("Training vs Validation Energy-fraction Loss")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(LOSS_PLOT_PATH)
    print(f"Saved loss plot to {LOSS_PLOT_PATH}")

# Save final arrays (redundant but handy)
np.save(TRAIN_LOSS_PATH, np.array(train_losses))
np.save(VAL_LOSS_PATH, np.array(val_losses))

print("All done.")


