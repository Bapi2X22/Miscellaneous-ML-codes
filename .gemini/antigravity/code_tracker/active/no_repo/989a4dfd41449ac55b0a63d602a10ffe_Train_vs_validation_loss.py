ò	import numpy as np
import matplotlib.pyplot as plt

# Load both files
f1 = np.load("summaries_old.npz")
f2 = np.load("summaries_old_v2.npz")
f3 = np.load("summaries.npz")

# Slice from index 5 onward for f2


# Keep full arrays from f1
epoch_1 = f1["epoch"][5:]
train_loss_1 = f1["train_loss"][5:]
valid_loss_1 = f1["valid_loss"][5:]

epoch_2 = f2["epoch"]+epoch_1[-1]
train_loss_2 = f2["train_loss"]
valid_loss_2 = f2["valid_loss"]

epoch_3 = f3["epoch"]+epoch_2[-1]
train_loss_3 = f3["train_loss"]
valid_loss_3 = f3["valid_loss"]

# Concatenate
epoch_all = np.concatenate([epoch_1, epoch_2, epoch_3])
train_loss_all = np.concatenate([train_loss_1, train_loss_2, train_loss_3])
valid_loss_all = np.concatenate([valid_loss_1, valid_loss_2, valid_loss_3])

# # Optional: save to new file
# np.savez("summaries_combined.npz",
#          epoch=epoch_all,
#          train_loss=train_loss_all,
#          valid_loss=valid_loss_all)



# Plot
plt.figure(figsize=(8, 5))

plt.plot(epoch_all, train_loss_all, label = "Train_loss")
plt.plot(epoch_all, valid_loss_all, label = "Valid_loss")
plt.xlabel("Epoch")
plt.ylabel("MRE loss")
plt.legend()
plt.title('Training and Validation Loss over Epochs [DRN]')
plt.legend()
plt.grid(True)
plt.savefig("Train_vs_Valid_loss.png")

ò	2@file:///home/bbapi/pickles/A100_test/Train_vs_validation_loss.py