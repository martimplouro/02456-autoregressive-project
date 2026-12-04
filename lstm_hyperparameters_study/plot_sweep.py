import os

import matplotlib.pyplot as plt
import pandas as pd

RUNS = [
    ("e40_ref",            "h128, 2 layers, d0.15"),
    ("e40_drop030",        "h128, 2 layers, d0.30"),
    ("e40_h256",           "h256, 2 layers, d0.15"),
    ("e40_l3",             "h128, 3 layers, d0.15"),
    ("s2_l3_e80",          "h128, 3 layers, d0.15"),
    ("s2_h256_d030_lr3e4", "h256, 2 layers, d0.30, lr 3e-4"),
    ("s2_h256_d030",       "h256, 2 layers, d0.30"),
    ("s2_h256_l3_d030",    "h256, 3 layers, d0.30"),
]

WINNER = "s2_h256_l3_d030"

curves = {}
for name, label in RUNS:
    path = f"lstm_{name}_losses.csv"
    if os.path.exists(path):
        curves[name] = pd.read_csv(path)
    else:
        print(f"skipping {path} (not found)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# left: validation loss for every run in the sweep
for name, label in RUNS:
    if name not in curves:
        continue
    d = curves[name]
    i = d["val_loss"].idxmin()
    ax1.plot(d["epoch"], d["val_loss"],
             linewidth=2.4 if name == WINNER else 1.2,
             label=f"{label}, {len(d)} ep ({d['val_loss'][i]:.4f})")

ax1.set_xlabel("epoch")
ax1.set_ylabel("validation loss (nats per token)")
ax1.set_title("Hyperparameter study: validation loss over epochs")
ax1.set_ylim(1.35, 1.80)
ax1.legend(fontsize=7)
ax1.grid(alpha=0.3)

# right: train vs validation for the selected model
d = curves[WINNER]
i = d["val_loss"].idxmin()

ax2.plot(d["epoch"], d["train_loss"], linestyle="--", label="train")
ax2.plot(d["epoch"], d["val_loss"], label="validation")
ax2.axvline(d["epoch"][i], linestyle="--", color="grey", linewidth=1)
ax2.annotate(f"best {d['val_loss'][i]:.4f}\nepoch {int(d['epoch'][i])}",
             (d["epoch"][i], d["val_loss"][i]),
             textcoords="offset points", xytext=(14, 10), fontsize=9)

ax2.set_xlabel("epoch")
ax2.set_ylabel("loss (nats per token)")
ax2.set_title(f"Selected model: h256, 3 layers, dropout 0.30 (80 epochs)")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig("lstm_sweep.png")
print("wrote lstm_sweep.png")