import matplotlib.pyplot as plt
import pandas as pd

SETS = ["control_shuffled", "mlp_unguided", "lstm_unguided", "control_real"]

# AlphaFold pLDDT colours
COLORS = {
    "control_shuffled":"#FF7D45",
    "mlp_unguided": "#FFDB13",
    "lstm_unguided": "#65CBF3",
    "control_real": "#0053D6",
}

plddt = {}
for name in SETS:
    plddt[name] = pd.read_csv(f"results/eval/{name}/eval.csv")["mean_plddt"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

for name in SETS:
    ax1.hist(plddt[name], bins=30, range=(20, 100), alpha=0.6, color=COLORS[name],
             label=f"{name} (mean {plddt[name].mean():.1f})")

ax1.set_xlabel("mean pLDDT")
ax1.set_ylabel("number of sequences")
ax1.set_title("ESMFold confidence")
ax1.legend(fontsize=8)

box = ax2.boxplot([plddt[name] for name in SETS], patch_artist=True)
for patch, name in zip(box["boxes"], SETS):
    patch.set_facecolor(COLORS[name])
    patch.set_alpha(0.6)

ax2.set_xticklabels(SETS, rotation=20, fontsize=8)
ax2.set_ylabel("mean pLDDT")
ax2.set_title("pLDDT by sample set")

plt.tight_layout()
plt.savefig("results/plddt_comparison.png")
print("wrote results/plddt_comparison.png")

for name in SETS:
    p = plddt[name]
    print(f"{name:18s} mean {p.mean():5.1f}  median {p.median():5.1f}  frac>70 {(p > 70).mean():.2f}")