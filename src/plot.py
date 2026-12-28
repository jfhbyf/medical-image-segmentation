import os, pandas as pd, matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")
h = pd.read_csv(os.path.join(OUT, "history.csv"))

fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].plot(h.epoch, h.train_loss, label="Train")
ax[0].plot(h.epoch, h.val_loss, label="Val")
ax[0].set(xlabel="Эпоха", ylabel="Loss"); ax[0].legend(); ax[0].grid()
ax[1].plot(h.epoch, h.val_dice, color="green")
ax[1].set(xlabel="Эпоха", ylabel="Val Dice"); ax[1].grid()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "training_curves.png"), dpi=150)
print("График сохранен в outputs/training_curves.png")