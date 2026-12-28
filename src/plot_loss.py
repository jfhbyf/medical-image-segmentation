import pandas as pd
import matplotlib.pyplot as plt
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

# Данные Baseline (из твоего лога, так как CSV может быть перезаписан)
df1 = pd.DataFrame({
    'epoch': list(range(1, 16)),
    'train_loss': [0.9453, 0.6911, 0.5606, 0.4838, 0.4230, 0.3862, 0.3701, 0.3588, 0.3458, 0.3319, 0.3276, 0.3303, 0.3206, 0.3133, 0.3064],
    'val_loss': [0.8010, 0.6068, 0.4493, 0.4451, 0.4065, 0.4025, 0.3989, 0.3601, 0.3480, 0.3612, 0.3536, 0.3443, 0.3257, 0.3343, 0.3355]
})

df2 = pd.read_csv(os.path.join(OUT, "exp2_history.csv"))
df3 = pd.read_csv(os.path.join(OUT, "exp3_history.csv"))

plt.figure(figsize=(12, 5))

# Train Loss (пунктиром)
plt.plot(df1['epoch'], df1['train_loss'], '--', color='blue', alpha=0.5, label='Baseline Train Loss')
plt.plot(df2['epoch'], df2['train_loss'], '--', color='orange', alpha=0.5, label='Exp 2 Train Loss')
plt.plot(df3['epoch'], df3['train_loss'], '--', color='green', alpha=0.5, label='Exp 3 Train Loss')

# Val Loss (жирным)
plt.plot(df1['epoch'], df1['val_loss'], '-', color='blue', linewidth=2, label='Baseline Val Loss')
plt.plot(df2['epoch'], df2['val_loss'], '-', color='orange', linewidth=2, label='Exp 2 Val Loss')
plt.plot(df3['epoch'], df3['val_loss'], '-', color='green', linewidth=2, label='Exp 3 Val Loss')

plt.title("Динамика Loss (Train и Validation) по эпохам")
plt.xlabel("Эпоха")
plt.ylabel("Loss")
plt.xticks(range(1, 16))
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()

plot_path = os.path.join(OUT, "history_loss_comparison.png")
plt.savefig(plot_path, dpi=300)
print(f"График лосса сохранен: {plot_path}")