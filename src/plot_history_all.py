import pandas as pd
import matplotlib.pyplot as plt
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "outputs")

# --- 1. Данные Baseline (взяты из твоего лога в консоли) ---
baseline_data = {
    'epoch': list(range(1, 16)),
    'val_dice': [0.6865, 0.8037, 0.8222, 0.8123, 0.8223, 0.8247, 0.8275, 0.8370, 0.8474, 0.8377, 0.8424, 0.8465, 0.8539, 0.8484, 0.8526],
    'val_loss': [0.8010, 0.6068, 0.4493, 0.4451, 0.4065, 0.4025, 0.3989, 0.3601, 0.3480, 0.3612, 0.3536, 0.3443, 0.3257, 0.3343, 0.3355]
}
df1 = pd.DataFrame(baseline_data)

# --- 2. Загружаем Exp 2 и Exp 3 из CSV ---
df2 = pd.read_csv(os.path.join(OUT, "exp2_history.csv"))
df3 = pd.read_csv(os.path.join(OUT, "exp3_history.csv"))

# --- 3. Строим график ---
plt.figure(figsize=(12, 6))

# Baseline (синий, пунктир)
plt.plot(df1['epoch'], df1['val_dice'], marker='^', linewidth=2, linestyle='--',
         label='Baseline (U-Net base=48, BCE+Dice)')

# Exp 2 (оранжевый)
plt.plot(df2['epoch'], df2['val_dice'], marker='o', linewidth=2,
         label='Exp 2 (U-Net base=32, Dice-only)')

# Exp 3 (зеленый)
plt.plot(df3['epoch'], df3['val_dice'], marker='s', linewidth=2,
         label='Exp 3 (Attention U-Net, BCE+Dice)')

plt.title("Сравнение динамики Val Dice по эпохам для трех экспериментов")
plt.xlabel("Эпоха")
plt.ylabel("Val Dice")
plt.xticks(range(1, 16)) # Baseline шел 15 эпох, растянем ось
plt.grid(True, linestyle='--', alpha=0.7)
plt.legend(loc='lower right')
plt.tight_layout()

# Сохраняем
plot_path = os.path.join(OUT, "history_dice_comparison_all.png")
plt.savefig(plot_path, dpi=300)
print(f"График со всеми тремя моделями сохранен: {plot_path}")