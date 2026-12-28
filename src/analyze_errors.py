import os
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from dataset import ISICDataset
from attention_unet import AttentionUNet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "isic2017")
OUT = os.path.join(ROOT, "outputs")
DEVICE = "cpu"

# Загружаем лучшую модель (Exp 3)
print("Загрузка модели Attention U-Net...")
model = AttentionUNet(base=32).to(DEVICE)
model.load_state_dict(torch.load(os.path.join(OUT, "exp3_best.pth"), map_location=DEVICE))
model.eval()

# Загружаем тестовый датасет
test_ds = ISICDataset(f"{DATA}/test/images", f"{DATA}/test/masks", (96, 96))
test_loader = DataLoader(test_ds, 1, shuffle=False)

# Ищем 10 картинок с самой низкой метрикой Dice
print("Поиск 10 худших предсказаний...")
errors = []
with torch.no_grad():
    for i, (im, mk) in enumerate(test_loader):
        im, mk = im.to(DEVICE), mk.to(DEVICE)
        pr = (torch.sigmoid(model(im)) > 0.5).float()
        
        # Считаем Dice
        tp = (pr * mk).sum().item()
        dice = 2 * tp / (pr.sum().item() + mk.sum().item() + 1e-6)
        errors.append((dice, i, im.cpu(), mk.cpu(), pr.cpu()))

# Сортируем по возрастанию Dice (худшие в начале)
errors.sort(key=lambda x: x[0])
worst_errors = errors[:10]

# Рисуем коллаж (10 строк, 3 столбца)
print("Генерация коллажа ошибок...")
fig, axes = plt.subplots(10, 3, figsize=(12, 30))

for idx, (dice_score, img_idx, im, mk, pr) in enumerate(worst_errors):
    # Денормализация изображения для отображения
    img = im[0].permute(1, 2, 0).numpy()
    img = img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
    img = np.clip(img, 0, 1)
    
    # Оригинал
    axes[idx, 0].imshow(img)
    axes[idx, 0].set_title(f"Original (idx={img_idx})", fontsize=10)
    axes[idx, 0].axis('off')
    
    # Ground Truth
    axes[idx, 1].imshow(mk[0, 0], cmap='gray')
    axes[idx, 1].set_title("Ground Truth", fontsize=10)
    axes[idx, 1].axis('off')
    
    # Prediction
    axes[idx, 2].imshow(pr[0, 0], cmap='gray')
    axes[idx, 2].set_title(f"Prediction (Dice={dice_score:.2f})", fontsize=10)
    axes[idx, 2].axis('off')

plt.tight_layout()
plot_path = os.path.join(OUT, "error_analysis.png")
plt.savefig(plot_path, dpi=150, bbox_inches='tight')
print(f"Коллаж успешно сохранен: {plot_path}")