import os, json, numpy as np, torch
from torch.utils.data import DataLoader
from dataset import ISICDataset
from attention_unet import AttentionUNet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "isic2017")
OUT = os.path.join(ROOT, "outputs")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

test_loader = DataLoader(ISICDataset(f"{DATA}/test/images", f"{DATA}/test/masks", (96, 96)), 8, shuffle=False)

model = AttentionUNet(base=32).to(DEVICE)
ckpt_path = os.path.join(OUT, "exp3_best.pth")
print(f"Загрузка весов из: {ckpt_path}")
model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
model.eval()

d, i_, s, p = [], [], [], []
with torch.no_grad():
    for im, mk in test_loader:
        im, mk = im.to(DEVICE), mk.to(DEVICE)
        pr = (torch.sigmoid(model(im)) > 0.5).float()
        for a, b in zip(pr, mk):
            tp = (a * b).sum().item()
            fp = (a * (1 - b)).sum().item()
            fn = ((1 - a) * b).sum().item()
            tn = ((1 - a) * (1 - b)).sum().item()
            d.append(2 * tp / (2 * tp + fp + fn + 1e-6))
            i_.append(tp / (tp + fp + fn + 1e-6))
            s.append(tp / (tp + fn + 1e-6))
            p.append(tn / (tn + fp + 1e-6))

metrics = {
    "dice_mean": float(np.mean(d)),
    "iou_mean": float(np.mean(i_)),
    "sensitivity": float(np.mean(s)),
    "specificity": float(np.mean(p)),
    "model": "Attention U-Net base=32, BCE+Dice (Exp3)",
    "resolution": "96x96",
    "checkpoint": "exp3_best.pth"
}

print("\nМетрики Exp3 на тесте:\n", json.dumps(metrics, indent=2))

metrics_path = os.path.join(OUT, "metrics_exp3.json")
with open(metrics_path, "w") as f:
    json.dump(metrics, f, indent=2)
print(f"\nМетрики сохранены в: {metrics_path}")