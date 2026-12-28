import os, csv, time, json, random
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from dataset import ISICDataset
from unet import UNet

def set_seed(s=42):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
set_seed(42)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "isic2017")
OUT  = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Exp2 (Dice-only) на: {DEVICE.upper()}")

SIZE, BATCH, EPOCHS, LR, BASE = (96, 96), 8, 10, 1e-4, 32

train_loader = DataLoader(ISICDataset(f"{DATA}/train/images", f"{DATA}/train/masks", SIZE, True),
                          BATCH, shuffle=True, num_workers=0)
val_loader   = DataLoader(ISICDataset(f"{DATA}/val/images",   f"{DATA}/val/masks",   SIZE, False),
                          BATCH, shuffle=False, num_workers=0)

model = UNet(base=BASE).to(DEVICE)

def dice_loss(logits, target, eps=1e-6):
    p = torch.sigmoid(logits)
    inter = (p * target).sum(dim=(1,2,3))
    union = p.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))
    return 1 - (2*inter + eps) / (union + eps)

def crit(logits, target):
    return dice_loss(logits, target).mean()

def dice_coef(logits, target, thr=0.5, eps=1e-6):
    p = (torch.sigmoid(logits) > thr).float()
    inter = (p * target).sum(dim=(1,2,3))
    union = p.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))
    return ((2*inter + eps) / (union + eps)).mean().item()

opt = optim.Adam(model.parameters(), lr=LR)
sch = optim.lr_scheduler.ReduceLROnPlateau(opt, "max", factor=0.5, patience=2)

start_epoch, best, wait, history = 1, 0.0, 0, []
print("Начинаем обучение с эпохи 1 (без чекпоинта)")

HIST_CSV = os.path.join(OUT, "exp2_history.csv")

for ep in range(start_epoch, EPOCHS + 1):
    t0 = time.time()

    model.train(); tl = 0.0
    for i, (im, mk) in enumerate(train_loader, 1):
        im, mk = im.to(DEVICE), mk.to(DEVICE)  # <- отступ 8 пробелов (или 2 таба)
        opt.zero_grad()
        loss = crit(model(im), mk)
        loss.backward(); opt.step()
        tl += loss.item() * im.size(0)
        
        if i % 50 == 0:
            print(f"  батч {i}/{len(train_loader)} | loss={loss.item():.4f}", flush=True)
    tl /= len(train_loader.dataset)

    model.eval(); vl = vd = 0.0
    with torch.no_grad():
        for im, mk in val_loader:
            im, mk = im.to(DEVICE), mk.to(DEVICE)
            lg = model(im)
            vl += crit(lg, mk).item() * im.size(0)
            vd += dice_coef(lg, mk) * im.size(0)
    vl /= len(val_loader.dataset); vd /= len(val_loader.dataset)
    sch.step(vd)

    dt = time.time() - t0
    print(f"Exp2 Эпоха {ep:02d} | train={tl:.4f} | val={vl:.4f} | dice={vd:.4f} | {dt:.0f}s")
    history.append(dict(epoch=ep, train_loss=tl, val_loss=vl, val_dice=vd, time_s=dt))

    with open(HIST_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=history[0].keys()); w.writeheader(); w.writerows(history)

    if vd > best:
        best, wait = vd, 0
        torch.save(model.state_dict(), os.path.join(OUT, "exp2_best.pth"))
    else:
        wait += 1
        if wait >= 3:
            print("Early stopping"); break

with open(os.path.join(OUT, "exp2_config.json"), "w") as f:
    json.dump({"size": SIZE, "batch": BATCH, "epochs": EPOCHS, "lr": LR,
               "base": BASE, "loss": "dice_only", "device": DEVICE}, f, indent=2)

print(f"\nExp2 лучший val Dice: {best:.4f}")