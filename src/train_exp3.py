import os, csv, time, json, random
import numpy as np
import torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from dataset import ISICDataset
from attention_unet import AttentionUNet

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
print(f"Exp3 (Attention U-Net) на: {DEVICE.upper()}")

SIZE, BATCH, EPOCHS, LR, BASE = (96, 96), 8, 10, 1e-4, 32

train_loader = DataLoader(ISICDataset(f"{DATA}/train/images", f"{DATA}/train/masks", SIZE, True),
                          BATCH, shuffle=True, num_workers=0)
val_loader   = DataLoader(ISICDataset(f"{DATA}/val/images",   f"{DATA}/val/masks",   SIZE, False),
                          BATCH, shuffle=False, num_workers=0)

model = AttentionUNet(base=BASE).to(DEVICE)

bce = nn.BCEWithLogitsLoss()
def dice_loss(l, t, eps=1e-6):
    p = torch.sigmoid(l); i = (p*t).sum((1,2,3)); u = p.sum((1,2,3)) + t.sum((1,2,3))
    return (1 - (2*i+eps)/(u+eps)).mean()
def crit(l, t): return bce(l, t) + dice_loss(l, t)

def dice_coef(l, t, thr=0.5, eps=1e-6):
    p = (torch.sigmoid(l)>thr).float(); i = (p*t).sum((1,2,3)); u = p.sum((1,2,3)) + t.sum((1,2,3))
    return ((2*i+eps)/(u+eps)).mean().item()

opt = optim.Adam(model.parameters(), lr=LR)
sch = optim.lr_scheduler.ReduceLROnPlateau(opt, "max", factor=0.5, patience=2)

print("Начинаем обучение Exp3 с эпохи 1 (без чекпоинта)")
history = []
best = 0.0
wait = 0

HIST_CSV = os.path.join(OUT, "exp3_history.csv")

for ep in range(1, EPOCHS + 1):
    t0 = time.time()
    model.train(); tl = 0.0
    for i, (im, mk) in enumerate(train_loader, 1):
        im, mk = im.to(DEVICE), mk.to(DEVICE)
        opt.zero_grad()
        loss = crit(model(im), mk)
        loss.backward(); opt.step()
        tl += loss.item() * im.size(0)
        if i % 50 == 0 or i == len(train_loader):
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
    print(f"Exp3 Эпоха {ep:02d} | train={tl:.4f} | val={vl:.4f} | dice={vd:.4f} | {dt:.0f}s")
    history.append(dict(epoch=ep, train_loss=tl, val_loss=vl, val_dice=vd, time_s=dt))
    
    with open(HIST_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=history[0].keys()); w.writeheader(); w.writerows(history)

    if vd > best:
        best, wait = vd, 0
        torch.save(model.state_dict(), os.path.join(OUT, "exp3_best.pth"))
    else:
        wait += 1
        if wait >= 3:
            print("Early stopping"); break

with open(os.path.join(OUT, "exp3_config.json"), "w") as f:
    json.dump({"size": SIZE, "batch": BATCH, "epochs": EPOCHS, "lr": LR,
               "base": BASE, "loss": "bce+dice", "arch": "attention_unet", "device": DEVICE}, f, indent=2)
print(f"\nExp3 лучший val Dice: {best:.4f}")