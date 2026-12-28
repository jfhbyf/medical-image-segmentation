import os, csv, time, torch, torch.nn as nn, torch.optim as optim
from torch.utils.data import DataLoader
from dataset import ISICDataset
from unet import UNet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "isic2017"); OUT = os.path.join(ROOT, "outputs")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Обучение на: {DEVICE.upper()}")

SIZE, BATCH, EPOCHS, LR = (128, 128), 4, 15, 1e-4
train_loader = DataLoader(ISICDataset(f"{DATA}/train/images", f"{DATA}/train/masks", SIZE, True), BATCH, shuffle=True)
val_loader   = DataLoader(ISICDataset(f"{DATA}/val/images",   f"{DATA}/val/masks",   SIZE, False), BATCH, shuffle=False)

model = UNet(base=48).to(DEVICE)
bce = nn.BCEWithLogitsLoss()
def dice_loss(l, t, eps=1e-6):
    p = torch.sigmoid(l); i = (p*t).sum((1,2,3)); u = p.sum((1,2,3)) + t.sum((1,2,3))
    return (1 - (2*i+eps)/(u+eps)).mean()
def crit(l, t): return bce(l, t) + dice_loss(l, t)
def dice_coef(l, t, thr=0.5, eps=1e-6):
    p = (torch.sigmoid(l)>thr).float(); i = (p*t).sum((1,2,3)); u = p.sum((1,2,3)) + t.sum((1,2,3))
    return ((2*i+eps)/(u+eps)).mean().item()

opt = optim.Adam(model.parameters(), lr=LR)
sch = optim.lr_scheduler.ReduceLROnPlateau(opt, "max", factor=0.5, patience=4)

history, best, wait = [], 0.0, 0
for ep in range(1, EPOCHS + 1):
    model.train(); tl = 0
    for im, mk in train_loader:
        im, mk = im.to(DEVICE), mk.to(DEVICE); opt.zero_grad()
        loss = crit(model(im), mk); loss.backward(); opt.step(); tl += loss.item() * im.size(0)
    tl /= len(train_loader.dataset)

    model.eval(); vl = vd = 0
    with torch.no_grad():
        for im, mk in val_loader:
            im, mk = im.to(DEVICE), mk.to(DEVICE); lg = model(im)
            vl += crit(lg, mk).item() * im.size(0); vd += dice_coef(lg, mk) * im.size(0)
    vl /= len(val_loader.dataset); vd /= len(val_loader.dataset)
    sch.step(vd)
    print(f"Эпоха {ep:02d} | train={tl:.4f} | val={vl:.4f} | dice={vd:.4f}")
    history.append(dict(epoch=ep, train_loss=tl, val_loss=vl, val_dice=vd))
    if vd > best:
        best, wait = vd, 0
        torch.save(model.state_dict(), os.path.join(OUT, "best_unet.pth"))
    else:
        wait += 1
        if wait >= 8: print("Ранняя остановка"); break

with open(os.path.join(OUT, "history.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=history[0].keys()); w.writeheader(); w.writerows(history)
print(f"\nЛучший val Dice: {best:.4f}")