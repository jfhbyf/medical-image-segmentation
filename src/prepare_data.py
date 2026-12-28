import os, glob, shutil, random, zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW  = os.path.join(ROOT, "data", "raw")
DATA = os.path.join(ROOT, "data", "isic2017")

for z in glob.glob(os.path.join(RAW, "*.zip")):
    print("Распаковка:", os.path.basename(z))
    with zipfile.ZipFile(z) as zf:
        zf.extractall(RAW)

all_imgs = [p for p in glob.glob(os.path.join(RAW, "**", "*.jpg"), recursive=True)
            if "segmentation" not in p.lower() and "groundtruth" not in p.lower()]
all_masks = [p for p in glob.glob(os.path.join(RAW, "**", "*.png"), recursive=True)
             if "segmentation" in p.lower() or "groundtruth" in p.lower()]

def key(p):
    return os.path.basename(p).split(".")[0].replace("_segmentation", "").replace("_Part1_GroundTruth", "")

mask_by_key = {key(m): m for m in all_masks}
pairs = [(i, mask_by_key[key(i)]) for i in all_imgs if key(i) in mask_by_key]
print(f"\nНайдено пар (изображение+маска): {len(pairs)}")

if len(pairs) < 100:
    raise SystemExit("ОШИБКА: Слишком мало пар. Проверьте, что вы скачали правильные архивы в data/raw/")

random.seed(42)
random.shuffle(pairs)
n = len(pairs)
n_tr, n_va = int(0.8 * n), int(0.1 * n)
splits = {"train": pairs[:n_tr], "val": pairs[n_tr:n_tr+n_va], "test": pairs[n_tr+n_va:]}

for split, ps in splits.items():
    os.makedirs(os.path.join(DATA, split, "images"), exist_ok=True)
    os.makedirs(os.path.join(DATA, split, "masks"), exist_ok=True)
    for img, msk in ps:
        shutil.copy(img, os.path.join(DATA, split, "images", os.path.basename(img)))
        shutil.copy(msk, os.path.join(DATA, split, "masks",  os.path.basename(msk)))
    print(f"  {split}: {len(ps)} пар")

print("\nГотово! Данные подготовлены.")