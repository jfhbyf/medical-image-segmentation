import os, glob, json, numpy as np, cv2, matplotlib.pyplot as plt
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "isic2017"); OUT = os.path.join(ROOT, "outputs")
os.makedirs(OUT, exist_ok=True)

mask_paths = sorted(glob.glob(os.path.join(DATA, "train", "masks", "*.png")))
img_paths  = sorted(glob.glob(os.path.join(DATA, "train", "images", "*.jpg")))

areas = [(cv2.imread(p, cv2.IMREAD_GRAYSCALE) > 127).mean() for p in tqdm(mask_paths, desc="Анализ масок")]
areas = np.array(areas)
stats = {"mean": float(areas.mean()), "std": float(areas.std()), "min": float(areas.min()), "max": float(areas.max()),
         "pct_lt_5": float((areas < 0.05).mean() * 100), "pct_gt_50": float((areas > 0.50).mean() * 100)}
print("\nСтатистика:\n", json.dumps(stats, indent=2))
with open(os.path.join(OUT, "eda_stats.json"), "w") as f: json.dump(stats, f, indent=2)

fig, ax = plt.subplots(3, 3, figsize=(9, 9))
for a, i in zip(ax.ravel(), np.random.RandomState(0).choice(len(img_paths), 9, replace=False)):
    im = cv2.cvtColor(cv2.imread(img_paths[i]), cv2.COLOR_BGR2RGB)
    mk = cv2.imread(mask_paths[i], cv2.IMREAD_GRAYSCALE)
    a.imshow(cv2.resize(im, (256, 256))); a.imshow(cv2.resize(mk, (256, 256)), alpha=0.4, cmap="Reds")
    a.set_title(f"area={areas[i]:.1%}"); a.axis("off")
plt.tight_layout(); plt.savefig(os.path.join(OUT, "eda_examples.png"), dpi=150)
print("Сохранено: outputs/eda_examples.png")