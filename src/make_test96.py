import os
import cv2

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "data", "isic2017", "test")
DST = os.path.join(ROOT, "data", "isic2017", "test96")
os.makedirs(os.path.join(DST, "images"), exist_ok=True)
os.makedirs(os.path.join(DST, "masks"), exist_ok=True)

for f in os.listdir(os.path.join(SRC, "images")):
    if not f.lower().endswith((".jpg", ".jpeg", ".png")):
        continue
    img = cv2.imread(os.path.join(SRC, "images", f))
    img = cv2.resize(img, (96, 96), interpolation=cv2.INTER_AREA)
    cv2.imwrite(os.path.join(DST, "images", f), img, [cv2.IMWRITE_JPEG_QUALITY, 85])

for f in os.listdir(os.path.join(SRC, "masks")):
    if not f.lower().endswith(".png"):
        continue
    m = cv2.imread(os.path.join(SRC, "masks", f), cv2.IMREAD_GRAYSCALE)
    m = cv2.resize(m, (96, 96), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(os.path.join(DST, "masks", f), m)

print("Готово: test96")