from pathlib import Path
import re

ROOT = Path(r"D:\coursework\data\isic2017")
SPLITS = ["train", "val", "test"]


def normalize_id(path):
    name = path.stem.lower()

    # Убираем типичные суффиксы масок
    name = re.sub(
        r"[_-](segmentation|mask|gt|label)$",
        "",
        name
    )
    return name


def get_ids(folder):
    files = [p for p in folder.iterdir() if p.is_file()]
    result = {}

    for path in files:
        key = normalize_id(path)
        result.setdefault(key, []).append(path.name)

    return result


image_ids = {}

for split in SPLITS:
    image_dir = ROOT / split / "images"
    mask_dir = ROOT / split / "masks"

    images = get_ids(image_dir)
    masks = get_ids(mask_dir)

    image_ids[split] = set(images)

    paired = set(images) & set(masks)
    missing_masks = set(images) - set(masks)
    missing_images = set(masks) - set(images)

    print(f"\n{split.upper()}")
    print("Изображений:", sum(map(len, images.values())))
    print("Масок:", sum(map(len, masks.values())))
    print("Совпавших ID:", len(paired))
    print("Изображений без маски:", len(missing_masks))
    print("Масок без изображения:", len(missing_images))

    if missing_masks:
        print("Примеры изображений без пары:",
              [images[x][0] for x in list(missing_masks)[:5]])

    if missing_images:
        print("Примеры масок без пары:",
              [masks[x][0] for x in list(missing_images)[:5]])

    duplicates = {
        k: v for k, v in {**images, **masks}.items()
        if len(v) > 1
    }
    if duplicates:
        print("Внимание: найдены повторяющиеся нормализованные ID.")


print("\nПЕРЕСЕЧЕНИЯ МЕЖДУ ВЫБОРКАМИ")

for i, a in enumerate(SPLITS):
    for b in SPLITS[i + 1:]:
        print(a, "/", b, ":", len(image_ids[a] & image_ids[b]))