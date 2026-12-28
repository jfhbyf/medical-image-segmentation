import os, cv2, numpy as np, torch
from torch.utils.data import Dataset

class ISICDataset(Dataset):
    def __init__(self, img_dir, mask_dir, size=(160, 160), augment=False):
        imgs = {os.path.basename(f).split(".")[0]: os.path.join(img_dir, f)
                for f in os.listdir(img_dir) if f.lower().endswith((".jpg", ".jpeg"))}
        msks = {os.path.basename(f).replace("_segmentation", "").split(".")[0]: os.path.join(mask_dir, f)
                for f in os.listdir(mask_dir) if f.lower().endswith(".png")}
        keys = sorted(set(imgs) & set(msks))
        assert len(keys) > 0, f"Нет пар в {img_dir} / {mask_dir}"
        self.ip = [imgs[k] for k in keys]
        self.mp = [msks[k] for k in keys]
        self.size, self.augment = size, augment
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        self.std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __len__(self): return len(self.ip)

    def __getitem__(self, i):
        im = cv2.cvtColor(cv2.imread(self.ip[i]), cv2.COLOR_BGR2RGB)
        mk = cv2.imread(self.mp[i], cv2.IMREAD_GRAYSCALE)
        im = cv2.resize(im, self.size)
        mk = cv2.resize(mk, self.size, interpolation=cv2.INTER_NEAREST)
        mk = (mk > 127).astype(np.float32)
        if self.augment:
            if np.random.rand() > 0.5: im, mk = np.fliplr(im), np.fliplr(mk)
            if np.random.rand() > 0.5: im, mk = np.flipud(im), np.flipud(mk)
        im = (im / 255.0 - self.mean) / self.std
        return (torch.from_numpy(im).permute(2, 0, 1).float(),
                torch.from_numpy(mk.copy()).unsqueeze(0).float())