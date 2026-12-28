import os, json, csv
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
try:
    from scipy.ndimage import binary_erosion, distance_transform_edt
except ImportError as exc:
    raise SystemExit('Для расчёта HD95 установите SciPy: pip install scipy') from exc
from torch.utils.data import DataLoader
from dataset import ISICDataset
from attention_unet import AttentionUNet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "isic2017")
OUT = os.path.join(ROOT, "outputs")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("DEVICE:", DEVICE)
torch.manual_seed(42); np.random.seed(42)

# 1. Загрузка модели
model = AttentionUNet(base=32).to(DEVICE)
model.load_state_dict(torch.load(os.path.join(OUT, "exp3_best.pth"), map_location=DEVICE))
model.eval()

# По умолчанию используем test96 (JPEG q=85), чтобы сопоставить HD95
# с уже приведёнными в отчёте метриками Stage 4. Для проверки исходного
# теста можно перед запуском задать переменную ISIC_TEST_SPLIT=test.
TEST_SPLIT = os.environ.get("ISIC_TEST_SPLIT", "test96")
test_images_dir = os.path.join(DATA, TEST_SPLIT, "images")
test_masks_dir = os.path.join(DATA, TEST_SPLIT, "masks")
if not os.path.isdir(test_images_dir) or not os.path.isdir(test_masks_dir):
    raise FileNotFoundError(f"Не найдены каталоги тестовой выборки: {TEST_SPLIT}")
test_ds = ISICDataset(test_images_dir, test_masks_dir, (96, 96))
test_loader = DataLoader(test_ds, 8, shuffle=False)


def mask_surface(mask):
    """Граница бинарной маски по 4-связной окрестности."""
    mask = np.asarray(mask, dtype=bool)
    structure = np.array([[0, 1, 0],
                          [1, 1, 1],
                          [0, 1, 0]], dtype=bool)
    eroded = binary_erosion(mask, structure=structure, border_value=0)
    return mask & ~eroded


def calculate_hd95(pred_mask, target_mask, pixel_spacing=(1.0, 1.0)):
    """
    Симметричное HD95 в пикселях:
    max(P95(predicted boundary -> GT boundary),
        P95(GT boundary -> predicted boundary)).

    Если одна маска пуста, используется штраф, равный диагонали изображения.
    Если обе маски пусты, расстояние равно 0.
    """
    pred_mask = np.asarray(pred_mask, dtype=bool)
    target_mask = np.asarray(target_mask, dtype=bool)

    h, w = target_mask.shape
    diagonal_penalty = float(np.hypot((h - 1) * pixel_spacing[0],
                                      (w - 1) * pixel_spacing[1]))

    pred_empty = not pred_mask.any()
    target_empty = not target_mask.any()

    if pred_empty and target_empty:
        return 0.0, "both_empty"
    if pred_empty or target_empty:
        return diagonal_penalty, "one_empty"

    pred_surface = mask_surface(pred_mask)
    target_surface = mask_surface(target_mask)

    # EDT: расстояние каждого пикселя до ближайшего пикселя границы.
    dist_to_target = distance_transform_edt(~target_surface, sampling=pixel_spacing)
    dist_to_pred = distance_transform_edt(~pred_surface, sampling=pixel_spacing)

    pred_to_target = dist_to_target[pred_surface]
    target_to_pred = dist_to_pred[target_surface]

    directed_95_a = float(np.percentile(pred_to_target, 95))
    directed_95_b = float(np.percentile(target_to_pred, 95))
    return max(directed_95_a, directed_95_b), "ok"

# 2. Прогон по тесту
dices, ious, senss, specs, hd95s = [], [], [], [], []
hd95_empty_pred = 0
hd95_empty_gt = 0
per_image_rows = []
all_probs_sub, all_targets_sub = [], []
tp_tot = fp_tot = fn_tot = tn_tot = 0

with torch.no_grad():
    for batch_idx, (im, mk) in enumerate(test_loader):
        im, mk = im.to(DEVICE), mk.to(DEVICE)
        logits = model(im)
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()

        all_probs_sub.append(probs[:, 0, ::2, ::2].cpu().numpy().ravel())
        all_targets_sub.append(mk[:, 0, ::2, ::2].cpu().numpy().ravel())

        for j in range(im.size(0)):
            p = preds[j, 0]; t = mk[j, 0]
            tp = (p * t).sum().item()
            fp = (p * (1 - t)).sum().item()
            fn = ((1 - p) * t).sum().item()
            tn = ((1 - p) * (1 - t)).sum().item()
            tp_tot += tp; fp_tot += fp; fn_tot += fn; tn_tot += tn

            dice = (2 * tp + 1e-6) / (2 * tp + fp + fn + 1e-6)
            iou = (tp + 1e-6) / (tp + fp + fn + 1e-6)
            sens = (tp + 1e-6) / (tp + fn + 1e-6)
            spec = (tn + 1e-6) / (tn + fp + 1e-6)

            dices.append(dice); ious.append(iou); senss.append(sens); specs.append(spec)
            pred_np = p.detach().cpu().numpy() > 0.5
            target_np = t.detach().cpu().numpy() > 0.5
            hd95_value, hd95_status = calculate_hd95(pred_np, target_np)
            hd95s.append(hd95_value)
            if hd95_status == "one_empty":
                if not pred_np.any():
                    hd95_empty_pred += 1
                if not target_np.any():
                    hd95_empty_gt += 1

            gt_area = t.sum().item()
            pr_area = p.sum().item()
            idx_global = batch_idx * 8 + j

            if gt_area < 20:
                err_type = "Очень мелкое поражение / пропуск (FN)"
            elif pr_area < 0.5 * gt_area:
                err_type = "Недосегментация (FN)"
            elif pr_area > 1.5 * max(gt_area, 1):
                err_type = "Гиперсегментация / захват фона (FP)"
            else:
                err_type = "Смещённые/размытые границы"

            per_image_rows.append({
                "idx": idx_global,
                "dice": round(dice, 4),
                "iou": round(iou, 4),
                "sens": round(sens, 4),
                "spec": round(spec, 4),
                "hd95_px": round(hd95_value, 4),
                "gt_area_px": int(gt_area),
                "pred_area_px": int(pr_area),
                "gt_area_pct": round(100.0 * gt_area / t.numel(), 2),
                "pred_area_pct": round(100.0 * pr_area / p.numel(), 2),
                "error_type": err_type
            })

dices = np.array(dices); ious = np.array(ious); senss = np.array(senss); specs = np.array(specs)

# 3. Bootstrap 95% CI
def bootstrap_ci(arr, n_boot=1000, alpha=0.05):
    n = len(arr)
    idx = np.random.randint(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(arr.mean()), float(lo), float(hi)

metrics_summary = {}
for name, arr in [("dice", dices), ("iou", ious), ("sensitivity", senss), ("specificity", specs)]:
    mean, lo, hi = bootstrap_ci(arr)
    metrics_summary[name] = {
        "mean": round(mean, 4),
        "ci95_low": round(lo, 4),
        "ci95_high": round(hi, 4),
        "std": round(float(arr.std()), 4)
    }

hd95s = np.asarray(hd95s, dtype=float)
hd95_mean, hd95_lo, hd95_hi = bootstrap_ci(hd95s)
metrics_summary["hd95"] = {
    "mean_px": round(hd95_mean, 4),
    "median_px": round(float(np.median(hd95s)), 4),
    "std_px": round(float(hd95s.std()), 4),
    "ci95_low_px": round(hd95_lo, 4),
    "ci95_high_px": round(hd95_hi, 4),
    "n_images": int(len(hd95s)),
    "empty_prediction_count": int(hd95_empty_pred),
    "empty_ground_truth_count": int(hd95_empty_gt),
    "unit": "pixels on 96x96 masks",
    "boundary": "4-connected binary erosion",
    "symmetric_definition": "maximum of the two directed 95th-percentile surface distances",
    "empty_mask_policy": "if exactly one mask is empty, the image diagonal is used as a finite penalty"
}
metrics_summary["pixel_counts"] = {"tp": int(tp_tot), "fp": int(fp_tot), "fn": int(fn_tot), "tn": int(tn_tot)}
metrics_summary["pixel_accuracy"] = round((tp_tot + tn_tot) / (tp_tot + tn_tot + fp_tot + fn_tot), 4)

# 4. ROC / PR / Калибровка
probs_sub = np.concatenate(all_probs_sub)
targs_sub = np.concatenate(all_targets_sub)

thresholds = np.linspace(0.01, 0.99, 99)
tprs, fprs, precs, recs = [], [], [], []
for thr in thresholds:
    pred = (probs_sub >= thr).astype(np.float32)
    tp = np.sum(pred * targs_sub); fp = np.sum(pred * (1 - targs_sub))
    fn = np.sum((1 - pred) * targs_sub); tn = np.sum((1 - pred) * (1 - targs_sub))
    tpr = tp / (tp + fn + 1e-6)
    fpr = fp / (fp + tn + 1e-6)
    prec = tp / (tp + fp + 1e-6)
    tprs.append(tpr); fprs.append(fpr); precs.append(prec); recs.append(tpr)

def auc_trapz(x, y):
    order = np.argsort(x)
    x = np.array(x)[order]
    y = np.array(y)[order]
    area = 0.0
    for i in range(len(x) - 1):
        area += 0.5 * (y[i] + y[i + 1]) * (x[i + 1] - x[i])
    return float(area)

roc_auc = auc_trapz(fprs, tprs)
pr_auc = auc_trapz(recs, precs)

bins = np.linspace(0, 1, 11)
bin_idx = np.clip(np.digitize(probs_sub, bins) - 1, 0, 9)
cal_x, cal_y = [], []
for b in range(10):
    mask = bin_idx == b
    if mask.sum() > 0:
        cal_x.append(float(probs_sub[mask].mean()))
        cal_y.append(float(targs_sub[mask].mean()))

metrics_summary["auc"] = {
    "roc_auc_pixel_sub": round(roc_auc, 4),
    "pr_auc_pixel_sub": round(pr_auc, 4)
}

with open(os.path.join(OUT, "stage4_metrics_full_hd95.json"), "w", encoding="utf-8") as f:
    json.dump(metrics_summary, f, indent=2, ensure_ascii=False)

per_image_rows.sort(key=lambda r: r["dice"])

with open(os.path.join(OUT, "stage4_per_image_metrics_hd95.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
    w.writeheader()
    w.writerows(per_image_rows)

with open(os.path.join(OUT, "stage4_worst_errors_hd95.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(per_image_rows[0].keys()))
    w.writeheader()
    w.writerows(per_image_rows[:10])

# График ROC / PR / Калибровка
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
axes[0].plot(fprs, tprs, color='blue', lw=2)
axes[0].plot([0, 1], [0, 1], '--', color='gray')
axes[0].set_title(f"ROC-кривая (AUC={roc_auc:.3f})")
axes[0].set_xlabel("False Positive Rate"); axes[0].set_ylabel("True Positive Rate")
axes[0].grid(True, linestyle='--', alpha=0.6)

axes[1].plot(recs, precs, color='green', lw=2)
axes[1].set_title(f"PR-кривая (AP={pr_auc:.3f})")
axes[1].set_xlabel("Recall (Sensitivity)"); axes[1].set_ylabel("Precision")
axes[1].grid(True, linestyle='--', alpha=0.6)

axes[2].plot(cal_x, cal_y, 'o-', color='purple')
axes[2].plot([0, 1], [0, 1], '--', color='gray')
axes[2].set_title("Калибровочная кривая")
axes[2].set_xlabel("Средняя предсказанная вероятность"); axes[2].set_ylabel("Доля положительных пикселей")
axes[2].grid(True, linestyle='--', alpha=0.6)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "stage4_roc_pr_calibration.png"), dpi=200)
plt.close()

# 5. Attention Map + Grad-CAM для 2 худших и 2 лучших примеров
worst = per_image_rows[:2]
best = per_image_rows[-2:]
sample_idxs = [worst[0]["idx"], worst[1]["idx"], best[0]["idx"], best[1]["idx"]]

attn_holder = {}
def hook_psi(module, inp, out):
    attn_holder["a1"] = out.detach().cpu()

hook_handle = model.ag1.psi.register_forward_hook(hook_psi)

orig_imgs, gt_masks, pred_masks, attn_maps, gradcams, case_infos = [], [], [], [], [], []

for idx in sample_idxs:
    im_t, mk_t = test_ds[idx]
    im_in = im_t.unsqueeze(0).to(DEVICE)
    attn_holder.clear()

    acts = {}
    h_fwd = model.dec1.register_forward_hook(lambda m, i, o: acts.__setitem__("dec1", o))

    model.zero_grad(set_to_none=True)
    logits = model(im_in)
    pred_prob = torch.sigmoid(logits)
    pred_bin = (pred_prob > 0.5).float()

    h_fwd.remove()

    if pred_bin.sum() > 0:
        target = (logits * pred_bin).sum() / (pred_bin.sum() + 1e-6)
    else:
        target = logits.sum()

    grads = torch.autograd.grad(target, acts["dec1"], retain_graph=False)[0]

    act = acts["dec1"][0]
    grad = grads[0]
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = F.relu((weights * act).sum(dim=0))
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    cam_np = cam.detach().cpu().numpy()

    a1 = attn_holder.get("a1", torch.ones(1, 1, 96, 96))[0, 0].numpy()

    img = im_t.permute(1, 2, 0).numpy()
    img = np.clip(img * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406]), 0, 1)

    gt_np = mk_t[0].numpy()
    pr_np = pred_bin[0, 0].detach().cpu().numpy()
    tp = np.sum(pr_np * gt_np)
    dice_val = (2 * tp + 1e-6) / (pr_np.sum() + gt_np.sum() + 1e-6)
    mean_prob_in = float(pred_prob[0, 0][pred_bin[0, 0] > 0.5].mean().cpu()) if pred_bin.sum() > 0 else 0.0

    orig_imgs.append(img)
    gt_masks.append(gt_np)
    pred_masks.append(pr_np)
    attn_maps.append(a1)
    gradcams.append(cam_np)
    case_infos.append({
        "idx": idx,
        "dice": round(float(dice_val), 4),
        "gt_area_pct": round(100.0 * gt_np.mean(), 2),
        "pred_area_pct": round(100.0 * pr_np.mean(), 2),
        "mean_prob_inside_pred": round(mean_prob_in, 3)
    })

hook_handle.remove()

fig, axes = plt.subplots(len(sample_idxs), 5, figsize=(20, 3.5 * len(sample_idxs)))
for row, info in enumerate(case_infos):
    axes[row, 0].imshow(orig_imgs[row]); axes[row, 0].set_title(f"Original idx={info['idx']}"); axes[row, 0].axis('off')
    axes[row, 1].imshow(orig_imgs[row]); axes[row, 1].imshow(attn_maps[row], cmap='jet', alpha=0.5); axes[row, 1].set_title("Attention Map (ag1)"); axes[row, 1].axis('off')
    axes[row, 2].imshow(orig_imgs[row]); axes[row, 2].imshow(gradcams[row], cmap='jet', alpha=0.5); axes[row, 2].set_title("Grad-CAM (dec1)"); axes[row, 2].axis('off')
    axes[row, 3].imshow(gt_masks[row], cmap='gray'); axes[row, 3].set_title(f"GT ({info['gt_area_pct']}%)"); axes[row, 3].axis('off')
    axes[row, 4].imshow(pred_masks[row], cmap='gray'); axes[row, 4].set_title(f"Pred (Dice={info['dice']})"); axes[row, 4].axis('off')

plt.tight_layout()
plt.savefig(os.path.join(OUT, "stage4_gradcam_attention.png"), dpi=150, bbox_inches='tight')
plt.close()

print("\n=== ИТОГОВЫЕ МЕТРИКИ (Этап 4) ===")
print(json.dumps(metrics_summary, indent=2, ensure_ascii=False))
print("\n=== 4 КЕЙСА ДЛЯ ОБЪЯСНЕНИЯ ИНФЕРЕНСА ===")
print(json.dumps(case_infos, indent=2, ensure_ascii=False))
print("\nСохранены файлы:")
print(" - outputs/stage4_metrics_full_hd95.json")
print(" - outputs/stage4_per_image_metrics_hd95.csv")
print(" - outputs/stage4_worst_errors_hd95.csv")
print(" - outputs/stage4_roc_pr_calibration.png")
print(" - outputs/stage4_gradcam_attention.png")
print(f" - test split used: {TEST_SPLIT}")
