import os
import io
import time
import base64
import logging
from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort
from fastapi import FastAPI, File, UploadFile, HTTPException
from webapp.schemas import HealthResponse, PredictResponse

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "outputs" / "attention_unet.onnx"))
META_PATH = Path(os.getenv("META_PATH", ROOT / "outputs" / "model_metadata.json"))

MODEL_VERSION = "AttentionUNet-base32-exp3-onnx-v1"
DISCLAIMER = (
    "Внимание: результат носит демонстрационный характер и не является "
    "медицинским заключением. Диагноз ставит только врач."
)
MAX_FILE_MB = 10
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("webapp.api")

app = FastAPI(title="ISIC 2017 Skin Lesion Segmentation API", version="1.0.0")

if not MODEL_PATH.exists():
    raise RuntimeError(f"ONNX-модель не найдена: {MODEL_PATH}")

ort_session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
input_name = ort_session.get_inputs()[0].name
output_name = ort_session.get_outputs()[0].name

OPSET_VERSION = 17
if META_PATH.exists():
    try:
        import json
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        OPSET_VERSION = int(meta.get("opset_version", 17))
    except Exception:
        pass

def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((96, 96), Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    arr = np.transpose(arr, (2, 0, 1))
    return arr[None, ...].astype(np.float32)

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))

def pil_to_base64_png(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        model_loaded=True,
        model_version=MODEL_VERSION,
        opset_version=OPSET_VERSION,
    )

@app.post("/predict", response_model=PredictResponse)
async def predict(file: UploadFile = File(...)):
    t_start = time.perf_counter()

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Ожидается изображение (image/*).")

    raw = await file.read()
    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="Пустой файл.")
    if len(raw) > MAX_FILE_MB * 1024 * 1024:
        raise HTTPException(status_code=400, detail=f"Файл больше {MAX_FILE_MB} МБ.")

    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception:
        raise HTTPException(status_code=400, detail="Не удалось прочитать изображение (битый файл).")

    w, h = img.size

    x = preprocess(img)
    logits = ort_session.run([output_name], {input_name: x})[0]
    probs = sigmoid(logits)[0, 0]
    pred_bin = (probs > 0.5).astype(np.uint8)

    mask_u8 = (pred_bin * 255).astype(np.uint8)
    orig_96 = np.asarray(img.convert("RGB").resize((96, 96), Image.BILINEAR), dtype=np.uint8)
    overlay = orig_96.copy()
    overlay[pred_bin == 1] = (0.45 * overlay[pred_bin == 1] + 0.55 * np.array([255, 0, 0])).astype(np.uint8)

    lesion_pct = float(100.0 * pred_bin.mean())
    inference_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    logger.info("predict | status=200 | bytes=%d | w=%d h=%d | lesion_pct=%.2f | ms=%.2f",
                len(raw), w, h, lesion_pct, inference_ms)

    return PredictResponse(
        model_version=MODEL_VERSION,
        inference_ms=inference_ms,
        image_width=w,
        image_height=h,
        lesion_area_percent=round(lesion_pct, 2),
        mask_png_base64=pil_to_base64_png(mask_u8),
        overlay_png_base64=pil_to_base64_png(overlay),
        disclaimer=DISCLAIMER,
    )
