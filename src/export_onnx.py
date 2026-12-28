import os, json, time
import numpy as np
import torch
import onnx
import onnxruntime as ort
from torch.utils.data import DataLoader
from dataset import ISICDataset
from attention_unet import AttentionUNet

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "isic2017")
OUT = os.path.join(ROOT, "outputs")
DEVICE = "cpu"  # экспорт и бенчмарк по методичке на CPU

ONNX_PATH = os.path.join(OUT, "attention_unet.onnx")
INT8_PATH = os.path.join(OUT, "attention_unet_int8.onnx")
META_PATH = os.path.join(OUT, "model_metadata.json")

torch.manual_seed(42)
np.random.seed(42)

# 1. Загружаем обученную модель Attention U-Net (Exp 3)
model = AttentionUNet(base=32).to(DEVICE)
model.load_state_dict(torch.load(os.path.join(OUT, "exp3_best.pth"), map_location=DEVICE))
model.eval()

# 2. Экспорт в ONNX (opset 17, динамические оси)
dummy = torch.randn(1, 3, 96, 96, device=DEVICE)
print("Экспорт в ONNX...")
try:
    torch.onnx.export(
        model,
        dummy,
        ONNX_PATH,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size", 2: "height", 3: "width"},
            "logits": {0: "batch_size", 2: "height", 3: "width"},
        },
        dynamo=False,
    )
except TypeError:
    # На случай более старой версии torch без аргумента dynamo
    torch.onnx.export(
        model,
        dummy,
        ONNX_PATH,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch_size", 2: "height", 3: "width"},
            "logits": {0: "batch_size", 2: "height", 3: "width"},
        },
    )

onnx_model = onnx.load(ONNX_PATH)
onnx.checker.check_model(onnx_model)
print(f"ONNX сохранён: {ONNX_PATH}")
print(f"Opset version: {onnx_model.opset_import[0].version}")

# 3. Проверка эквивалентности PyTorch vs ONNX Runtime
sess = ort.InferenceSession(ONNX_PATH, providers=["CPUExecutionProvider"])
input_name = sess.get_inputs()[0].name
output_name = sess.get_outputs()[0].name

def sigmoid_np(x):
    return 1.0 / (1.0 + np.exp(-x))

equiv_results = []

def check_equiv(shape):
    x = torch.randn(*shape)
    with torch.no_grad():
        torch_logits = model(x).numpy()
        torch_probs = torch.sigmoid(torch.from_numpy(torch_logits)).numpy()
    ort_logits = sess.run([output_name], {input_name: x.numpy()})[0]
    ort_probs = sigmoid_np(ort_logits)

    diff_logits = float(np.max(np.abs(torch_logits - ort_logits)))
    diff_probs = float(np.max(np.abs(torch_probs - ort_probs)))
    res = {
        "shape": list(shape),
        "max_abs_diff_logits": round(diff_logits, 8),
        "max_abs_diff_probs": round(diff_probs, 8),
        "passed_logits_1e-3": bool(diff_logits <= 1e-3),
        "passed_probs_1e-4": bool(diff_probs <= 1e-4),
    }
    print(f"Shape {shape}: max|Δ logits|={diff_logits:.2e}, max|Δ probs|={diff_probs:.2e}")
    return res

print("\nПроверка эквивалентности на батчах разного размера (96x96):")
for bs in [1, 2, 4, 8]:
    equiv_results.append(check_equiv((bs, 3, 96, 96)))

print("\nПроверка динамической пространственной оси (128x128, batch=1):")
equiv_results.append(check_equiv((1, 3, 128, 128)))

# 4. Замер latency на CPU
def benchmark(session, input_shape, warmup=10, runs=50):
    x = np.random.randn(*input_shape).astype(np.float32)
    for _ in range(warmup):
        session.run([output_name], {input_name: x})
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run([output_name], {input_name: x})
        times.append((time.perf_counter() - t0) * 1000.0)
    times = np.array(times)
    return {
        "input_shape": list(input_shape),
        "warmup": warmup,
        "runs": runs,
        "p50_ms": round(float(np.percentile(times, 50)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "p99_ms": round(float(np.percentile(times, 99)), 2),
        "mean_ms": round(float(times.mean()), 2),
    }

print("\nЗамер latency на CPU (FP32 ONNX)...")
lat_bs1 = benchmark(sess, (1, 3, 96, 96), warmup=10, runs=50)
lat_bs8 = benchmark(sess, (8, 3, 96, 96), warmup=5, runs=20)
print("batch=1:", lat_bs1)
print("batch=8:", lat_bs8)

size_fp32_mb = os.path.getsize(ONNX_PATH) / (1024 * 1024)
print(f"Размер FP32 ONNX: {size_fp32_mb:.2f} МБ")

# 5. Попытка INT8-квантования (статическое QDQ с калибровкой на 16 тестовых картинках)
quant_info = {"applied": False}
try:
    from onnxruntime.quantization import (
        quantize_static,
        CalibrationDataReader,
        QuantFormat,
        QuantType,
    )

    test_ds = ISICDataset(f"{DATA}/test/images", f"{DATA}/test/masks", (96, 96))
    calib_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    calib_tensors = []
    for i, (im, _) in enumerate(calib_loader):
        calib_tensors.append(im.numpy().astype(np.float32))
        if i >= 15:
            break

    class CalibReader(CalibrationDataReader):
        def __init__(self, input_name, tensors):
            self.input_name = input_name
            self.tensors = tensors
            self.idx = 0
        def get_next(self):
            if self.idx >= len(self.tensors):
                return None
            x = self.tensors[self.idx]
            self.idx += 1
            return {self.input_name: x}

    reader = CalibReader(input_name, calib_tensors)
    quantize_static(
        model_input=ONNX_PATH,
        model_output=INT8_PATH,
        calibration_data_reader=reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
    )
    onnx.checker.check_model(onnx.load(INT8_PATH))
    size_int8_mb = os.path.getsize(INT8_PATH) / (1024 * 1024)

    sess_q = ort.InferenceSession(INT8_PATH, providers=["CPUExecutionProvider"])
    x_test = np.random.randn(1, 3, 96, 96).astype(np.float32)
    with torch.no_grad():
        ref_logits = model(torch.from_numpy(x_test)).numpy()
        ref_probs = sigmoid_np(ref_logits)
    q_logits = sess_q.run([output_name], {input_name: x_test})[0]
    q_probs = sigmoid_np(q_logits)
    diff_q_probs = float(np.max(np.abs(ref_probs - q_probs)))

    lat_int8_bs1 = benchmark(sess_q, (1, 3, 96, 96), warmup=10, runs=50)

    quant_info = {
        "applied": True,
        "int8_file": "outputs/attention_unet_int8.onnx",
        "size_fp32_mb": round(size_fp32_mb, 2),
        "size_int8_mb": round(size_int8_mb, 2),
        "compression_ratio": round(size_fp32_mb / size_int8_mb, 2),
        "max_abs_diff_probs_vs_fp32": round(diff_q_probs, 5),
        "latency_bs1_int8": lat_int8_bs1,
        "note": "Статическая QDQ-квантизация (QUInt8 активации, QInt8 веса) с калибровкой на 16 тестовых изображениях"
    }
    print("\nINT8-квантование выполнено:")
    print(json.dumps(quant_info, indent=2, ensure_ascii=False))
except Exception as e:
    print(f"\nINT8-квантование не выполнено ({type(e).__name__}: {e})")
    quant_info = {"applied": False, "reason": f"{type(e).__name__}: {str(e)}"}

# 6. Метаданные модели
metadata = {
    "model_name": "Attention U-Net (ISIC 2017 skin lesion segmentation)",
    "architecture": "AttentionUNet(base=32)",
    "checkpoint": "outputs/exp3_best.pth",
    "onnx_file": "outputs/attention_unet.onnx",
    "opset_version": int(onnx_model.opset_import[0].version),
    "inputs": [
        {
            "name": "input",
            "shape": ["batch_size", 3, "height", "width"],
            "dtype": "float32",
            "note": "height и width должны быть кратны 16 (например 96x96 или 128x128)"
        }
    ],
    "outputs": [
        {
            "name": "logits",
            "shape": ["batch_size", 1, "height", "width"],
            "dtype": "float32",
            "note": "сырые логиты; для получения маски применить sigmoid и порог 0.5"
        }
    ],
    "preprocessing": {
        "resize": "96x96 (или кратно 16)",
        "color_space": "RGB",
        "scale": "pixel / 255.0",
        "normalization_mean": [0.485, 0.456, 0.406],
        "normalization_std": [0.229, 0.224, 0.225],
        "tensor_layout": "NCHW"
    },
    "postprocessing": {
        "activation": "sigmoid",
        "threshold": 0.5,
        "mask_values": {"0": "background", "1": "lesion"}
    },
    "size_fp32_mb": round(size_fp32_mb, 2),
    "equivalence": equiv_results,
    "latency_cpu_fp32": {
        "batch_1": lat_bs1,
        "batch_8": lat_bs8
    },
    "quantization": quant_info
}

with open(META_PATH, "w", encoding="utf-8") as f:
    json.dump(metadata, f, indent=2, ensure_ascii=False)

print("\n=== ИТОГИ ЭТАПА 5 ===")
print(json.dumps(metadata, indent=2, ensure_ascii=False))
print(f"\nСохранено: {META_PATH}")
