import io
from PIL import Image
from fastapi.testclient import TestClient
from webapp.api import app

client = TestClient(app)

def make_image_bytes():
    img = Image.new("RGB", (128, 128), color=(180, 120, 100))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()

def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True

def test_predict_rejects_non_image():
    r = client.post("/predict", files={"file": ("note.txt", b"hello", "text/plain")})
    assert r.status_code == 400

def test_predict_rejects_empty_or_corrupt():
    r1 = client.post("/predict", files={"file": ("empty.png", b"", "image/png")})
    assert r1.status_code == 400
    r2 = client.post("/predict", files={"file": ("broken.png", b"not an image", "image/png")})
    assert r2.status_code == 400

def test_predict_valid_image_format():
    r = client.post("/predict", files={"file": ("test.png", make_image_bytes(), "image/png")})
    assert r.status_code == 200
    data = r.json()
    for key in ["model_version", "inference_ms", "image_width", "image_height",
                "lesion_area_percent", "mask_png_base64", "overlay_png_base64", "disclaimer"]:
        assert key in data
    assert data["image_width"] == 128
    assert 0.0 <= data["lesion_area_percent"] <= 100.0
