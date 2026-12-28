import os
import io
import base64
import requests
import streamlit as st
from PIL import Image

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="ISIC 2017 Segmentation", layout="centered")
st.title("Сегментация поражений кожи (ISIC 2017)")
st.caption("Демонстрационное приложение. Инференс выполняется через ONNX Runtime.")

uploaded = st.file_uploader("Загрузите дерматоскопическое изображение", type=["jpg", "jpeg", "png"])

if uploaded is not None:
    img_bytes = uploaded.getvalue()
    if len(img_bytes) == 0:
        st.error("Файл пустой. Загрузите корректное изображение.")
        st.stop()

    try:
        img = Image.open(io.BytesIO(img_bytes))
        st.image(img, caption="Исходное изображение", use_container_width=True)
    except Exception:
        st.error("Не удалось прочитать файл. Возможно, изображение повреждено.")
        st.stop()

    with st.spinner("Выполняется инференс через ONNX Runtime..."):
        try:
            resp = requests.post(
                f"{API_URL}/predict",
                files={"file": (uploaded.name, img_bytes, uploaded.type or "image/png")},
                timeout=30,
            )
        except Exception as e:
            st.error(f"Не удалось связаться с API ({API_URL}): {e}")
            st.stop()

    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        st.error(f"Ошибка API ({resp.status_code}): {detail}")
    else:
        data = resp.json()
        c1, c2, c3 = st.columns(3)
        c1.metric("Версия модели", data["model_version"])
        c2.metric("Время инференса, мс", f'{data["inference_ms"]:.2f}')
        c3.metric("Площадь поражения, %", f'{data["lesion_area_percent"]:.2f}')

        a, b = st.columns(2)
        with a:
            st.subheader("Бинарная маска")
            st.image(Image.open(io.BytesIO(base64.b64decode(data["mask_png_base64"]))), use_container_width=True)
        with b:
            st.subheader("Наложение маски")
            st.image(Image.open(io.BytesIO(base64.b64decode(data["overlay_png_base64"]))), use_container_width=True)

        st.warning(data["disclaimer"])
