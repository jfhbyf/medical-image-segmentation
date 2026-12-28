# ISIC 2017 Skin Lesion Segmentation (Attention U-Net)

Курсовая работа по курсу «Инженерия систем искусственного интеллекта».

## Запуск локально (без Docker)
1. `pip install -r requirements-web.txt`
2. Терминал 1: `uvicorn webapp.api:app --host 127.0.0.1 --port 8000`
3. Терминал 2: `$env:API_URL="http://127.0.0.1:8000"; streamlit run webapp/ui.py --server.port 8501`
4. Открыть http://localhost:8501

## Запуск через Docker Compose
`docker compose up --build`
- API: http://localhost:8000/health
- UI: http://localhost:8501

## Тесты
`pytest -v`

## Дисклеймер
Приложение носит демонстрационный характер и не является медицинским диагностическим средством.
