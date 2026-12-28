import os
import csv
from pathlib import Path
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

XLSX_PATH = OUT / "economics.xlsx"
CSV_PATH = OUT / "economics.csv"

# ---------- Данные ----------
capex_rows = [
    ("Сервер/рабочая станция (8 ядер CPU, 32 ГБ RAM, 1 ТБ NVMe)", 120000,
     "DNS / Ситилинк, декабрь 2026; GPU не требуется (инференс ONNX на CPU)"),
    ("Периферия и ИБП (монитор 24\", клавиатура/мышь, ИБП 1500 ВА)", 25000,
     "DNS, декабрь 2026"),
    ("Сеть и хранение (NAS/внешний HDD 4 ТБ для backup)", 20000,
     "DNS, декабрь 2026"),
    ("Лицензии (ОС и базовое ПО; при Linux — 0 руб.)", 15000,
     "Условно Windows Pro / офисный пакет, декабрь 2026"),
]

opex_rows = [
    ("Амортизация", 45000, "Линейная, срок службы 4 года: 180000 / 4"),
    ("Электроэнергия", 13140,
     "0.3 кВт × 24 ч × 365 дн × 5.0 руб./кВт·ч (тариф 2026 г.)"),
    ("Обслуживание", 10000,
     "Профилактика, замена термопасты/батареи ИБП, чистка (2026 г.)"),
    ("Сопровождение", 30000,
     "Обновления, периодическое дообучение модели, техподдержка (2026 г.)"),
    ("Интернет, backup", 12000,
     "Облачный backup 1 ТБ + доля канала, 1000 руб./мес. (2026 г.)"),
]

Q = 20000          # инференсов в год
C_TRAIN = 1000     # руб.
P_API = 15         # руб./изображение (внешний API, 2026)
KWH_TARIFF = 5.0   # руб./кВт·ч
POWER_KW = 0.3

# ---------- Стили Excel ----------
bold = Font(bold=True)
header_fill = PatternFill("solid", fgColor="D9E1F2")
title_fill = PatternFill("solid", fgColor="1F4E78")
title_font = Font(bold=True, color="FFFFFF", size=12)
thin = Side(style="thin", color="BFBFBF")
border = Border(left=thin, right=thin, top=thin, bottom=thin)
wrap = Alignment(wrap_text=True, vertical="top")
center = Alignment(horizontal="center", vertical="center")

wb = Workbook()

# ===================== Лист 1: CAPEX =====================
ws1 = wb.active
ws1.title = "CAPEX"
ws1["A1"] = "Таблица 10.1. Капитальные затраты (CAPEX)"
ws1["A1"].font = title_font
ws1["A1"].fill = title_fill
ws1.merge_cells("A1:C1")

headers = ["Статья", "Сумма, руб.", "Источник/комментарий"]
for col, h in enumerate(headers, 1):
    c = ws1.cell(row=2, column=col, value=h)
    c.font = bold; c.fill = header_fill; c.border = border; c.alignment = center

r = 3
for name, amount, src in capex_rows:
    ws1.cell(row=r, column=1, value=name).border = border
    c = ws1.cell(row=r, column=2, value=amount)
    c.number_format = '#,##0'; c.border = border; c.alignment = center
    ws1.cell(row=r, column=3, value=src).border = border
    r += 1

ws1.cell(row=r, column=1, value="Итого CAPEX").font = bold
c = ws1.cell(row=r, column=2, value=f"=SUM(B3:B{r-1})")
c.font = bold; c.number_format = '#,##0'; c.border = border; c.alignment = center
ws1.cell(row=r, column=3, value="Сумма статей CAPEX").border = border
CAPEX_TOTAL_ROW = r

ws1.column_dimensions["A"].width = 48
ws1.column_dimensions["B"].width = 15
ws1.column_dimensions["C"].width = 65
for row in ws1.iter_rows(min_row=3, max_row=r):
    for cell in row:
        cell.alignment = wrap

# ===================== Лист 2: OPEX =====================
ws2 = wb.create_sheet("OPEX")
ws2["A1"] = "Таблица 10.2. Эксплуатационные затраты (OPEX) за год"
ws2["A1"].font = title_font
ws2["A1"].fill = title_fill
ws2.merge_cells("A1:C1")

for col, h in enumerate(headers, 1):
    c = ws2.cell(row=2, column=col, value=h)
    c.font = bold; c.fill = header_fill; c.border = border; c.alignment = center

r = 3
for name, amount, src in opex_rows:
    ws2.cell(row=r, column=1, value=name).border = border
    c = ws2.cell(row=r, column=2, value=amount)
    c.number_format = '#,##0'; c.border = border; c.alignment = center
    ws2.cell(row=r, column=3, value=src).border = border
    r += 1

ws2.cell(row=r, column=1, value="Итого OPEX").font = bold
c = ws2.cell(row=r, column=2, value=f"=SUM(B3:B{r-1})")
c.font = bold; c.number_format = '#,##0'; c.border = border; c.alignment = center
ws2.cell(row=r, column=3, value="Сумма статей OPEX за год").border = border
OPEX_TOTAL_ROW = r

ws2.column_dimensions["A"].width = 30
ws2.column_dimensions["B"].width = 15
ws2.column_dimensions["C"].width = 65
for row in ws2.iter_rows(min_row=3, max_row=r):
    for cell in row:
        cell.alignment = wrap

# ===================== Лист 3: Сводка, формулы, чувствительность =====================
ws3 = wb.create_sheet("Сводка_и_формулы")
ws3["A1"] = "Расчёт TCO, себестоимости инференса и точки безубыточности"
ws3["A1"].font = title_font
ws3["A1"].fill = title_fill
ws3.merge_cells("A1:D1")

summary_rows = [
    ("Показатель", "Значение", "Ед. изм.", "Формула / комментарий"),
    ("Q (поток исследований)", Q, "инференсов/год", "80 исследований/день × 250 рабочих дней"),
    ("CAPEX", f"=CAPEX!B{CAPEX_TOTAL_ROW}", "руб.", "Ссылка на лист CAPEX"),
    ("OPEX", f"=OPEX!B{OPEX_TOTAL_ROW}", "руб./год", "Ссылка на лист OPEX"),
    ("TCO за 3 года", "=B4+3*B5", "руб.", "TCO = CAPEX + 3 × OPEX"),
    ("Стоимость обучения C_train", C_TRAIN, "руб.", "Консервативная оценка (Colab CPU + накладные)"),
    ("Себестоимость инференса C_inf", "=(B5+B7)/B3", "руб./шт.", "C_inf = (OPEX + C_train) / Q"),
    ("Переменные затраты c_var", "=13140/B3", "руб./шт.", "Электроэнергия на 1 запрос"),
    ("Цена внешнего API p_API", P_API, "руб./шт.", "Ориентир рынка 2026 г."),
    ("Точка безубыточности Q*", "=B5/(B10-B9)", "инференсов/год", "Q* = OPEX / (p_API − c_var)"),
]

r = 3
for i, row_vals in enumerate(summary_rows):
    for col, val in enumerate(row_vals, 1):
        c = ws3.cell(row=r, column=col, value=val)
        c.border = border
        if i == 0:
            c.font = bold; c.fill = header_fill; c.alignment = center
        else:
            if col == 2:
                c.alignment = center
                if isinstance(val, str) and val.startswith("="):
                    c.number_format = '#,##0.00' if ("B5" in val or "/" in val and "B10" in val) else '#,##0'
                elif isinstance(val, (int, float)):
                    c.number_format = '#,##0'
    r += 1

ws3.column_dimensions["A"].width = 34
ws3.column_dimensions["B"].width = 18
ws3.column_dimensions["C"].width = 20
ws3.column_dimensions["D"].width = 55

# Таблица чувствительности
start = r + 1
ws3.cell(row=start, column=1, value="Таблица 10.3. Анализ чувствительности").font = bold
sens_headers = ["Сценарий", "Q, инференсов/год", "OPEX, руб./год", "C_inf, руб."]
for col, h in enumerate(sens_headers, 1):
    c = ws3.cell(row=start + 1, column=col, value=h)
    c.font = bold; c.fill = header_fill; c.border = border; c.alignment = center

sens_rows = [
    ("Базовый", 20000, 110140),
    ("Снижение потока в 2 раза", 10000, 110140),
    ("Рост потока в 2 раза", 40000, 110140),
    ("Рост тарифа на электроэнергию +20%", 20000, 111454),
    ("Рост CAPEX +20% (амортизация +9000)", 20000, 119140),
]
for i, (name, q_val, opex_val) in enumerate(sens_rows):
    row_i = start + 2 + i
    ws3.cell(row=row_i, column=1, value=name).border = border
    c1 = ws3.cell(row=row_i, column=2, value=q_val); c1.number_format = '#,##0'; c1.border = border; c1.alignment = center
    c2 = ws3.cell(row=row_i, column=3, value=opex_val); c2.number_format = '#,##0'; c2.border = border; c2.alignment = center
    c3 = ws3.cell(row=row_i, column=4, value=f"=(C{row_i}+{C_TRAIN})/B{row_i}")
    c3.number_format = '#,##0.00'; c3.border = border; c3.alignment = center

# Заметка об источниках
note_row = start + 2 + len(sens_rows) + 2
ws3.cell(row=note_row, column=1,
         value="Примечание: цены ориентировочные, декабрь 2026 г. (DNS/Ситилинк, тариф 5.0 руб./кВт·ч). "
               "При защите/сдаче актуализировать по прайсам поставщиков на дату сдачи.").font = Font(italic=True)

wb.save(XLSX_PATH)
print(f"Excel сохранён: {XLSX_PATH}")

# ---------- CSV (плоский файл с теми же разделами) ----------
with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f, delimiter=";")
    w.writerow(["Раздел", "Статья / показатель", "Значение", "Ед. изм.", "Формула / источник"])
    for name, amount, src in capex_rows:
        w.writerow(["CAPEX", name, amount, "руб.", src])
    w.writerow(["CAPEX", "Итого CAPEX", sum(x[1] for x in capex_rows), "руб.", "Сумма статей"])
    for name, amount, src in opex_rows:
        w.writerow(["OPEX", name, amount, "руб./год", src])
    w.writerow(["OPEX", "Итого OPEX", sum(x[1] for x in opex_rows), "руб./год", "Сумма статей"])
    w.writerow(["Расчёт", "TCO за 3 года", 510420, "руб.", "TCO = CAPEX + 3 × OPEX"])
    w.writerow(["Расчёт", "C_train", C_TRAIN, "руб.", "Оценка"])
    w.writerow(["Расчёт", "C_inf", round((110140 + C_TRAIN) / Q, 2), "руб./шт.", "C_inf = (OPEX + C_train) / Q"])
    w.writerow(["Расчёт", "c_var", round(13140 / Q, 2), "руб./шт.", "Электроэнергия на запрос"])
    w.writerow(["Расчёт", "p_API", P_API, "руб./шт.", "Ориентир рынка 2026"])
    w.writerow(["Расчёт", "Q*", round(110140 / (P_API - round(13140 / Q, 2))), "инференсов/год", "Q* = OPEX / (p_API − c_var)"])
    for name, q_val, opex_val in sens_rows:
        w.writerow(["Чувствительность", name, round((opex_val + C_TRAIN) / q_val, 2), "руб./шт.", f"Q={q_val}, OPEX={opex_val}"])

print(f"CSV сохранён: {CSV_PATH}")