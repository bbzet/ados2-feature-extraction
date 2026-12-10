"""Когорта для RQ2/RQ3: нормализация классификации ADOS-2 из css_by_report.xlsx (файл только читается).

Классификация записана свободным текстом. Правила (решение автора, 2026-12-07):
  - «*» и пометка «(5 или более слов)» удаляются;
  - модули 1–4: «Аутизм…» → Аутизм; «Спектр аутизма…» → Спектр аутизма; «Вне спектра…» → Вне спектра;
  - Toddler: уровень обеспокоенности (отсутствие/незначительный/низкий/умеренный/высокий и диапазоны);
  - группа РАС = Аутизм + Спектр аутизма (классификация ADOS-2, не клинический диагноз); Toddler — отдельно.
Запуск:  python evaluation/cohort.py  → results/classification_mapping.csv, results/cohort_counts.csv
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

CSS_FILE = D.ROOT / "css_by_report.xlsx"
OUT = D.ROOT / "results"

TODDLER_LEVELS = [  # порядок — от меньшей обеспокоенности к большей
    ("отсутствие признаков", r"^отсутствие признаков$"),
    ("от отсутствия до незначительного", r"от отсутствия признаков до незначительного"),
    ("незначительный", r"^незначительный уровень$"),
    ("низкий", r"^низкий уровень$"),
    ("от низкого до умеренного", r"от низкого до умеренного"),
    ("умеренный", r"^умеренный уровень$"),
    ("от умеренного до высокого", r"от умеренного (уровня )?до высок"),
    ("высокий", r"^высокий уровень$"),
]
TODDLER_CONCERN_MODERATE_PLUS = {"умеренный", "от умеренного до высокого", "высокий"}


def clean(raw):
    s = str(raw).replace("*", "").replace("(5 или более слов)", "")
    s = re.sub(r"\s+", " ", s).strip().lower()
    s = s.replace("диапазон он ", "диапазон от ")  # опечатка в исходном тексте
    return s


def classify(raw):
    s = clean(raw)
    if s in ("", "unknown", "nan"):
        return "Неизвестно"
    if re.match(r"^вне спектр", s):
        return "Вне спектра"
    if re.match(r"^спектр аутизм", s):
        return "Спектр аутизма"
    if re.match(r"^аутизм", s):
        return "Аутизм"
    for label, pat in TODDLER_LEVELS:
        if re.search(pat, s):
            return f"Toddler: {label}"
    return "НЕ РАСПОЗНАНО"


def load_cohort():
    df = pd.read_excel(CSS_FILE, dtype=object)
    df["report_id"] = df["report_id"].astype(str).str.strip()
    df["module"] = df["module"].astype(str).str.strip()
    df["category"] = df["classification"].map(classify)
    df["css"] = pd.to_numeric(df["comparison_score"], errors="coerce")
    df["is_excluded"] = df["excluded"].notna()
    df["asd"] = df["category"].isin(["Аутизм", "Спектр аутизма"])
    df["toddler_concern_mod_plus"] = df["category"].str.replace("Toddler: ", "", regex=False).isin(
        TODDLER_CONCERN_MODERATE_PLUS) & (df["module"] == "Toddler")
    return df


def main():
    df = load_cohort()
    assert (df["category"] != "НЕ РАСПОЗНАНО").all(), df.loc[df.category == "НЕ РАСПОЗНАНО", "classification"].unique()
    mapping = (df.groupby(["classification", "category"]).size().reset_index(name="n")
               .sort_values(["category", "n"], ascending=[True, False]))
    mapping.to_csv(OUT / "classification_mapping.csv", index=False, encoding="utf-8-sig")
    live = df[~df["is_excluded"]]
    counts = pd.crosstab(live["module"], live["category"], margins=True, margins_name="всего")
    counts.to_csv(OUT / "cohort_counts.csv", encoding="utf-8-sig")
    # проверка: категории Toddler только в модуле Toddler, классы аутизма — только в модулях 1–4
    bad = live[(live.module == "Toddler") != live.category.str.startswith("Toddler")]
    bad = bad[bad.category != "Неизвестно"]
    print("несоответствие модуль/категория:", len(bad))
    print(counts.to_string())


if __name__ == "__main__":
    main()
