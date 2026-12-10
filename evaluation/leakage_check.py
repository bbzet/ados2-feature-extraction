"""Проверка утечки: ищет в текстах, которые видели методы C и R (5 разделов заключения),
термины балла ADOS-2 и классификации. Выводит и сохраняет только числа отчётов с совпадениями
(без текстов и ID); числа 1–9 маскируются как «<10».

Запуск: python -I -X utf8 evaluation/leakage_check.py
  наборы: development и protocols — reports_deidentified_dev_protocols.xlsx (лист «Без исключённых 433»);
          validation — stageA/human/part1.xlsx (99 отчётов, колонка «Текст заключения (разделы)»).
Результат: results/leakage_check.csv"""
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = ["Игра", "Речь и общение", "Социальное взаимодействие",
            "Стереотипные формы поведения", "Другие аномальные формы поведения"]
PATTERNS = {
    "балл / сравнительный балл / CSS": r"балл|сравнительн\w* (?:показател|балл)|\bCSS\b|калибр",
    "сумма / алгоритм / домен": r"\bсумм\w*|алгоритм|\bдомен\w*|\bSA\b|\bRRB\b",
    "классификация": r"классификац",
    "аутизм (слово)": r"\bаутизм\w*",
    "аутистический / аутичный": r"аутистич\w*|аутичн\w*",
    "спектр (аутизма)": r"спектр",
    "РАС / ASD": r"\bРАС\b|\bASD\b",
    "уровень беспокойства (Toddler)": r"беспокойств",
    "диагноз": r"диагноз",
    "не-спектр / норма (классиф.)": r"вне спектра|не\s?спектр",
}


def load_sets():
    """Возвращает {набор: Series текстов}. Тексты в память, наружу не выводятся."""
    out = {}
    d = pd.read_excel(ROOT / "reports_deidentified_dev_protocols.xlsx", sheet_name="Без исключённых 433", dtype=object)
    d = d[d["excluded_manual"].isna()]
    txt = d[SECTIONS].fillna("").astype(str).agg(" \n ".join, axis=1)
    for s in sorted(d["set"].unique()):
        out[{"dev": "development"}.get(s, s)] = txt[d["set"] == s]
    v = pd.read_excel(ROOT / "stageA" / "human" / "part1.xlsx", dtype=object)
    out["validation"] = v["Текст заключения (разделы)"].fillna("").astype(str)
    return out


def mask(n):
    return "0" if n == 0 else ("<10" if n < 10 else str(n))


def main():
    sets = load_sets()
    rows = [{"термин": "N отчётов", **{s: str(len(t)) for s, t in sets.items()}}]
    raw = {}
    for name, pat in PATTERNS.items():
        r = {"термин": name}
        for s, t in sets.items():
            n = int(t.str.contains(pat, flags=re.I, regex=True).sum())
            raw[(name, s)] = n
            r[s] = mask(n)
        rows.append(r)
    T = pd.DataFrame(rows)
    out = ROOT / "results" / "leakage_check.csv"
    T.to_csv(out, index=False, encoding="utf-8-sig")
    print("Проверены 5 разделов, которые видели методы; ячейки — число отчётов с совпадением (1–9 → «<10»).")
    print(T.to_string(index=False))
    print("Сохранено:", out.relative_to(ROOT))
    return T, raw


if __name__ == "__main__":
    main()
