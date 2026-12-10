"""Проверка утечки: ищет в текстах, которые видели методы C и R (5 разделов заключения),
термины балла ADOS-2 и классификации. Выводит только числа отчётов с совпадениями (без текстов и ID).
Запуск: python -I -X utf8 evaluation/leakage_check.py <xlsx с текстами> [лист]"""
import re
import sys
import pandas as pd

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


def main(path, sheet=None):
    d = pd.read_excel(path, sheet_name=sheet or 0, dtype=object)
    d = d[d["excluded_manual"].isna()] if "excluded_manual" in d else d
    txt = d[SECTIONS].fillna("").astype(str).agg(" \n ".join, axis=1)
    rows = []
    for name, pat in PATTERNS.items():
        hit = txt.str.contains(pat, flags=re.I, regex=True)
        r = {"термин": name}
        for s in sorted(d["set"].unique()):
            r[f"{s}: отчётов с совпадением"] = int(hit[d["set"] == s].sum())
        r["всего"] = int(hit.sum())
        rows.append(r)
    T = pd.DataFrame(rows)
    print(f"Отчётов: {len(d)} ({d['set'].value_counts().to_dict()}); проверены 5 разделов, которые видели методы.")
    print(T.to_string(index=False))
    return T


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
