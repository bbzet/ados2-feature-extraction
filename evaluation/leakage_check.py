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
# (шаблон, учитывать регистр). Аббревиатуры ищутся с учётом регистра, чтобы не ловить «рас»/«sa».
PATTERNS = {
    "балл / сравнительный балл / CSS": (r"балл|сравнительн\w* (?:показател|балл)|\bCSS\b|калибр", False),
    "сумма / алгоритм / домен": (r"\bсумм\w*|алгоритм|\bдомен\w*", False),
    "SA / RRB (домены, аббревиатуры)": (r"\bSA\b|\bRRB\b", True),
    "классификация": (r"классификац", False),
    "диагноз": (r"диагноз", False),
    "не-спектр / вне спектра (классиф.)": (r"вне спектра|не\s?спектр", False),
    "аутизм / аутистический / аутичный": (r"\bаутизм\w*|аутистич\w*|аутичн\w*", False),
    "спектр аутизма / аутистический спектр": (r"спектр\w*\s+аутизм|аутистическ\w+\s+спектр", False),
    "РАС / ASD": (r"\bРАС\b|\bASD\b", True),
    "беспокойство (Toddler: уровень беспокойства)": (r"беспокойств", False),
}
# Объединение: любое упоминание аутизма/РАС.
UNION = {"ЛЮБОЕ упоминание аутизма / РАС": ["аутизм / аутистический / аутичный",
                                            "спектр аутизма / аутистический спектр", "РАС / ASD"]}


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
    raw, hits = {}, {}
    for name, (pat, case) in PATTERNS.items():
        r = {"термин": name}
        for s, txt in sets.items():
            h = txt.str.contains(pat, flags=0 if case else re.I, regex=True)
            hits[(name, s)] = h
            raw[(name, s)] = int(h.sum())
            r[s] = mask(raw[(name, s)])
        rows.append(r)
    for uname, parts in UNION.items():
        r = {"термин": uname}
        for s in sets:
            h = hits[(parts[0], s)]
            for p in parts[1:]:
                h = h | hits[(p, s)]
            raw[(uname, s)] = int(h.sum())
            r[s] = mask(raw[(uname, s)])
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
