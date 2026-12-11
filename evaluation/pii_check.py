"""Проверка остаточных идентификаторов в обезличенных текстах, которые получали методы C и R (5 разделов заключения).
Ищет шаблоны имён, дат, телефонов, адресов, e-mail, номеров документов, учреждений и городов.

Выход:
  results/pii_check.csv — ТОЛЬКО счётчики (число текстов с совпадениями по категориям; 1–9 → «<10»). Без текстов и ID.
  pii_matches_PRIVATE.xlsx (корень проекта, рядом с reports_deidentified_*.xlsx) — совпадения с контекстом для ручного
  просмотра автором. Этот файл не публикуется, не попадает в release/ и не читается ассистентом.

Запуск: python -I -X utf8 evaluation/pii_check.py
"""
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SECTIONS = ["Игра", "Речь и общение", "Социальное взаимодействие",
            "Стереотипные формы поведения", "Другие аномальные формы поведения"]
MONTHS = r"(?:январ|феврал|март|апрел|ма[яй]|июн|июл|август|сентябр|октябр|ноябр|декабр)\w*"
PATTERNS = {
    "отчество (-ович/-овна и т.п.)": r"\b[А-ЯЁ][а-яё]+(?:ович|евич|ьич|овна|евна|ична|инична)\b",
    "инициалы (И.О. / Фамилия И.)": r"\b[А-ЯЁ]\.\s?[А-ЯЁ]\.|\b[А-ЯЁ][а-яё]+\s+[А-ЯЁ]\.(?:\s?[А-ЯЁ]\.)?",
    "фамилия-подобное слово с заглавной": r"(?<![.!?\n]\s)\b[А-ЯЁ][а-яё]{2,}(?:ов|ев|ёв|ин|ын|ова|ева|ина|ына|ский|ская|цкий|цкая|енко|юк|ук)\b",
    "дата (числовая)": r"\b\d{1,2}[./-]\d{1,2}[./-]\d{2,4}\b",
    "дата (с месяцем словом)": r"\b\d{1,2}\s+" + MONTHS + r"(?:\s+\d{4})?",
    "год (19xx/20xx)": r"\b(?:19|20)\d{2}\b",
    "телефон": r"(?:\+7|\+996|\b8)[\s(-]*\d{3}[\s)-]*\d{2,3}[\s-]*\d{2}[\s-]*\d{2}|\b\d{3}[\s-]\d{2}[\s-]\d{2}\b",
    "адрес (ул., пр., д., кв., мкр)": r"\bул\.|\bулиц\w*|\bпроспект\w*|\bпр-т\b|\bмкр\b|\bмикрорайон\w*|\bд\.\s*\d|\bкв\.\s*\d",
    "e-mail": r"[\w.+-]+@[\w-]+\.[\w.]+",
    "номер документа / длинное число": r"\bполис\w*|\bСНИЛС\b|\bпаспорт\w*|\b\d{6,}\b",
    "учреждение (сад, школа, №)": r"детск\w*\s+сад\w*|\bшкол\w*\s*№|№\s*\d+|\bгимнази\w*|\bлице[йя]\w*",
    "город (г. X / названия)": r"\bг\.\s*[А-ЯЁ]|Бишкек|Москв|Алмат|Ош\b|Каракол|Джалал|Токмок|Нарын|Талас|Баткен",
}


def load_texts():
    """Список (набор, номер строки, текст). Тексты только в памяти; наружу пишутся лишь в приватный файл."""
    out = []
    d = pd.read_excel(ROOT / "reports_deidentified_dev_protocols.xlsx", sheet_name="Без исключённых 433", dtype=object)
    d = d[d["excluded_manual"].isna()]
    txt = d[SECTIONS].fillna("").astype(str).agg(" \n ".join, axis=1)
    out += [(str(s), int(i), t) for i, s, t in zip(d.index, d["set"], txt)]
    for part in ["part1", "part4"]:
        v = pd.read_excel(ROOT / "stageA" / "human" / f"{part}.xlsx", dtype=object)
        out += [(part, int(i), t) for i, t in v["Текст заключения (разделы)"].fillna("").astype(str).items()]
    seen, uniq = set(), []
    for s, i, t in out:
        if t.strip() and t not in seen:
            seen.add(t)
            uniq.append((s, i, t))
    return uniq


def mask(n):
    return "0" if n == 0 else ("<10" if n < 10 else str(n))


def main():
    texts = load_texts()
    rows, matches = [], []
    for cat, pat in PATTERNS.items():
        rx = re.compile(pat, re.M)
        n_txt = n_hits = 0
        for s, i, t in texts:
            found = list(rx.finditer(t))
            if found:
                n_txt += 1
                n_hits += len(found)
                for m in found:
                    a, b = max(0, m.start() - 50), min(len(t), m.end() + 50)
                    matches.append({"категория": cat, "набор": s, "строка в файле": i, "совпадение": m.group(0),
                                    "контекст": t[a:b].replace("\n", " "), "реальный идентификатор? (да/нет)": ""})
        rows.append({"категория": cat, "текстов с совпадением": mask(n_txt), "совпадений": mask(n_hits)})
    rows.insert(0, {"категория": "N уникальных текстов", "текстов с совпадением": str(len(texts)), "совпадений": ""})
    pd.DataFrame(rows).to_csv(ROOT / "results" / "pii_check.csv", index=False)
    pd.DataFrame(matches).to_excel(ROOT / "pii_matches_PRIVATE.xlsx", index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
