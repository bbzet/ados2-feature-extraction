"""Загрузка и нормализация меток H, C, R, P. Исходные файлы только читаются.

Значения меток после нормализации: int (уровень), 'U' («Неизвестно» = не упомянуто / вне шкалы),
None (ячейка пустая = метки нет; такие ячейки исключаются, а не считаются нулём).
"""
from pathlib import Path
import os
import re
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
STAGE = ROOT / "stageA"
U = "U"
# Какие метки C использовать: v30 — исходные (claude_labels_all.xlsx); v33 — валидационные отчёты
# переразмечены по финальной инструкции v3.3. Выходы v33 пишутся в results/v33/, исходные — в results/.
C_LABELS = os.environ.get("C_LABELS", "v30")
# Эталон H: 45 — part1–3 + part4 (как раньше); 75 — плюс part5 (30 новых отложенных отчётов, два разметчика:
# S11 → part5.xlsx = A, S12 → part5_another.xlsx = B). Отложенные части — part4 и part5.
H_SET = os.environ.get("H_SET", "45")
assert H_SET in ("45", "75")
HELD = "part4" if H_SET == "45" else "held-out"
HELD_PREFIXES = ("part4",) if H_SET == "45" else ("part4", "part5")
# api — все отчёты переразмечены через Claude API (Opus 5.5, v3.3, 2026-12-15), stageA/claude/api_v33/<C_RUN>/.
C_RUN = os.environ.get("C_RUN", "run1")
_sub = ("api" if C_LABELS == "api" else "v33" if C_LABELS == "v33" else ("v30" if H_SET == "75" else "")) + ("_h75" if H_SET == "75" else "")
OUT_DIR = Path(os.environ["OUT_DIR"]) if os.environ.get("OUT_DIR") else ROOT / "results" / _sub  # override for ablations


def subset_of(part):
    return HELD if str(part).startswith(HELD_PREFIXES) else "part1–3"

# (ключ, русское название, шкала) — по results/annotation_codebook_ru.md
FEATURES = [
    ("eye_contact", "Зрительный контакт", [0, 2]),
    ("response_to_name", "Реакция на имя", [0, 1, 2, 3]),
    ("pointing", "Указательный жест", [0, 1, 2, 3]),
    ("showing", "Показывание предметов", [0, 1, 2]),
    ("ja_initiation", "Инициирование совместного внимания", [0, 1, 2]),
    ("ja_response", "Реакция на совместное внимание", [0, 1, 2, 3]),
    ("pretend_play", "Игра понарошку / воображение", [0, 1, 2, 3]),
    ("friendships", "Понимание отношений / дружба", [0, 1, 2, 3]),
    ("movements_mannerisms", "Стереотипные движения", [0, 1, 2, 3]),
    ("interests", "Повторяющиеся интересы и действия", [0, 1, 2, 3]),
    ("sensory", "Сенсорные интересы", [0, 1, 2, 3]),
    ("anxiety", "Тревожность", [0, 1, 2]),
    ("intonation", "Интонация", [0, 1, 2]),
    ("gestures", "Неуказательные жесты", [0, 1, 2]),
    ("shared_enjoyment", "Разделённое удовольствие", [0, 1, 2, 3]),
]
FEAT_KEYS = [f[0] for f in FEATURES]
RU2KEY = {ru: k for k, ru, _ in FEATURES}
SCALE = {k: s for k, _, s in FEATURES}


def norm_value(v):
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return None
    s = str(v).strip()
    if s == "" or s.lower() == "nan":
        return None
    if s.lower() == "неизвестно":
        return U
    try:
        f = float(s.replace(",", "."))
    except ValueError:
        raise ValueError(f"Неожиданное значение метки: {s!r}")
    if f != int(f):
        raise ValueError(f"Нецелое значение метки: {s!r}")
    return int(f)


def norm_module(v):
    s = str(v).strip()
    if s.lower().startswith("toddler"):
        return "Toddler"
    return str(int(float(s)))


def _wide_to_long(df, source):
    rows = []
    for _, r in df.iterrows():
        for k in FEAT_KEYS:
            if k in df.columns:
                rows.append({"report_id": r["report_id"], "feature": k, source: norm_value(r[k])})
    return pd.DataFrame(rows)


def load_method(name):
    """C или R: длинная таблица report_id, feature, <name>; исключённые вручную отчёты убраны.

    При C_LABELS=v33 метки C валидационных отчётов (все 15 признаков) берутся из переразметки
    по инструкции v3.3 (stageA/claude/claude_labels_val_v33.xlsx, прогон 1); остальные отчёты — как были."""
    f = {"C": STAGE / "claude" / "claude_labels_all.xlsx", "R": STAGE / "rules" / "rules_labels_all.xlsx"}[name]
    df = pd.read_excel(f, dtype=object)
    df["report_id"] = df["report_id"].astype(str).str.strip()
    df = df[df["excluded_manual"].isna()]
    if name == "C" and C_LABELS == "v33":
        v = pd.read_excel(STAGE / "claude" / "claude_labels_val_v33.xlsx", dtype=object)
        v["report_id"] = v["report_id"].astype(str).str.strip()
        v = v.set_index("report_id")
        val = df["set"].eq("validation")
        assert set(df.loc[val, "report_id"]) == set(v.index), "набор валидационных отчётов не совпадает с v3.3"
        for k in FEAT_KEYS:
            df.loc[val, k] = df.loc[val, "report_id"].map(v[k]).values
    if name == "C" and C_LABELS == "api":
        import json
        lab = {}
        for line in (STAGE / "claude" / "api_v33" / C_RUN / "labels.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "labels" in r:
                lab[str(r["report_id"]).strip()] = r["labels"]
        if C_RUN == "run1":
            assert set(df["report_id"]) == set(lab), "набор отчётов не совпадает с переразметкой API"
        df = df[df["report_id"].isin(lab)].copy()
        for i, k in enumerate(FEAT_KEYS, 1):
            df[k] = df["report_id"].map(lambda x: lab[x][str(i)]).values
    return _wide_to_long(df, name)


def load_c_sets():
    df = pd.read_excel(STAGE / "claude" / "claude_labels_all.xlsx", dtype=object)
    return dict(zip(df["report_id"].astype(str).str.strip(), df["set"]))


HUMAN_FILES = {
    "part1": "part1.xlsx",
    "part2": "part2.xlsx",
    "part3": "part3.xlsx",
    "part4_A": "part4.xlsx",
    "part4_B": "part4_another.xlsx",
    "part5_A": "part5.xlsx",
    "part5_B": "part5_another.xlsx",
}


def load_human(part):
    df = pd.read_excel(STAGE / "human" / HUMAN_FILES[part], dtype=object)
    df.columns = [str(c).replace(": ПРОВЕРКА", "").strip() for c in df.columns]
    df["report_id"] = df["report_id"].astype(str).str.strip()
    df = df.rename(columns=RU2KEY)
    feats = [k for k in FEAT_KEYS if k in df.columns]
    # в part1 тексты 99 отчётов, размечены только строки с хотя бы одной меткой
    df = df[df[feats].notna().any(axis=1)].copy()
    df["module"] = df["Модуль"].map(norm_module)
    long = _wide_to_long(df, "H")
    long = long.merge(df[["report_id", "module"]], on="report_id")
    long["part"] = part
    return long


def human_reference(variant):
    """Эталон H. variant 'A' или 'B' — чья разметка part4 используется."""
    parts = ["part1", "part2", "part3", f"part4_{variant}"] + ([f"part5_{variant}"] if H_SET == "75" else [])
    return pd.concat([load_human(p) for p in parts], ignore_index=True)


# ---------- протоколы ----------
# Перевод по results/annotation_codebook_ru.md, раздел 4.2.
# значение: (пункты, функция перевода); несколько пунктов -> max
EQ = "eq"
T012 = {0: 0, 1: 1, 2: 1, 3: 2}  # 0→0, 1–2→1, 3→2
T_EYE_TODDLER = {0: 0, 1: 2, 2: 2, 3: 2}
P_MAP = {
    "1": {"eye_contact": (["B1"], EQ), "response_to_name": (["B6"], EQ), "pointing": (["A7"], EQ),
          "showing": (["B9"], EQ), "ja_initiation": (["B10"], EQ), "ja_response": (["B11"], EQ),
          "pretend_play": (["C2"], EQ), "movements_mannerisms": (["D2"], EQ), "interests": (["D4"], EQ),
          "sensory": (["D1"], EQ), "anxiety": (["E3"], EQ), "intonation": (["A3"], EQ),
          "gestures": (["A8"], EQ), "shared_enjoyment": (["B5"], EQ)},
    "2": {"eye_contact": (["B1"], EQ), "response_to_name": (["B4"], EQ), "pointing": (["A6"], EQ),
          "showing": (["B5"], EQ), "ja_initiation": (["B6"], EQ), "ja_response": (["B7"], EQ),
          "pretend_play": (["C2"], EQ), "movements_mannerisms": (["D2"], EQ), "interests": (["D4"], EQ),
          "sensory": (["D1"], EQ), "anxiety": (["E3"], EQ)},
    "3": {"eye_contact": (["B1"], EQ), "pretend_play": (["C1"], EQ), "friendships": (["B6"], EQ),
          "movements_mannerisms": (["D2"], EQ), "interests": (["D4"], EQ), "sensory": (["D1"], EQ),
          "anxiety": (["E3"], EQ)},
    "4": {"eye_contact": (["B1"], EQ), "pretend_play": (["C1"], EQ), "friendships": (["B7"], EQ),
          "movements_mannerisms": (["D2"], EQ), "interests": (["D4"], EQ), "sensory": (["D1"], EQ),
          "anxiety": (["E3"], EQ)},
    "Toddler": {"eye_contact": (["B1"], T_EYE_TODDLER), "response_to_name": (["B7"], EQ),
                "pointing": (["A7"], EQ), "showing": (["B12"], T012), "ja_initiation": (["B13"], T012),
                "ja_response": (["B14"], EQ), "pretend_play": (["C2"], EQ),
                "movements_mannerisms": (["D2", "D3"], EQ), "interests": (["D5"], EQ),
                "sensory": (["D1"], EQ), "anxiety": (["E4"], T012)},
}
SHEET_MODULE = {"Модуль 1": "1", "Модуль 2": "2", "Модуль 3": "3", "Модуль 4": "4", "Toddler": "Toddler"}


def _item_code(col):
    m = re.match(r"^([A-E]\d+)\b", str(col).strip())
    return m.group(1) if m else None


def load_protocols():
    """Длинная таблица P после перевода в шкалу признаков + флаг «Проверить»."""
    xl = pd.read_excel(STAGE / "protocol_scores.xlsx", sheet_name=None, dtype=object)
    rows, audit = [], {"out_of_scale_to_U": 0, "missing_item": 0}
    for sheet, df in xl.items():
        if sheet not in SHEET_MODULE:
            continue
        module = SHEET_MODULE[sheet]
        codes = {_item_code(c): c for c in df.columns if _item_code(c)}
        for _, r in df.iterrows():
            if pd.isna(r["Код"]):
                continue
            if str(r.get("То же обследование", "")).strip().lower() != "да":
                continue
            rid = str(r["Код"]).strip()
            flagged = str(r.get("Проверить", "")).strip().lower() == "да"
            for feat, (items, tr) in P_MAP[module].items():
                vals = []
                for it in items:
                    if it not in codes:
                        raise KeyError(f"Нет столбца {it} на листе {sheet}")
                    vals.append(norm_value(r[codes[it]]))
                if any(v is None for v in vals):
                    audit["missing_item"] += 1
                    val = None
                else:
                    conv = []
                    for v in vals:
                        cv = v if tr == EQ else tr.get(v)
                        conv.append(cv)
                    if any(cv is None for cv in conv):
                        val = U
                    else:
                        val = max(conv)
                        if val not in SCALE[feat]:
                            val = U
                    if val == U:
                        audit["out_of_scale_to_U"] += 1
                rows.append({"report_id": rid, "module": module, "feature": feat, "P": val, "flagged": flagged})
    return pd.DataFrame(rows), audit
