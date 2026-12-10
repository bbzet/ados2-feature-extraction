"""Post hoc анализ (2026-12-09): инициирование совместного внимания (признак 5) по узкому определению.

Инструкция v3.4 = v3.3, в которой раздел 4.5 заменён текстом из версии 3.0 (привлечение внимания к предмету
вне досягаемости). Правило изменено ПОСЛЕ просмотра расхождений с H — это post hoc анализ, не основной.
Разметка: Claude Opus 5.5 через Claude Code, 4 свежие сессии, пачки по 5, только признак 5
(stageA/claude/v34_raw/). Сравнение C3.4, C3.3 (прогон 1) и C3.0 с H на одних и тех же ячейках.

    python -I evaluation/posthoc_v34_ja.py
Выход (агрегаты): results/posthoc_v34_ja.csv, results/posthoc_v34_ja_ru.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
from run_eval import enc, evaluate, with_all, table  # noqa: E402

assert D.C_LABELS == "v30", "запускать без C_LABELS: C3.0 берётся из исходного файла"
OUT = D.ROOT / "results" / ("h75" if D.H_SET == "75" else "")
OUT.mkdir(parents=True, exist_ok=True)
RAW = D.STAGE / "claude" / "v34_raw"
F = "ja_initiation"


def load_v34():
    key = json.loads((RAW / "code_to_id.json").read_text(encoding="utf-8"))
    rows = []
    for f in sorted(RAW.glob("batch_*_labels.json")):
        for code, lab in json.loads(f.read_text(encoding="utf-8")).items():
            v = D.norm_value(lab["5"])
            assert v == D.U or v in D.SCALE[F], (code, v)
            rows.append({"report_id": key[code], "feature": F, "C34": v})
    df = pd.DataFrame(rows)
    assert df.report_id.nunique() == len(key) == len(df), "неполная разметка v3.4"
    return df


def main():
    c34 = load_v34()
    c33 = pd.read_excel(D.STAGE / "claude" / "claude_labels_val_v33.xlsx", dtype=object)
    c33["report_id"] = c33["report_id"].astype(str).str.strip()
    c33 = D._wide_to_long(c33, "C33")
    c30 = D.load_method("C").rename(columns={"C": "C30"})
    m = c34.merge(c33, on=["report_id", "feature"]).merge(c30, on=["report_id", "feature"])
    change = {"C34_vs_C33_same": float((m.C34 == m.C33).mean()), "C34_vs_C30_same": float((m.C34 == m.C30).mean()),
              "n_reports": len(m)}
    tabs = []
    for variant in ["A", "B"]:
        H = D.human_reference(variant)
        H = H[H["H"].notna() & (H.feature == F)]
        df = H.merge(m, on=["report_id", "feature"])
        for c in ["H", "C34", "C33", "C30"]:
            df[c] = df[c].map(enc)
        df["ref_variant"] = variant
        df["subset"] = df["part"].map(D.subset_of)
        d2 = with_all(df, "subset", "все").drop_duplicates(["report_id", "feature", "subset"])
        for pair in (["C34", "C33"], ["C34", "C30"]):
            t = evaluate(d2, "H", pair, ["ref_variant", "subset"])
            t.insert(0, "pair", f"{pair[0]} vs {pair[1]}")
            tabs.append(t)
    T = pd.concat(tabs, ignore_index=True)
    T.to_csv(OUT / "posthoc_v34_ja.csv", index=False, encoding="utf-8-sig")
    s = ["# Post hoc: инициирование совместного внимания по узкому определению (сгенерировано "
         "evaluation/posthoc_v34_ja.py)\n",
         "v3.4 = v3.3 с разделом 4.5 из версии 3.0. Правило изменено после просмотра расхождений с H; "
         "результат не заменяет основной анализ. Только агрегаты.\n",
         f"Совпадение меток на 99 отчётах: C3.4 с C3.3 — {change['C34_vs_C33_same']:.2f}, "
         f"C3.4 с C3.0 — {change['C34_vs_C30_same']:.2f}.\n"]
    for variant in ["A", "B"]:
        for sub in ["все", "part1–3", D.HELD]:
            for pair in ["C34 vs C33", "C34 vs C30"]:
                t = T[(T.pair == pair) & (T.ref_variant == variant) & (T.subset == sub)]
                p = pair.split(" vs ")
                s.append(table(t, p, f"Эталон part4 = {variant}, {sub}: {pair}; Δ = {p[0]} − {p[1]}"))
    (OUT / "posthoc_v34_ja_ru.md").write_text("\n".join(s), encoding="utf-8")
    print("ok: results/posthoc_v34_ja.csv, posthoc_v34_ja_ru.md")


if __name__ == "__main__":
    main()
