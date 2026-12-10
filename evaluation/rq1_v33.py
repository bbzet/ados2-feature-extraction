"""RQ1 для меток C по финальной инструкции v3.3 (переразметка 99 валидационных отчётов, 2026-12-09).

Сравнения (раздельно, на одних и тех же ячейках эталона H):
  - C v3.3 и R против H (эталон: part1–3 + part4 разметчика A или B), с CI разности C3.3 − R;
  - C v3.3 и C v3.0 (исходные метки) против H, с CI разности C3.3 − C3.0;
  - изменение меток C: v3.3 против v3.0 по признакам (без эталона).
Выход — только агрегаты: results/a_text_extraction_v33.csv, results/error_types_v33.csv,
results/c_v33_vs_v30_change.csv, results/rq1_v33_summary_ru.md.

    python -I evaluation/rq1_v33.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import metrics as M  # noqa: E402
from run_eval import enc, evaluate, with_all, error_types, table, ci, f2  # noqa: E402

assert D.C_LABELS == "v30", "запускать без C_LABELS: C3.0 берётся из исходного файла"
OUT = D.ROOT / "results" / ("h75" if D.H_SET == "75" else "")
OUT.mkdir(parents=True, exist_ok=True)
V33 = D.STAGE / "claude" / "claude_labels_val_v33.xlsx"


def load_v33():
    df = pd.read_excel(V33, dtype=object)
    df["report_id"] = df["report_id"].astype(str).str.strip()
    return D._wide_to_long(df, "C33")


def main():
    C30, R, C33 = D.load_method("C"), D.load_method("R"), load_v33()
    meth = C33.merge(C30, on=["report_id", "feature"]).merge(R, on=["report_id", "feature"])
    assert meth[["C33", "C", "R"]].notna().all().all()
    meth = meth.rename(columns={"C": "C30"})

    tabs, errs = [], []
    for variant in ["A", "B"]:
        H = D.human_reference(variant)
        H = H[H["H"].notna()]
        df = H.merge(meth, on=["report_id", "feature"], how="left")
        assert df[["C33", "C30", "R"]].notna().all().all(), "нет меток C3.3 для части отчётов H"
        for c in ["H", "C33", "C30", "R"]:
            df[c] = df[c].map(enc)
        df["ref_variant"] = variant
        df["subset"] = df["part"].map(D.subset_of)
        d2 = with_all(df, "subset", "все").drop_duplicates(["report_id", "feature", "subset"])
        for pair in (["C33", "R"], ["C33", "C30"]):
            t = evaluate(d2, "H", pair, ["ref_variant", "subset"])
            t.insert(0, "pair", f"{pair[0]} vs {pair[1]}")
            tabs.append(t)
        for p in ["C33", "C30", "R"]:
            errs.append(error_types(df, "H", p, f"{p} vs H (part4={variant})"))
    A = pd.concat(tabs, ignore_index=True)
    A.to_csv(OUT / "a_text_extraction_v33.csv", index=False, encoding="utf-8-sig")
    E = pd.concat(errs, ignore_index=True)
    E.to_csv(OUT / "error_types_v33.csv", index=False, encoding="utf-8-sig")

    # изменение меток C на всех 99 отчётах
    m = meth.copy()
    m["same"] = m["C33"] == m["C30"]
    ch = m.groupby("feature").agg(n_reports=("report_id", "nunique"), same=("same", "mean")).reindex(D.FEAT_KEYS)
    ch["n_changed"] = m.groupby("feature")["same"].apply(lambda s: int((~s).sum())).reindex(D.FEAT_KEYS)
    ch = ch.reset_index()
    ch.to_csv(OUT / "c_v33_vs_v30_change.csv", index=False, encoding="utf-8-sig")

    s = ["# RQ1 для меток C по инструкции v3.3 (сгенерировано evaluation/rq1_v33.py)\n",
         "Метки C v3.3 — переразметка 99 валидационных отчётов 2026-12-09 (Claude Opus 5.5, пачки по 5). "
         "Метрики и бутстрап — как в run_eval.py (те же функции, тот же seed). Только агрегаты.\n"]
    for variant in ["A", "B"]:
        for pair in ["C33 vs R", "C33 vs C30"]:
            t = A[(A.pair == pair) & (A.ref_variant == variant) & (A.subset == "все")]
            preds = pair.split(" vs ")
            s.append(table(t, preds, f"Эталон H (part4 = {variant}): {pair}; Δ = {preds[0]} − {preds[1]}"))
    s.append("\n## Изменение меток C: v3.3 против v3.0 (99 отчётов, все ячейки)\n")
    s.append("| Признак | отчётов | доля совпадения | изменено |")
    s.append("|---|---|---|---|")
    for _, r in ch.iterrows():
        s.append(f"| {r.feature} | {r.n_reports} | {f2(r.same)} | {r.n_changed} |")
    s.append("\n## Структура расхождений с H (все признаки)\n")
    s.append("| Сравнение | ячеек | расхождений |")
    s.append("|---|---|---|")
    for comp, g in E.groupby("comparison", sort=False):
        s.append(f"| {comp} | {int(g.n_cells.sum())} | {int(g.n_errors.sum())} |")
    (OUT / "rq1_v33_summary_ru.md").write_text("\n".join(s), encoding="utf-8")
    print("ok: results/a_text_extraction_v33.csv, error_types_v33.csv, c_v33_vs_v30_change.csv, rq1_v33_summary_ru.md")


if __name__ == "__main__":
    main()
