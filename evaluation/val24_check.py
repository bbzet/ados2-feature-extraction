"""Дополнительная проверка (post hoc, 2026-12-17): 24 валидационных отчёта, которые эксперты A и B
разметили независимо друг от друга уже после того, как анализы были закреплены (expertA_24.xlsx,
expertB_24.xlsx в корне проекта). Та же процедура, что для 45 отложенных отчётов
(sym_contrast_extra.py): κw по 14 признакам, симметричный контраст mean(κw C–A, κw C–B) − κw A–B,
среднее по 14 признакам, кластерный бутстрап по отчётам (2000, seed metrics.SEED).
Руководство уточнялось только на партиях 1–3; меток экспертов для этих 24 отчётов при разработке не было.
Метки C (API run1) получены до разметки экспертов.

    H_SET=75 C_LABELS=api python -I -X utf8 evaluation/val24_check.py
Выход: <OUT>/val24_check.csv. Только агрегаты."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import metrics as M  # noqa: E402
from ars_revision_checks import stats, FEATS  # noqa: E402
from run_eval import enc  # noqa: E402


def load_expert(name, col):
    df = pd.read_excel(D.ROOT / name, dtype=object)
    df.columns = [str(c).replace(": ПРОВЕРКА", "").strip() for c in df.columns]
    df["report_id"] = df["report_id"].astype(str).str.strip()
    return D._wide_to_long(df.rename(columns=D.RU2KEY), col)


def main(n_boot=M.N_BOOT, seed=M.SEED):
    A, B = load_expert("expertA_24.xlsx", "A"), load_expert("expertB_24.xlsx", "B")
    sets = D.load_c_sets()
    assert all(sets.get(r) == "validation" for r in A.report_id.unique()), "не валидационные отчёты"
    w = A.merge(B, on=["report_id", "feature"]) \
         .merge(D.load_method("C")[["report_id", "feature", "C"]], on=["report_id", "feature"]) \
         .merge(D.load_method("R")[["report_id", "feature", "R"]], on=["report_id", "feature"])
    w = w[w.A.notna() & w.B.notna()]
    for c in "ABCR":
        w[c] = w[c].map(enc)
    ids = np.array(sorted(w.report_id.unique()))
    by = {rid: g for rid, g in w.groupby("report_id")}
    con = lambda s: (s["CA"] + s["CB"]) / 2 - s["AB"]  # noqa: E731
    point = {f: stats(w[w.feature == f], D.SCALE[f]) for f in FEATS}
    rng = np.random.default_rng(seed)
    pooled, med = [], []
    for _ in range(n_boot):
        b = pd.concat([by[i] for i in rng.choice(ids, len(ids))])
        st = [stats(b[b.feature == f], D.SCALE[f]) for f in FEATS]
        pooled.append(np.nanmean([con(s) for s in st]))
        med.append(np.nanmedian([s["CA"] for s in st]))
    rows = [{"feature": f, **point[f], "sym_contrast": con(point[f])} for f in FEATS]
    T = pd.DataFrame(rows)
    pq = lambda v: np.percentile(np.array(v)[~np.isnan(v)], [2.5, 97.5])  # noqa: E731
    lo, hi = pq(pooled)
    mlo, mhi = pq(med)
    raw = {f"raw_{x}{y}": float((w[x] == w[y]).mean()) for x, y in ["AB", "CA", "CB"]}
    summ = {"n_reports": len(ids), "n_cells": len(w),
            "median_CA": np.nanmedian(T.CA), "median_CA_lo": mlo, "median_CA_hi": mhi,
            "median_AB": np.nanmedian(T.AB), "median_RA": np.nanmedian(T.RA),
            "pooled_sym_contrast": np.nanmean(T.sym_contrast), "lo": lo, "hi": hi, **raw}
    T = pd.concat([T, pd.DataFrame([{"feature": "__summary__", **summ}])], ignore_index=True)
    T.to_csv(D.OUT_DIR / "val24_check.csv", index=False, encoding="utf-8-sig")
    print(T.drop(columns=[c for c in summ if c in T]).round(3).to_string(index=False))
    print({k: round(float(v), 4) for k, v in summ.items()})


if __name__ == "__main__":
    main()
