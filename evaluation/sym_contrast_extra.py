"""Дополнительные проверки RQ1 на отложенных отчётах (партии 4–5) по рецензиям раунда 3.

1. Поправка Холма к 14 симметричным контрастам mean(κw C–A, κw C–B) − κw A–B (бутстрап-p, как для C − R).
2. Сводный симметричный контраст: среднее по 14 признакам, совместный кластерный бутстрап по отчётам.
3. Структура несогласий C с A только на отложенных отчётах.

Запуск: H_SET=75 C_LABELS=api python -I -X utf8 evaluation/sym_contrast_extra.py
Выход: results/api_h75/sym_contrast_extra.csv, sym_contrast_errors_heldout.csv (только агрегаты).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import metrics as M  # noqa: E402
from ars_revision_checks import wide, stats, FEATS  # noqa: E402

OUT = D.OUT_DIR


def main(n_boot=M.N_BOOT, seed=M.SEED):
    w = wide()
    ids = np.array(sorted(w.report_id.unique()))
    by = {rid: g for rid, g in w.groupby("report_id")}
    point = {f: stats(w[w.feature == f], D.SCALE[f]) for f in FEATS}
    con = lambda s: (s["CA"] + s["CB"]) / 2 - s["AB"]
    rng = np.random.default_rng(seed)
    boot = {f: [] for f in FEATS}
    pooled = []
    for _ in range(n_boot):
        b = pd.concat([by[i] for i in rng.choice(ids, len(ids))])
        vals = []
        for f in FEATS:
            v = con(stats(b[b.feature == f], D.SCALE[f]))
            boot[f].append(v)
            vals.append(v)
        pooled.append(np.nanmean(vals))
    rows, pv = [], {}
    for f in FEATS:
        v = pd.Series(boot[f]).dropna()
        p = min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean())) if len(v) else np.nan
        pv[f] = p
        lo, hi = np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)
        rows.append({"feature": f, "sym_contrast": con(point[f]), "lo": lo, "hi": hi, "p_boot": p})
    T = pd.DataFrame(rows)
    ps = pd.Series(pv).dropna().sort_values()
    adj, prev, m = {}, 0, len(ps)
    for i, (f, p) in enumerate(ps.items()):
        prev = max(prev, min(1.0, (m - i) * p)); adj[f] = prev
    T["p_holm"] = T.feature.map(adj)
    pooled = np.array(pooled)
    pt = np.nanmean([con(point[f]) for f in FEATS])
    lo, hi = np.percentile(pooled[~np.isnan(pooled)], [2.5, 97.5])
    T = pd.concat([T, pd.DataFrame([{"feature": "__pooled_mean_14__", "sym_contrast": pt, "lo": lo, "hi": hi}])])
    T.to_csv(OUT / "sym_contrast_extra.csv", index=False, encoding="utf-8-sig")
    print(T.round(4).to_string(index=False))

    # несогласия C с A на отложенных отчётах
    e = []
    for f in FEATS + ["__all__"]:
        g = w if f == "__all__" else w[w.feature == f]
        a, c = g.A.values, g.C.values
        U = M.UNK
        d = a != c
        e.append({"feature": f, "cells": len(g), "disagree": int(d.sum()),
                  "C_U_A_level": int(((c == U) & (a != U)).sum()), "C_level_A_U": int(((c != U) & (a == U)).sum()),
                  "missed": int(((c == 0) & (a != U) & (a > 0)).sum()),
                  "false": int(((a == 0) & (c != U) & (c > 0)).sum()),
                  "higher": int(((a != U) & (c != U) & (a > 0) & (c > a)).sum()),
                  "lower": int(((a != U) & (c != U) & (c > 0) & (c < a)).sum())})
    E = pd.DataFrame(e)
    E.to_csv(OUT / "sym_contrast_errors_heldout.csv", index=False, encoding="utf-8-sig")
    print(E.to_string(index=False))


if __name__ == "__main__":
    main()
