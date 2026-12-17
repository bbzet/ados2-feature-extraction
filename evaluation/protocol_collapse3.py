"""Чувствительность сравнения с протоколами (P): уровень 3 -> 2 у E, C, R для признаков,
у которых среди кодов P на 30 протоколах нет уровня 3. Только агрегаты.

Запуск: H_SET=75 C_LABELS=api python -I -X utf8 evaluation/protocol_collapse3.py
Выход: results/api_h75/protocol_collapse3.csv
"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import metrics as M  # noqa: E402
from protocol_experts import load_expert, enc, stats  # noqa: E402


def main():
    E, _ = load_expert()
    P, _ = D.load_protocols()
    methods = D.load_method("C").merge(D.load_method("R"), on=["report_id", "feature"])
    ep = P[P["P"].notna()].merge(E[E["E"].notna()], on=["report_id", "feature"]).merge(methods, on=["report_id", "feature"])
    for c in ["P", "E", "C", "R"]:
        ep[c] = ep[c].map(enc)
    rows = []
    tot = {"orig": {k: 0 for k in "ECR"}, "coll": {k: 0 for k in "ECR"}}
    for feat in D.FEAT_KEYS:
        g = ep[ep.feature == feat].copy()
        if g.empty:
            continue
        pmax = g.P[g.P != M.UNK].max()
        coll = (3 in D.SCALE[feat]) and pmax <= 2
        h = g.copy()
        if coll:
            for c in "ECR":
                h[c] = h[c].where(h[c] != 3, 2)
        r = {"feature": feat, "n_cells": len(g), "P_max": pmax, "collapsed": coll}
        for c in "ECR":
            r[f"{c}_kw_orig"] = stats(g, "P", c, feat)["kappa_w"]
            r[f"{c}_kw_coll"] = stats(h, "P", c, feat)["kappa_w"]
            r[f"{c}_raw_orig"] = (g[c] == g.P).mean()
            r[f"{c}_raw_coll"] = (h[c] == h.P).mean()
            tot["orig"][c] += int((g[c] == g.P).sum()); tot["coll"][c] += int((h[c] == h.P).sum())
        rows.append(r)
    T = pd.DataFrame(rows)
    n = len(ep)
    T = pd.concat([T, pd.DataFrame([{"feature": "__all__", "n_cells": n,
        **{f"{c}_raw_orig": tot["orig"][c] / n for c in "ECR"}, **{f"{c}_raw_coll": tot["coll"][c] / n for c in "ECR"}}])])
    T.to_csv(D.OUT_DIR / "protocol_collapse3.csv", index=False, encoding="utf-8-sig")
    print(T.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
