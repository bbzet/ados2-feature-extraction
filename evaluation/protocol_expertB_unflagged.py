"""Чувствительность (по отзыву Paperpal, 2026-12-16; post hoc): первичный анализ (1) из
expertB_protocol_plan.md — сырое согласие с P, C минус среднее A и B — без 8 помеченных протоколов.
Та же процедура, что в protocol_expertB.py (кластерный бутстрап по отчётам, 20 000, тот же seed).
    H_SET=75 C_LABELS=api python -I -X utf8 evaluation/protocol_expertB_unflagged.py
Выход: <OUT>/protocol_expertB_unflagged.csv. Только агрегаты."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import protocol_expertB as PB  # noqa: E402


def main():
    A = PB.load_expert(D.ROOT / "by_experts30.xlsx", "A")
    B = PB.load_expert(D.ROOT / "by_expertB_30.xlsx", "B")
    P, _ = D.load_protocols()
    flagged = set(P.loc[P.flagged, "report_id"])
    lab = A.merge(B, on=["report_id", "feature"]).merge(D.load_method("C"), on=["report_id", "feature"], how="left")
    ab = lab[lab.A.notna() & lab.B.notna()].copy()
    for c in ["A", "B", "C"]:
        ab[c] = ab[c].map(PB.enc)
    pab = P[P["P"].notna()].merge(ab, on=["report_id", "feature"])
    pab["P"] = pab["P"].map(PB.enc)
    rows = []
    for name, sub in [("all 30", pab), ("without flagged", pab[~pab.report_id.isin(flagged)])]:
        uniq = np.array(sorted(sub.report_id.unique()))
        rng = np.random.default_rng(PB.M.SEED)
        Wb = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=PB.N_BOOT).astype(float)
        ridx = pd.Index(uniq).get_indexer(sub.report_id)
        pr = lambda v: np.bincount(ridx, weights=v.astype(float), minlength=len(uniq))  # noqa: E731
        n = pr(np.ones(len(sub)))
        agr = {x: pr((sub[x] == sub.P).to_numpy()) for x in "ABC"}
        est = {x: agr[x].sum() / n.sum() for x in agr}
        bt = {x: (Wb @ agr[x]) / (Wb @ n) for x in agr}
        d = bt["C"] - (bt["A"] + bt["B"]) / 2
        rows.append({"set": name, "n_reports": len(uniq), "n_labels": len(sub), **est,
                     "D1": est["C"] - (est["A"] + est["B"]) / 2,
                     "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5)})
    T = pd.DataFrame(rows)
    T.to_csv(PB.OUT / "protocol_expertB_unflagged.csv", index=False, encoding="utf-8-sig")
    print(T.round(4).to_string())


if __name__ == "__main__":
    main()
