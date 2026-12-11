"""Дополнительные агрегаты после повторной рецензии ARS (2026-12-11), отложенные отчёты (партии 4–5).

S17 распределение модулей в 45 отложенных отчётах (группы < 10 маскируются);
S7  партия 4: κw с A для двух независимых прогонов v3.3 (run 1 и run 2) по признакам;
S9  для κw = 1.00 (0 несогласий из n): односторонняя 95% верхняя граница доли несогласий 1 − 0.05^(1/n);
S23 eye contact: PABAK = 2·p_o − 1 для C–A, C–B, A–B.

    H_SET=75 python -I -X utf8 evaluation/ars_round2_checks.py
Выход: results/h75/ars_round2_checks.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import metrics as M  # noqa: E402
from run_eval import enc  # noqa: E402
from rq1_v33_run2 import load  # noqa: E402

assert D.H_SET == "75"
OUT = D.ROOT / "results" / "h75"
FEATS = [f for f, _, _ in D.FEATURES if f != "friendships"]
mask = lambda n: str(n) if n >= 10 or n == 0 else "<10"


def held(df):
    return df[df["part"].map(D.subset_of) == D.HELD]


def kw(x, y, cats):
    x, y = np.asarray(x).astype(int), np.asarray(y).astype(int)
    kn = (x != M.UNK) & (y != M.UNK)
    return (M.kappa(x[kn], y[kn], cats, True) if kn.sum() > 1 else np.nan), int(kn.sum()), int((x[kn] != y[kn]).sum())


rows = []
A = held(D.human_reference("A"))
mods = A.drop_duplicates("report_id")["module"].value_counts()
for m, n in sorted(mods.items(), key=lambda t: str(t[0])):
    rows.append({"check": "S17 module of held-out reports", "feature": str(m), "value": mask(int(n))})
rows.append({"check": "S17 module of held-out reports", "feature": "total", "value": str(A.report_id.nunique())})

a = load("claude_labels_val_v33.xlsx", "C33a")
b = load("claude_labels_val_v33_run2.xlsx", "C33b")
B = held(D.human_reference("B"))[["report_id", "feature", "H"]].rename(columns={"H": "B"})
w = A[["report_id", "feature", "H", "part"]].merge(a, on=["report_id", "feature"]).merge(B, on=["report_id", "feature"])
w = w.merge(b, on=["report_id", "feature"], how="left")
for c in ["H", "C33a", "B", "C33b"]:
    w[c] = w[c].map(lambda v: enc(v) if pd.notna(v) else np.nan)
b4 = w[w["part"].astype(str).str.startswith("part4") & w["H"].notna()]
for f in FEATS:
    g = b4[(b4.feature == f) & b4.C33b.notna()]
    cats = D.SCALE[f]
    k1, n1, _ = kw(g.H, g.C33a, cats)
    k2, n2, _ = kw(g.H, g.C33b, cats)
    rows.append({"check": "S7 batch 4 kw vs A, run1 / run2", "feature": f,
                 "value": f"{k1:.2f} / {k2:.2f} (known pairs {n1}/{n2}; reports {g.report_id.nunique()})"})

hw = w[w["H"].notna() & w["B"].notna()]
for f in FEATS:
    g = hw[hw.feature == f]
    for ref in ["H", "B"]:
        k, n, d = kw(g[ref], g.C33a, D.SCALE[f])
        if d == 0 and n > 0:
            rows.append({"check": f"S9 kw=1.00 C vs {'A' if ref == 'H' else 'B'}: 0 of n, one-sided 95% upper bound on disagreement",
                         "feature": f, "value": f"0/{n}; {1 - 0.05 ** (1 / n):.3f}"})

g = hw[hw.feature == "eye_contact"]
for x, y, lab in [("H", "C33a", "C–A"), ("B", "C33a", "C–B"), ("H", "B", "A–B")]:
    kn = (g[x] != M.UNK) & (g[y] != M.UNK)
    po = float((g[x][kn] == g[y][kn]).mean())
    rows.append({"check": "S23 eye contact PABAK", "feature": lab, "value": f"{2 * po - 1:.2f} (p_o {po:.2f}, n {int(kn.sum())})"})

T = pd.DataFrame(rows)
T.to_csv(OUT / "ars_round2_checks.csv", index=False, encoding="utf-8-sig")
print(T.to_string(index=False))
