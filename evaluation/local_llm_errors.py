"""Error summary of method L on the development reference (batches 1-3, NOT the held-out set).

Per feature: agreement with H, share of L above / below H, and the confusion table H level x L level.
Counts only, no texts. Used to adapt the guideline for the local model.

    H_SET=75 python -I -X utf8 evaluation/local_llm_errors.py qwen3.5_9b_dev_v33
Output: results/local_llm/<tag>/dev_errors_ru.md
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

TAG = sys.argv[1]
OUT = D.ROOT / "results" / "local_llm" / TAG
lab = json.loads((OUT / "labels.json").read_text(encoding="utf-8"))
L = pd.DataFrame([{"report_id": str(r), "feature": D.FEAT_KEYS[int(k) - 1], "L": D.norm_value(v)}
                  for r, d in lab.items() for k, v in d.items()])
H = D.human_reference("A")
H = H[(H["part"].map(D.subset_of) != D.HELD) & H["H"].notna()][["report_id", "feature", "H"]]
H["report_id"] = H["report_id"].astype(str)
w = H.merge(L, on=["report_id", "feature"])
key = lambda v: 9 if v == D.U else int(v)
lab_ = lambda v: "U" if v == D.U else str(v)
s = [f"# Ошибки L ({TAG}) на партиях 1–3, отчётов: {w.report_id.nunique()}\n"]
for f in D.FEAT_KEYS:
    g = w[w.feature == f]
    kn = g[(g.H != D.U) & (g.L != D.U)]
    up = (kn.L.astype(int) > kn.H.astype(int)).mean() if len(kn) else float("nan")
    dn = (kn.L.astype(int) < kn.H.astype(int)).mean() if len(kn) else float("nan")
    s.append(f"## {f}: совпадение {(g.H == g.L).mean():.2f} (n={len(g)}); среди известных: L выше {up:.2f}, ниже {dn:.2f}; "
             f"L=U при известном H: {int(((g.L == D.U) & (g.H != D.U)).sum())}, L известно при H=U: {int(((g.H == D.U) & (g.L != D.U)).sum())}")
    ct = pd.crosstab(g.H.map(lab_), g.L.map(lab_)).rename_axis(index="H", columns="L")
    s.append(ct.to_string() + "\n")
(OUT / "dev_errors_ru.md").write_text("\n".join(s), encoding="utf-8")
print("\n".join(s))
