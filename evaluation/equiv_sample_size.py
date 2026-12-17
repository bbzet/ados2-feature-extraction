"""Сколько отложенных отчётов понадобилось бы, чтобы показать эквивалентность C экспертам (порог −0.10).

Грубая оценка: ширина бутстрап-интервала симметричного контраста убывает как 1/sqrt(n). Для признака с
оценкой d > −0.10 и нижней границей lo (при n = 45) нужное n ≈ 45 · ((d − lo) / (d + 0.10))², если считать
оценку d неизменной. Порог −0.10 выбран после результатов (post hoc). Признаки с d ≤ −0.10 эквивалентность
при этом пороге не покажут ни при каком n. Только агрегаты.

    H_SET=75 C_LABELS=api python -I -X utf8 evaluation/equiv_sample_size.py
Выход: results/api_h75/equiv_sample_size.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402

MARGIN, N0 = -0.10, 45
T = pd.read_csv(D.OUT_DIR / "ars_rq1_checks.csv")
rows = []
for _, r in T.iterrows():
    d, lo = r.meanC_minus_AB, r.meanC_minus_AB_lo
    if lo > MARGIN:
        need = "уже"
    elif d <= MARGIN:
        need = "не достижимо"
    else:
        need = int(np.ceil(N0 * ((d - lo) / (d - MARGIN)) ** 2))
    rows.append({"feature": r.feature, "sym_contrast": round(d, 3), "lo": round(lo, 3), "n_needed": need})
out = pd.DataFrame(rows)
out.to_csv(D.OUT_DIR / "equiv_sample_size.csv", index=False, encoding="utf-8-sig")
print(out.to_string(index=False))
