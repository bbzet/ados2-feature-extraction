"""Описательная статистика выборки для раздела Data статьи. Только агрегаты.

Запуск: python -I evaluation/describe.py  ->  results/describe.csv
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd

import cohort as CO
import data as D


def main():
    rows = []
    add = lambda k, v: rows.append({"metric": k, "value": v})

    df = CO.load_cohort()
    add("records_total", len(df))
    add("records_excluded", int(df["is_excluded"].sum()))
    reasons = df.loc[df["is_excluded"], "excluded"].astype(str).str.replace(r"^duplicate.*", "duplicate", regex=True)
    for reason, n in reasons.value_counts().items():  # без ID отчётов
        add(f"excluded_reason:{reason}", int(n))
    live = df[~df["is_excluded"]].copy()
    add("records_included", len(live))
    add("specialists", int(live["specialist"].nunique()))
    for m, n in live["module"].value_counts().sort_index().items():
        add(f"module:{m}", int(n))
    age = pd.to_numeric(live["age_months"], errors="coerce").dropna()
    add("age_months_n", len(age))
    add("age_months_median", float(age.median()))
    add("age_months_q1", float(age.quantile(0.25)))
    add("age_months_q3", float(age.quantile(0.75)))
    for s, n in live["sex"].astype(str).str.strip().value_counts().items():
        add(f"sex:{s}", int(n))
    add("asd_records", int(live["asd"].sum()))
    add("css_known", int(live["css"].notna().sum()))

    c = pd.read_excel(D.ROOT / "stageA" / "claude" / "claude_labels_all.xlsx", dtype=object)
    add("C_reports_all", len(c))
    for s, n in c["set"].value_counts().items():
        add(f"C_set:{s}", int(n))
    add("C_excluded_manual", int(c["excluded_manual"].notna().sum()))

    out = pd.DataFrame(rows)
    out.to_csv(CO.OUT / "describe.csv", index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
