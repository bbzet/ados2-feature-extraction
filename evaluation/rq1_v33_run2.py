"""Шум или систематика: второй независимый прогон C v3.3 на отчётах эталона H (2026-12-09).

Сравнивает три набора меток C на одних и тех же ячейках H (эталон part4 = A):
  C30 (исходные, v3.0), C33a (прогон 1 v3.3, все 99), C33b (прогон 2 v3.3, отчёты эталона, другой порядок).
Выход (только агрегаты): results/c_v33_two_runs.csv, results/c_v33_two_runs_ru.md.

    python -I evaluation/rq1_v33_run2.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import metrics as M  # noqa: E402
from run_eval import enc, f2  # noqa: E402

assert D.C_LABELS == "v30", "запускать без C_LABELS: C3.0 берётся из исходного файла"
OUT = D.ROOT / "results" / ("h75" if D.H_SET == "75" else "")
OUT.mkdir(parents=True, exist_ok=True)


def load(name, col):
    df = pd.read_excel(D.STAGE / "claude" / name, dtype=object)
    df["report_id"] = df["report_id"].astype(str).str.strip()
    return D._wide_to_long(df, col)


def diff_in_diff(df, runs=("C33a", "C33b", "mean"), n_boot=M.N_BOOT, seed=M.SEED):
    """Разность разностей доли полного совпадения с H (все признаки, все ячейки):
    (C30 − C33x) на пачках 1–3 минус (C30 − C33x) на пачке 4; x = a, b и среднее двух прогонов.
    Кластерный бутстрап: отчёты пересэмплируются внутри каждой части независимо."""
    rng = np.random.default_rng(seed)
    out = []
    parts = {s: [g for _, g in df[df.subset == s].groupby("report_id")] for s in ["part1–3", D.HELD]}

    def gap(groups, run):
        cells = pd.concat(groups)
        c30 = (cells.C30 == cells.H).mean()
        c33 = ((cells.C33a == cells.H).mean() + (cells.C33b == cells.H).mean()) / 2 if run == "mean" \
            else (cells[run] == cells.H).mean()
        return c30 - c33

    for run in runs:
        g13, g4 = gap(parts["part1–3"], run), gap(parts[D.HELD], run)
        bs = []
        for _ in range(n_boot):
            b13 = [parts["part1–3"][i] for i in rng.integers(0, len(parts["part1–3"]), len(parts["part1–3"]))]
            b4 = [parts[D.HELD][i] for i in rng.integers(0, len(parts[D.HELD]), len(parts[D.HELD]))]
            bs.append(gap(b13, run) - gap(b4, run))
        out.append({"v33_run": run, "gap_part1_3": g13, "gap_part4": g4, "did": g13 - g4,
                    "did_lo": np.percentile(bs, 2.5), "did_hi": np.percentile(bs, 97.5),
                    "n_reports_part1_3": len(parts["part1–3"]), "n_reports_part4": len(parts[D.HELD])})
    return pd.DataFrame(out)


def main():
    C = D.load_method("C").rename(columns={"C": "C30"})
    a, b = load("claude_labels_val_v33.xlsx", "C33a"), load("claude_labels_val_v33_run2.xlsx", "C33b")
    H = D.human_reference("A")
    H = H[H["H"].notna()]
    df = H.merge(C, on=["report_id", "feature"]).merge(a, on=["report_id", "feature"]).merge(b, on=["report_id", "feature"])
    for c in ["H", "C30", "C33a", "C33b"]:
        df[c] = df[c].map(enc)
    df["subset"] = df["part"].map(D.subset_of)
    rows = []
    for (sub, feat), g in pd.concat([df.assign(subset="все"), df]).groupby(["subset", "feature"], sort=False):
        cats = D.SCALE[feat]
        r = {"subset": sub, "feature": feat, "n_reports": g["report_id"].nunique()}
        for p in ["C30", "C33a", "C33b"]:
            pm = M.point_metrics(g["H"].to_numpy(int), g[p].to_numpy(int), cats)
            r[f"{p}_vs_H_raw"], r[f"{p}_vs_H_kw"] = pm["raw_agree"], pm["kappa_w"]
        r["C33a_vs_C33b_raw"] = float((g["C33a"] == g["C33b"]).mean())
        r["C30_vs_C33a_raw"] = float((g["C30"] == g["C33a"]).mean())
        r["C30_vs_C33b_raw"] = float((g["C30"] == g["C33b"]).mean())
        rows.append(r)
    T = pd.DataFrame(rows)
    DID = diff_in_diff(df)
    # прогон 1 есть для всех отчётов эталона; прогон 2 — только для 45 исходных (part1–4)
    dfa = H.merge(C, on=["report_id", "feature"]).merge(a, on=["report_id", "feature"])
    for c in ["H", "C30", "C33a"]:
        dfa[c] = dfa[c].map(enc)
    dfa["subset"] = dfa["part"].map(D.subset_of)
    if dfa["report_id"].nunique() > df["report_id"].nunique():
        extra = diff_in_diff(dfa, runs=("C33a",))
        extra["v33_run"] = "C33a, весь эталон"
        DID = pd.concat([DID, extra], ignore_index=True)
    DID.to_csv(OUT / "c_v33_did.csv", index=False, encoding="utf-8-sig")
    T.to_csv(OUT / "c_v33_two_runs.csv", index=False, encoding="utf-8-sig")

    s = ["# Два прогона C v3.3 и исходные C v3.0 против H (сгенерировано evaluation/rq1_v33_run2.py)\n",
         "Эталон H: part1–3 + part4 разметчика A. «совп.» — доля полного совпадения (Н — отдельная категория). "
         "Только агрегаты, без CI (описательная проверка).\n"]
    for sub in ["все", "part1–3", D.HELD]:
        t = T[T.subset == sub]
        s.append(f"\n## {sub}\n")
        s.append("| Признак | n | C30–H совп. | C33a–H совп. | C33b–H совп. | C30–H κw | C33a–H κw | C33b–H κw | C33a–C33b | C30–C33a | C30–C33b |")
        s.append("|" + "---|" * 11)
        for _, r in t.iterrows():
            s.append(f"| {r.feature} | {r.n_reports} | {f2(r.C30_vs_H_raw)} | {f2(r.C33a_vs_H_raw)} | {f2(r.C33b_vs_H_raw)} | "
                     f"{f2(r.C30_vs_H_kw)} | {f2(r.C33a_vs_H_kw)} | {f2(r.C33b_vs_H_kw)} | "
                     f"{f2(r.C33a_vs_C33b_raw)} | {f2(r.C30_vs_C33a_raw)} | {f2(r.C30_vs_C33b_raw)} |")
        cells = df if sub == "все" else df[df.subset == sub]
        s.append(f"\nВсе признаки, ячеек {len(cells)}: совп. с H — C30 {f2((cells.C30 == cells.H).mean())}, "
                 f"C33a {f2((cells.C33a == cells.H).mean())}, C33b {f2((cells.C33b == cells.H).mean())}; "
                 f"C33a–C33b {f2((cells.C33a == cells.C33b).mean())}; C30–C33a {f2((cells.C30 == cells.C33a).mean())}; "
                 f"C30–C33b {f2((cells.C30 == cells.C33b).mean())}.")
    (OUT / "c_v33_two_runs_ru.md").write_text("\n".join(s), encoding="utf-8")
    print("ok: results/c_v33_two_runs.csv, c_v33_two_runs_ru.md")


if __name__ == "__main__":
    main()
