"""Проверки устойчивости по рецензии круга 13 (только агрегаты).

1. DiD «C v3.0 против C v3.3 (прогон 1)»: эталон A или B на отложенных партиях; все 15 признаков или только 1–12
   (метки «v3.0» признаков 13–15 получены позже, по v3.2–3.3).
2. Партия 4 против партии 5: согласие C v3.3 (прогон 1) с экспертом. Эталон партии 5 создан после меток C,
   поэтому утечки эталона там быть не может.
3. Проверка утечки по тем же текстам, что получил метод C (файл батчей), если путь передан аргументом.

    H_SET=75 python -I -X utf8 evaluation/robustness_r13.py [validation99.xlsx]
Выход: results/h75/robustness_r13.csv, results/h75/leakage_check_C_input.csv
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import metrics as M  # noqa: E402
from run_eval import enc  # noqa: E402
from rq1_v33_run2 import load, diff_in_diff  # noqa: E402

assert D.H_SET == "75" and D.C_LABELS == "v30"
OUT = D.ROOT / "results" / "h75"
F12 = [f for f, _, _ in D.FEATURES[:12]]


def frame(variant):
    C = D.load_method("C").rename(columns={"C": "C30"})
    a = load("claude_labels_val_v33.xlsx", "C33a")
    H = D.human_reference(variant)
    H = H[H["H"].notna()]
    df = H.merge(C, on=["report_id", "feature"]).merge(a, on=["report_id", "feature"])
    for c in ["H", "C30", "C33a"]:
        df[c] = df[c].map(enc)
    df["subset"] = df["part"].map(D.subset_of)
    return df


def batch_compare(df, col="C33a", n_boot=M.N_BOOT, seed=M.SEED):
    """Доля полного совпадения метода col с H: партия 4 против партии 5, кластерный бутстрап по отчётам."""
    rng = np.random.default_rng(seed)
    g = {b: [x for _, x in df[df["part"].astype(str).str.startswith(b)].groupby("report_id")] for b in ["part4", "part5"]}
    agree = lambda gs: float((pd.concat(gs)[col] == pd.concat(gs).H).mean())
    p4, p5 = agree(g["part4"]), agree(g["part5"])
    bs = []
    for _ in range(n_boot):
        s4 = [g["part4"][i] for i in rng.integers(0, len(g["part4"]), len(g["part4"]))]
        s5 = [g["part5"][i] for i in rng.integers(0, len(g["part5"]), len(g["part5"]))]
        bs.append(agree(s4) - agree(s5))
    kw = {}
    for b in ["part4", "part5"]:
        d = df[df["part"].astype(str).str.startswith(b)]
        vals = [M.point_metrics(x["H"].to_numpy(int), x[col].to_numpy(int), D.SCALE[f])["kappa_w"]
                for f, x in d.groupby("feature")]
        kw[b] = float(np.nanmedian(vals))
    return {"part4_reports": len(g["part4"]), "part5_reports": len(g["part5"]),
            "part4_agree": p4, "part5_agree": p5, "diff_4_minus_5": p4 - p5,
            "diff_lo": np.percentile(bs, 2.5), "diff_hi": np.percentile(bs, 97.5),
            "part4_median_kw": kw["part4"], "part5_median_kw": kw["part5"]}


def main():
    rows = []
    for variant in ["A", "B"]:
        df = frame(variant)
        for fs, name in [(None, "1–15"), (F12, "1–12")]:
            d = df if fs is None else df[df.feature.isin(fs)]
            r = diff_in_diff(d, runs=("C33a",)).iloc[0].to_dict()
            rows.append({"check": "DiD v3.0−v3.3 (run 1)", "reference_heldout": variant, "features": name, **r})
        b = batch_compare(df)
        rows.append({"check": "batch 4 vs batch 5 (C v3.3 run 1)", "reference_heldout": variant, "features": "1–15", **b})
        b = batch_compare(df, col="C30")  # контроль: v3.0 размечены 1–3.12 в чате, без доступа к файлам
        rows.append({"check": "batch 4 vs batch 5 (C v3.0, chat, control)", "reference_heldout": variant, "features": "1–15", **b})
    # согласие экспертов A и B между собой по партиям (все признаки, полное совпадение)
    A, B = D.human_reference("A"), D.human_reference("B")
    AB = A.merge(B, on=["report_id", "feature"], suffixes=("_A", "_B"))
    AB = AB[AB["part_A"].astype(str).str.startswith(("part4", "part5"))]
    AB = AB[AB["H_A"].notna() & AB["H_B"].notna()]
    for b_ in ["part4", "part5"]:
        x = AB[AB["part_A"].astype(str).str.startswith(b_)]
        rows.append({"check": f"experts A vs B, {b_}", "features": "1–15",
                     f"{b_}_agree": float((x["H_A"].map(enc) == x["H_B"].map(enc)).mean()),
                     f"{b_}_reports": x["report_id"].nunique()})
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "robustness_r13.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(T.round(3).to_string(index=False))

    if len(sys.argv) > 1:  # утечка по тем же текстам, что получил C
        import leakage_check as L
        x = pd.read_excel(sys.argv[1], sheet_name="Тексты", dtype=object)
        txt = x[L.SECTIONS].fillna("").astype(str).agg(" \n ".join, axis=1)
        print("\nУтечка по файлу батчей C, отчётов:", len(txt))
        hits, lk = {}, []
        for name, (pat, case) in L.PATTERNS.items():
            hits[name] = txt.str.contains(pat, flags=0 if case else re.I, regex=True)
            lk.append({"термин": name, "validation (файл C)": L.mask(int(hits[name].sum()))})
        for uname, parts in L.UNION.items():
            h = hits[parts[0]]
            for p in parts[1:]:
                h = h | hits[p]
            lk.append({"термин": uname, "validation (файл C)": L.mask(int(h.sum()))})
        LK = pd.DataFrame([{"термин": "N отчётов", "validation (файл C)": str(len(txt))}] + lk)
        LK.to_csv(OUT / "leakage_check_C_input.csv", index=False, encoding="utf-8-sig")
        print(LK.to_string(index=False))


if __name__ == "__main__":
    main()
