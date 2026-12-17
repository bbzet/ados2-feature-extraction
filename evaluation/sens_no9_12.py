"""Чувствительность RQ2/RQ3 к признакам 9–12 (по отзыву Paperpal, 2026-12-16; post hoc).

Признаки 9–12 (стереотипии, повторяющиеся интересы, сенсорные интересы, тревожность) кодируют
неописанное поведение как 0, смешивая «типично» и «не описано». Проверяем, меняются ли выводы RQ2/RQ3,
если эти признаки исключить. Также доля нулей по 9–12 (верхняя граница доли «не описано»).
  - RQ2: та же процедура (rq2_clusters.analyse), когорта модули 1–2, РАС; признаки 1–8 без дружбы (7);
    сравнение с основным набором (11 признаков) по силуэту, нулевой модели, Жаккару и ARI.
  - RQ3: те же ridge/бустинг вне фолда (rq3_shap), CSS модулей 1–3, входы 1–8 без дружбы;
    сумма 5 выровненных признаков из 1–8; R² с бутстрапом по детям (2000).
Только агрегаты.   C_LABELS=api python -I -X utf8 evaluation/sens_no9_12.py
Выход: <OUT_DIR>/sens_no9_12.csv, sens_no9_12_ru.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cohort as CO  # noqa: E402
import data as D  # noqa: E402
import rq2_clusters as R2  # noqa: E402
import rq3_shap as R3  # noqa: E402
import rq3_simple_sum as RS  # noqa: E402

OUT = D.OUT_DIR
F912 = ["movements_mannerisms", "interests", "sensory", "anxiety"]
FEATS_18 = [f for f in R2.FEATS_MAIN if f not in F912]


def rq2(co):
    asd12 = co[co.module.isin(["1", "2"]) & co.asd].reset_index(drop=True)
    rows = []
    for name, feats in [("11 признаков (основной)", R2.FEATS_MAIN), ("без 9–12 (7 признаков)", FEATS_18)]:
        rng = np.random.default_rng(R2.SEED)  # как основной анализ (первая когорта)
        ks, pr, asc, kb = R2.analyse(name, asd12, rng, feats)
        ch = ks[ks.chosen].iloc[0]
        rows.append({"part": "RQ2", "analysis": name, "n": len(asd12), "k": kb,
                     "silhouette": ch.silhouette, "null_p95": ch.null_sil_p95, "p_vs_null": ch.p_vs_null,
                     "jaccard_min": pr.jaccard.min(), "jaccard_max": pr.jaccard.max(),
                     "assoc": "; ".join(f"{r.variable}: {r.stat:.2f}" + ("" if pd.isna(r.p) else f" (p={r.p:.3f})")
                                        for r in asc.itertuples())})
    ids = asd12.report_id.tolist()
    a = [R2.LABELS["11 признаков (основной)"][i] for i in ids]; b = [R2.LABELS["без 9–12 (7 признаков)"][i] for i in ids]
    rows.append({"part": "RQ2", "analysis": "ARI: без 9–12 vs основной", "n": len(ids), "silhouette": adjusted_rand_score(a, b)})
    return rows


def rq3(co):
    co = co[co.module.isin(["1", "2", "3"]) & co.css.notna()].reset_index(drop=True)
    y = co.css.to_numpy(float); module = co.module.to_numpy()
    out = {}
    for name, feats in [("11 признаков", R3.FEATS), ("без 9–12", FEATS_18)]:
        old = R3.FEATS; R3.FEATS = feats
        X = R3.design("C", co); R3.FEATS = old
        p = R3.oof_predictions(X, y, module, np.random.default_rng(RS.SEED))
        out[name + ": ridge"] = p["ridge"]; out[name + ": gbm"] = p["gbm"]
        if name == "без 9–12":
            al = [f for f in RS.ALIGNED if f not in F912]
            out["без 9–12: сумма 5 выровненных"] = RS.oof_sum(X, y, module, al, np.random.default_rng(RS.SEED))
    rng = np.random.default_rng(RS.SEED + 2); B = {m: [] for m in out}
    for _ in range(R3.N_BOOT):
        i = rng.integers(0, len(y), len(y))
        for m, p in out.items():
            B[m].append(R3.metrics(y[i], p[i])["R2"])
    rows = []
    for m, p in out.items():
        b = np.array(B[m])
        rows.append({"part": "RQ3", "analysis": m, "n": len(y), "R2": R3.metrics(y, p)["R2"],
                     "R2_lo": np.percentile(b, 2.5), "R2_hi": np.percentile(b, 97.5)})
    for m in ["ridge", "gbm"]:
        d = np.array(B[f"11 признаков: {m}"]) - np.array(B[f"без 9–12: {m}"])
        rows.append({"part": "RQ3", "analysis": f"{m}: 11 − без 9–12", "n": len(y),
                     "R2": R3.metrics(y, out[f"11 признаков: {m}"])["R2"] - R3.metrics(y, out[f"без 9–12: {m}"])["R2"],
                     "R2_lo": np.percentile(d, 2.5), "R2_hi": np.percentile(d, 97.5)})
    return rows


def zeros(co):
    long = D.load_method("C"); long = long[long.report_id.isin(co.report_id) & long.feature.isin(F912)]
    return [{"part": "zeros", "analysis": f, "n": int((long.feature == f).sum()),
             "R2": float((long[long.feature == f]["C"].astype(str) == "0").mean())} for f in F912]


def main():
    co = CO.load_cohort(); co = co[~co.is_excluded]
    T = pd.DataFrame(zeros(co) + rq2(co) + rq3(co))
    T.to_csv(OUT / "sens_no9_12.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 120):
        print(T.to_string())
    (OUT / "sens_no9_12_ru.md").write_text("# Чувствительность RQ2/RQ3 без признаков 9–12 (post hoc)\n\n"
                                           + T.to_markdown(index=False, floatfmt=".3f") + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
