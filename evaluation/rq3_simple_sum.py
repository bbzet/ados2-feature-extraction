"""RQ3: простая сумма признаков как точка отсчёта (по отзыву куратора, 2026-12-15).

Вопрос: дают ли модели (ridge, бустинг) больше, чем невзвешенная сумма уровней признаков,
выровненных с пунктами алгоритмов ADOS-2 (Suppl. S11)?
  - sum8: сумма уровней 8 выровненных признаков (зрительный контакт, указательный жест, показывание,
    инициирование и реакция на СВ, стереотипии, повторяющиеся интересы, сенсорные интересы);
  - sum11: сумма всех 11 входов RQ3;
  - sum7_noJAinit: sum8 без инициирования СВ (раунд 7 ARS: определение v3.1 шире пункта B10).
Неизвестно → медиана обучающей части фолда. Модель: линейная регрессия CSS ~ сумма + индикаторы модуля,
вне фолда; те же фолды (тот же поток ГСЧ), что у ridge/бустинга в rq3_extras.paired_r2.
Парный бутстрап по детям (2000) для разности R² модели и суммы. Только агрегаты.

    C_LABELS=api python -I -X utf8 evaluation/rq3_simple_sum.py
Выход: <OUT_DIR>/rq3_simple_sum.csv, <OUT_DIR>/rq3_simple_sum_ru.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cohort as CO  # noqa: E402
import data as D  # noqa: E402
import rq3_shap as R3  # noqa: E402

OUT = D.OUT_DIR
SEED = 20261209  # как в rq3_extras: те же фолды
ALIGNED = ["eye_contact", "pointing", "showing", "ja_initiation", "ja_response",
           "movements_mannerisms", "interests", "sensory"]
SUMS = {"sum8": ALIGNED, "sum11": R3.FEATS,
        # round 7 (ARS): initiation of JA (v3.1) is broader than item B10 -> sensitivity without it
        "sum7_noJAinit": [f for f in ALIGNED if f != "ja_initiation"]}


def oof_sum(X, y, module, feats, rng):
    p = np.zeros((R3.N_REPEAT, len(y)))
    for r in range(R3.N_REPEAT):
        kf = KFold(R3.N_FOLD, shuffle=True, random_state=int(rng.integers(1e9)))
        for tr, te in kf.split(X):
            med = X.iloc[tr][feats].median()
            def z(idx):
                s = X.iloc[idx][feats].fillna(med).sum(1).to_numpy()
                return np.column_stack([s, X.iloc[idx][["module_2", "module_3"]].to_numpy()])
            p[r, te] = LinearRegression().fit(z(tr), y[tr]).predict(z(te))
            rng.integers(1e9)  # тот же расход ГСЧ, что у бустинга в oof_predictions → те же фолды
    return p.mean(0)


def run(name, co):
    co = co.reset_index(drop=True)
    y = co.css.to_numpy(float); module = co.module.to_numpy()
    X = R3.design("C", co)
    preds = R3.oof_predictions(X, y, module, np.random.default_rng(SEED))
    for k, f in SUMS.items():
        preds[k] = oof_sum(X, y, module, f, np.random.default_rng(SEED))
    rng = np.random.default_rng(SEED + 2)
    boots = {m: [] for m in preds}
    for _ in range(R3.N_BOOT):
        i = rng.integers(0, len(y), len(y))
        for m, p in preds.items():
            boots[m].append(R3.metrics(y[i], p[i])["R2"])
    boots = {m: np.array(v) for m, v in boots.items()}
    rows = []
    for m, p in preds.items():
        met = R3.metrics(y, p)
        rows.append({"analysis": name, "model": m, "n": len(y), "MAE": met["MAE"], "R2": met["R2"],
                     "R2_lo": np.percentile(boots[m], 2.5), "R2_hi": np.percentile(boots[m], 97.5)})
    for m in ["ridge", "gbm"]:
        for s in SUMS:
            d = boots[m] - boots[s]
            rows.append({"analysis": name, "model": f"{m} − {s}", "n": len(y),
                         "R2": R3.metrics(y, preds[m])["R2"] - R3.metrics(y, preds[s])["R2"],
                         "R2_lo": np.percentile(d, 2.5), "R2_hi": np.percentile(d, 97.5)})
    return pd.DataFrame(rows)


def main():
    co = CO.load_cohort()
    co = co[~co.is_excluded & co.module.isin(["1", "2", "3"]) & co.css.notna()]
    T = pd.concat([run("модули 1–3, все с баллом", co), run("только РАС", co[co.asd])], ignore_index=True)
    T.to_csv(OUT / "rq3_simple_sum.csv", index=False, encoding="utf-8-sig")
    s = ["# RQ3: простая сумма признаков против моделей (evaluation/rq3_simple_sum.py)\n",
         f"Метки C: {D.C_LABELS}. Вне фолда, 5-кратная CV × 10, те же фолды; бутстрап по детям ({R3.N_BOOT}). "
         "sum8 — 8 признаков, выровненных с пунктами алгоритмов (S11); sum11 — все 11 входов; "
         "Неизвестно → медиана обучающей части; + индикаторы модуля. Только агрегаты.\n",
         "| Когорта | Модель | n | MAE | R² [95% CI] |", "|---|---|---|---|---|"]
    for _, r in T.iterrows():
        mae = "—" if pd.isna(r.get("MAE")) else f"{r.MAE:.2f}"
        s.append(f"| {r.analysis} | {r.model} | {r.n} | {mae} | {r.R2:.2f} [{r.R2_lo:.2f}, {r.R2_hi:.2f}] |")
    (OUT / "rq3_simple_sum_ru.md").write_text("\n".join(s) + "\n", encoding="utf-8")
    print("\n".join(s))


if __name__ == "__main__":
    main()
