"""Дополнительные проверки RQ3 по замечаниям рецензента (2026-12-09). Основные числа rq3_shap.py не меняются.

  1) парная разность R² (и MAE) между метками C и R: одни и те же разбиения на фолды для C и R,
     бутстрап по детям, общий для обеих моделей;
  2) распределение уровней зрительного контакта в когорте RQ3 «только РАС» (группы < 10 не раскрываются);
  3) сверка сравнительного балла из css_by_report.xlsx с протоколами (лист модуля, «То же обследование» = да).

    python -I evaluation/rq3_extras.py            (метки C v3.0)
    C_LABELS=v33 python -I evaluation/rq3_extras.py  (метки C v3.3 для валидационных отчётов)
Выход (агрегаты): <OUT_DIR>/rq3_extras.csv, <OUT_DIR>/rq3_extras_ru.md.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cohort as CO  # noqa: E402
import data as D  # noqa: E402
import rq3_shap as R3  # noqa: E402

OUT = D.OUT_DIR
SEED = 20261209
MIN_CELL = 10


def paired_r2(co):
    co = co.reset_index(drop=True)
    y = co.css.to_numpy(float); module = co.module.to_numpy()
    preds = {}
    for meth in ["C", "R"]:
        rng = np.random.default_rng(SEED)  # тот же поток → те же фолды и сиды бустинга для C и R
        preds[meth] = R3.oof_predictions(R3.design(meth, co), y, module, rng)
    rng = np.random.default_rng(SEED + 1)
    rows = []
    for model in ["ridge", "gbm"]:
        pc, pr = preds["C"][model], preds["R"][model]
        point = {k: R3.metrics(y, pc)[k] - R3.metrics(y, pr)[k] for k in ["R2", "MAE"]}
        bs = {"R2": [], "MAE": []}
        for _ in range(R3.N_BOOT):
            i = rng.integers(0, len(y), len(y))
            mc, mr = R3.metrics(y[i], pc[i]), R3.metrics(y[i], pr[i])
            for k in bs:
                bs[k].append(mc[k] - mr[k])
        rows.append({"check": "C − R (одни фолды)", "model": model, "n": len(y),
                     "R2_C": R3.metrics(y, pc)["R2"], "R2_R": R3.metrics(y, pr)["R2"],
                     "dR2": point["R2"], "dR2_lo": np.percentile(bs["R2"], 2.5), "dR2_hi": np.percentile(bs["R2"], 97.5),
                     "dMAE": point["MAE"], "dMAE_lo": np.percentile(bs["MAE"], 2.5),
                     "dMAE_hi": np.percentile(bs["MAE"], 97.5)})
    return pd.DataFrame(rows)


def eye_contact(co):
    X = R3.design("C", co.reset_index(drop=True))
    vc = X["eye_contact"].map(lambda v: "Н" if pd.isna(v) else str(int(v))).value_counts()
    return {lvl: (int(n) if n >= MIN_CELL else f"<{MIN_CELL}") for lvl, n in vc.items()}


def css_check():
    css = pd.read_excel(CO.CSS_FILE, dtype=object)
    css["report_id"] = css["report_id"].astype(str).str.strip()
    css = css.set_index("report_id")["comparison_score"]
    xl = pd.read_excel(D.STAGE / "protocol_scores.xlsx", sheet_name=None, dtype=object)
    n = same = 0
    for sheet, df in xl.items():
        col = "Сравнительный балл (1–10)"
        if col not in df.columns:
            continue
        for _, r in df.iterrows():
            if pd.isna(r["Код"]) or str(r.get("То же обследование", "")).strip().lower() != "да":
                continue
            rid = str(r["Код"]).strip()
            a, b = pd.to_numeric(r[col], errors="coerce"), pd.to_numeric(css.get(rid), errors="coerce")
            if pd.isna(a) or pd.isna(b):
                continue
            n += 1; same += int(a == b)
    return n, same


def main():
    co = CO.load_cohort()
    co = co[~co.is_excluded & co.module.isin(["1", "2", "3"]) & co.css.notna()]
    T = pd.concat([paired_r2(co).assign(cohort="модули 1–3, все с баллом"),
                   paired_r2(co[co.asd]).assign(cohort="только РАС")], ignore_index=True)
    T.to_csv(OUT / "rq3_extras.csv", index=False, encoding="utf-8-sig")
    ec = eye_contact(co[co.asd])
    n, same = css_check()
    f2 = lambda x: f"{x:.2f}"
    s = ["# RQ3: дополнительные проверки (сгенерировано evaluation/rq3_extras.py)\n",
         f"Метки C: {D.C_LABELS}. Повторная {R3.N_FOLD}-кратная CV × {R3.N_REPEAT} с одинаковыми фолдами для C и R; "
         f"парный бутстрап по детям ({R3.N_BOOT}), seed {SEED}. Только агрегаты.\n",
         "| Когорта | модель | n | R² C | R² R | ΔR² C−R [95% CI] | ΔMAE C−R [95% CI] |", "|---|---|---|---|---|---|---|"]
    for _, r in T.iterrows():
        s.append(f"| {r.cohort} | {r.model} | {r.n} | {f2(r.R2_C)} | {f2(r.R2_R)} | {f2(r.dR2)} [{f2(r.dR2_lo)}; "
                 f"{f2(r.dR2_hi)}] | {f2(r.dMAE)} [{f2(r.dMAE_lo)}; {f2(r.dMAE_hi)}] |")
    s.append(f"\nЗрительный контакт в когорте «только РАС» (метки C, уровни): {ec}.\n")
    s.append(f"Сверка сравнительного балла с протоколами: совпало {same} из {n}.")
    (OUT / "rq3_extras_ru.md").write_text("\n".join(s), encoding="utf-8")
    print("ok:", OUT / "rq3_extras_ru.md")


if __name__ == "__main__":
    main()
