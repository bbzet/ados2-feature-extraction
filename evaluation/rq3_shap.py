"""RQ3: какие извлечённые из текста признаки сильнее связаны со сравнительным баллом ADOS-2 (CSS).

Запуск:  python evaluation/rq3_shap.py

Схема (зафиксирована до просмотра результатов):
  - цель — сравнительный балл из css_by_report.xlsx (сверен с протоколами: 24 из 25 совпали);
  - вход — метки Claude по тексту без балла, сумм и классификации (проверено на 99 текстах из human/:
    таких слов нет), 11 признаков как в RQ2 + модуль (балл калибруется внутри модуля). Сам балл,
    классификация, возраст, пол, специалист на вход не подаются;
  - когорта: все дети модулей 1–3 с известным баллом (Toddler и модуль 4 — балла нет);
    проверка: только группа РАС; проверка: метки правил R вместо C;
  - модели с заранее заданными параметрами (без подбора): среднее по модулю (базовая),
    гребневая регрессия, градиентный бустинг (LightGBM);
  - оценка — повторная 5-кратная перекрёстная проверка (10 повторов), MAE / RMSE / R² / Спирмен,
    95% бутстрап-интервал по детям на усреднённых внепробных прогнозах;
  - SHAP (TreeExplainer) показываем, только если бустинг лучше базовой модели (CI разности MAE < 0);
    важность — среднее |SHAP|, интервал и ранги — по 200 бутстрап-переобучениям.
Выход — только агрегаты: results/rq3_*.csv, results/rq3_summary_ru.md.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cohort as CO  # noqa: E402
import data as D  # noqa: E402

warnings.filterwarnings("ignore")
import lightgbm as lgb  # noqa: E402
import shap  # noqa: E402

OUT = D.OUT_DIR
SEED = 20261207
N_REPEAT, N_FOLD, N_BOOT, N_SHAP_BOOT = 10, 5, 2000, 200
FEATS = [k for k in D.FEAT_KEYS[:12] if k != "friendships"]
RU = {k: ru for k, ru, _ in D.FEATURES}
RU.update({"module_2": "Модуль 2 (против 1)", "module_3": "Модуль 3 (против 1)"})
GBM_PARAMS = dict(n_estimators=200, learning_rate=0.05, num_leaves=7, min_child_samples=20, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1)


def design(method, cohort):
    long = D.load_method(method)
    w = long.pivot(index="report_id", columns="feature", values=method).reindex(cohort.report_id)[FEATS]
    X = w.apply(lambda c: c.map(lambda v: np.nan if v == D.U else float(v))).reset_index(drop=True)
    for m in ["2", "3"]:
        X[f"module_{m}"] = (cohort.module.to_numpy() == m).astype(float)
    return X


def ridge_matrix(Xtr, Xte):
    """Для гребневой регрессии: пропуск → медиана обучающей части + индикатор пропуска; стандартизация."""
    med = Xtr.median()
    def prep(X):
        Z = X.fillna(med)
        for c in X.columns:
            if Xtr[c].isna().any():
                Z[c + "_unk"] = X[c].isna().astype(float)
        return Z
    Ztr, Zte = prep(Xtr), prep(Xte)
    mu, sd = Ztr.mean(), Ztr.std().replace(0, 1)
    return (Ztr - mu) / sd, (Zte - mu) / sd


def oof_predictions(X, y, module, rng):
    preds = {m: np.zeros((N_REPEAT, len(y))) for m in ["base", "ridge", "gbm"]}
    for r in range(N_REPEAT):
        kf = KFold(N_FOLD, shuffle=True, random_state=int(rng.integers(1e9)))
        for tr, te in kf.split(X):
            Xtr, Xte, ytr = X.iloc[tr], X.iloc[te], y[tr]
            means = pd.Series(ytr).groupby(module[tr]).mean()
            preds["base"][r, te] = [means.get(m, ytr.mean()) for m in module[te]]
            Ztr, Zte = ridge_matrix(Xtr, Xte)
            preds["ridge"][r, te] = Ridge(alpha=1.0).fit(Ztr, ytr).predict(Zte)
            g = lgb.LGBMRegressor(random_state=int(rng.integers(1e9)), **GBM_PARAMS).fit(Xtr, ytr)
            preds["gbm"][r, te] = g.predict(Xte)
    return {m: p.mean(0) for m, p in preds.items()}


def metrics(y, p):
    e = y - p
    return {"MAE": np.abs(e).mean(), "RMSE": np.sqrt((e ** 2).mean()),
            "R2": 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum(), "Spearman": spearmanr(y, p).correlation}


def boot_ci(y, preds, rng):
    n = len(y); out = {}
    res = {m: {k: [] for k in ["MAE", "RMSE", "R2", "Spearman"]} for m in preds}
    dif = {m: [] for m in preds if m != "base"}
    for _ in range(N_BOOT):
        i = rng.integers(0, n, n)
        mb = {m: metrics(y[i], p[i]) for m, p in preds.items()}
        for m in preds:
            for k, v in mb[m].items():
                res[m][k].append(v)
        for m in dif:
            dif[m].append(mb[m]["MAE"] - mb["base"]["MAE"])
    for m in preds:
        out[m] = {k: (np.percentile(v, 2.5), np.percentile(v, 97.5)) for k, v in res[m].items()}
    out["dMAE"] = {m: (np.mean(v), np.percentile(v, 2.5), np.percentile(v, 97.5)) for m, v in dif.items()}
    return out


def shap_importance(X, y, rng):
    g = lgb.LGBMRegressor(random_state=SEED, **GBM_PARAMS).fit(X, y)
    sv = shap.TreeExplainer(g).shap_values(X)
    imp = np.abs(sv).mean(0)
    # направление: корреляция значения признака с его SHAP (по известным значениям)
    direction = []
    for j, c in enumerate(X.columns):
        ok = X[c].notna().to_numpy()
        direction.append(spearmanr(X[c][ok], sv[ok, j]).correlation if X[c][ok].nunique() > 1 else np.nan)
    boots = np.zeros((N_SHAP_BOOT, X.shape[1]))
    for b in range(N_SHAP_BOOT):
        i = rng.integers(0, len(y), len(y))
        gb = lgb.LGBMRegressor(random_state=int(rng.integers(1e9)), **GBM_PARAMS).fit(X.iloc[i], y[i])
        boots[b] = np.abs(shap.TreeExplainer(gb).shap_values(X)).mean(0)
    ranks = (-boots).argsort(1).argsort(1) + 1
    # boot_median — центр того же распределения, по которому строится интервал [lo; hi]
    # (точечная оценка mean_abs_shap — одна модель на полных данных и может не попадать в интервал)
    return pd.DataFrame({"feature": X.columns, "mean_abs_shap": imp, "boot_median": np.median(boots, 0),
                         "lo": np.percentile(boots, 2.5, 0), "hi": np.percentile(boots, 97.5, 0),
                         "rank_median": np.median(ranks, 0), "rank_lo": np.percentile(ranks, 2.5, 0),
                         "rank_hi": np.percentile(ranks, 97.5, 0), "direction_rho": direction}
                        ).sort_values("mean_abs_shap", ascending=False)


def run(name, cohort, method, rng, with_shap):
    cohort = cohort.reset_index(drop=True)
    X = design(method, cohort); y = cohort.css.to_numpy(float); module = cohort.module.to_numpy()
    preds = oof_predictions(X, y, module, rng)
    ci = boot_ci(y, preds, rng)
    perf = []
    for m in preds:
        row = {"analysis": name, "model": m, "n": len(y), **metrics(y, preds[m])}
        for k in ["MAE", "RMSE", "R2", "Spearman"]:
            row[f"{k}_lo"], row[f"{k}_hi"] = ci[m][k]
        if m in ci["dMAE"]:
            row["dMAE_vs_base"], row["dMAE_lo"], row["dMAE_hi"] = ci["dMAE"][m]
        perf.append(row)
    perf = pd.DataFrame(perf)
    gate = perf.loc[perf.model == "gbm", "dMAE_hi"].iloc[0] < 0
    shp = None
    if with_shap and gate:
        shp = shap_importance(X, y, rng); shp.insert(0, "analysis", name)
    return perf, shp, gate, {"css_distribution": cohort.css.value_counts().sort_index().to_dict(),
                             "modules": cohort.module.value_counts().to_dict()}


def main():
    rng = np.random.default_rng(SEED)
    co = CO.load_cohort()
    co = co[~co.is_excluded & co.module.isin(["1", "2", "3"]) & co.css.notna()]
    analyses = [
        ("Основной: модули 1–3, все с баллом, метки C", co, "C", True),
        ("Проверка: только группа РАС, метки C", co[co.asd], "C", True),
        ("Проверка: метки правил R", co, "R", True),
    ]
    P, S, info = [], [], {}
    for name, c, meth, ws in analyses:
        print(f"{name}: n={len(c)}", flush=True)
        perf, shp, gate, inf = run(name, c, meth, rng, ws)
        P.append(perf); info[name] = {**inf, "shap_gate_passed": bool(gate)}
        if shp is not None:
            S.append(shp)
    P = pd.concat(P, ignore_index=True); S = pd.concat(S, ignore_index=True) if S else pd.DataFrame()
    P.to_csv(OUT / "rq3_performance.csv", index=False, encoding="utf-8-sig")
    S.to_csv(OUT / "rq3_shap_importance.csv", index=False, encoding="utf-8-sig")
    write_summary(P, S, info)
    print("ok: results/rq3_*.csv, rq3_summary_ru.md")


def f2(x):
    return "—" if pd.isna(x) else f"{x:.2f}"


def write_summary(P, S, info):
    names = {"base": "Базовая (среднее по модулю)", "ridge": "Гребневая регрессия", "gbm": "Градиентный бустинг"}
    s = ["# RQ3: связь признаков со сравнительным баллом (сгенерировано evaluation/rq3_shap.py)\n",
         f"Повторная {N_FOLD}-кратная перекрёстная проверка × {N_REPEAT}; 95% бутстрап-интервалы по детям "
         f"({N_BOOT}); SHAP — по {N_SHAP_BOOT} бутстрап-переобучениям; seed {SEED}. "
         "SHAP показывается, только если бустинг точнее базовой модели (CI разности MAE целиком < 0). "
         "Оговорка: признаки по смыслу соответствуют пунктам ADOS-2, из которых складывается балл, поэтому "
         "результат показывает, насколько признаки из текста воспроизводят балл специалиста, а не независимые "
         "предикторы тяжести.\n"]
    for a, inf in info.items():
        s.append(f"\n## {a}\n")
        s.append(f"Модули: {inf['modules']}; распределение балла: {inf['css_distribution']}; "
                 f"SHAP-порог пройден: {'да' if inf['shap_gate_passed'] else 'нет'}.\n")
        s.append("| Модель | n | MAE | RMSE | R² | Спирмен | ΔMAE против базовой |")
        s.append("|---|---|---|---|---|---|---|")
        for _, r in P[P.analysis == a].iterrows():
            d = "—" if pd.isna(r.get("dMAE_vs_base")) else f"{f2(r.dMAE_vs_base)} [{f2(r.dMAE_lo)}; {f2(r.dMAE_hi)}]"
            s.append(f"| {names[r.model]} | {r.n} | {f2(r.MAE)} [{f2(r.MAE_lo)}; {f2(r.MAE_hi)}] | "
                     f"{f2(r.RMSE)} | {f2(r.R2)} [{f2(r.R2_lo)}; {f2(r.R2_hi)}] | "
                     f"{f2(r.Spearman)} [{f2(r.Spearman_lo)}; {f2(r.Spearman_hi)}] | {d} |")
        if len(S) and (S.analysis == a).any():
            s.append("\n| Признак | среднее \\|SHAP\\| [95% CI] | ранг (медиана, 95% CI) | направление ρ |")
            s.append("|---|---|---|---|")
            for _, r in S[S.analysis == a].iterrows():
                s.append(f"| {RU[r.feature]} | {f2(r.mean_abs_shap)} [{f2(r.lo)}; {f2(r.hi)}] | "
                         f"{r.rank_median:.0f} [{r.rank_lo:.0f}; {r.rank_hi:.0f}] | {f2(r.direction_rho)} |")
            s.append("\nНаправление ρ > 0: чем выше уровень трудности, тем выше вклад в балл.")
    (OUT / "rq3_summary_ru.md").write_text("\n".join(s), encoding="utf-8")


if __name__ == "__main__":
    main()
