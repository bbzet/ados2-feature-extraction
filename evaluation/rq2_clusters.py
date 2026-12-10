"""RQ2: поведенческие профили детей с классификацией ADOS-2 «Аутизм» / «Спектр аутизма».

Запуск:  python evaluation/rq2_clusters.py   (после evaluation/cohort.py не обязательно — когорта строится здесь)

Схема (зафиксирована до просмотра результатов кластеризации):
  - признаки — метки Claude (лучший метод по RQ1), признаки 1–12 без «дружбы» (не оценена в RQ1);
    признаки 13–15 проверены только на 15 заключениях и в кластеризацию не входят;
  - основная когорта: модули 1–2, группа РАС. Модули 3–4 исключены: в их протоколе нет заданий
    на имя, указательный жест, показывание и совместное внимание; детей мало (30);
  - дополнительная когорта: Toddler с обеспокоенностью «умеренный» и выше;
  - расстояние Гауэра для порядковых признаков, «Неизвестно» — пропуск (пара не учитывается);
  - PAM (k-medoids), k = 2..6, k выбирается по среднему силуэту;
  - «отдельность»: силуэт сравнивается с нулевым распределением (признаки перемешаны независимо);
  - устойчивость: бутстрап-Жаккар по кластерам (Hennig 2007; >0.75 устойчив, 0.6–0.75 — шаблон, <0.6 — нет);
  - проверки на артефакты: связь кластеров со специалистом, модулем, полом, возрастом;
    совпадение с кластеризацией по меткам правил R (ARI).
Выход — только агрегаты: results/rq2_*.csv, results/rq2_summary_ru.md.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, kruskal
from sklearn.metrics import adjusted_rand_score, silhouette_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cohort as CO  # noqa: E402
import data as D  # noqa: E402

OUT = D.OUT_DIR
SEED = 20261207
K_RANGE = range(2, 7)
N_INIT = 20
N_BOOT = 200
N_NULL = 100
N_NULL_KSEL = 200  # дополнительная проверка (extra_checks)
MIN_CELL = 10  # группы меньше — в сводке не раскрываются
FEATS_MAIN = [k for k in D.FEAT_KEYS[:12] if k != "friendships"]
# проверка чувствительности (добавлена после основного анализа, по вопросу автора):
# + признаки 13–15; в RQ1 они проверены только на 15 заключениях
FEATS_PLUS = FEATS_MAIN + ["intonation", "gestures", "shared_enjoyment"]
FEATS = FEATS_MAIN  # текущий набор; меняется в analyse()
LABELS = {}  # когорта -> {report_id: кластер}; только в памяти, на диск не пишется
RU = {k: ru for k, ru, _ in D.FEATURES}


# ---------- данные ----------
def method_matrix(method, ids):
    long = D.load_method(method)
    w = long.pivot(index="report_id", columns="feature", values=method).reindex(ids)[FEATS]
    return w.apply(lambda c: c.map(lambda v: np.nan if v == D.U else float(v)))


def gower(X):
    """X: n×p, NaN = «Неизвестно». Порядковые признаки нормированы на размах шкалы."""
    rng_ = np.array([max(D.SCALE[f]) - min(D.SCALE[f]) for f in FEATS], float)
    Z = X / rng_
    n = len(Z)
    num = np.zeros((n, n)); den = np.zeros((n, n))
    for j in range(Z.shape[1]):
        z = Z[:, j]; ok = ~np.isnan(z)
        d = np.abs(np.subtract.outer(np.nan_to_num(z), np.nan_to_num(z)))
        m = np.outer(ok, ok)
        num += d * m; den += m
    with np.errstate(invalid="ignore", divide="ignore"):
        Dm = np.where(den > 0, num / den, 1.0)
    np.fill_diagonal(Dm, 0.0)
    return Dm


def pam(Dm, k, rng, n_init=N_INIT, max_iter=100):
    n = len(Dm)
    best = (np.inf, None, None)
    for _ in range(n_init):
        # k-medoids++ инициализация
        med = [rng.integers(n)]
        for _ in range(k - 1):
            d = Dm[:, med].min(1) ** 2
            med.append(rng.choice(n, p=d / d.sum()) if d.sum() > 0 else rng.integers(n))
        med = np.array(med)
        for _ in range(max_iter):
            lab = Dm[:, med].argmin(1)
            new = med.copy()
            for c in range(k):
                idx = np.flatnonzero(lab == c)
                if len(idx):
                    new[c] = idx[Dm[np.ix_(idx, idx)].sum(1).argmin()]
            if (new == med).all():
                break
            med = new
        lab = Dm[:, med].argmin(1)
        cost = Dm[np.arange(n), med[lab]].sum()
        if cost < best[0] and len(np.unique(lab)) == k:
            best = (cost, lab, med)
    return best[1], best[2]


def sil(Dm, lab):
    return silhouette_score(Dm, lab, metric="precomputed") if len(np.unique(lab)) > 1 else np.nan


def null_silhouettes(X, k, rng):
    out = []
    for _ in range(N_NULL):
        Xp = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
        Dp = gower(Xp)
        lab, _ = pam(Dp, k, rng, n_init=5)
        out.append(sil(Dp, lab))
    return np.array(out)


def bootstrap_jaccard(Dm, lab, k, rng):
    n = len(Dm)
    jac = np.zeros((N_BOOT, k))
    for b in range(N_BOOT):
        s = rng.integers(0, n, n)
        u = np.unique(s)
        lb, _ = pam(Dm[np.ix_(s, s)], k, rng, n_init=5)
        # метка бутстрап-кластера для каждого уникального объекта (берём первое вхождение)
        first = {v: i for i, v in reversed(list(enumerate(s)))}
        bl = np.array([lb[first[v]] for v in u])
        ol = lab[u]
        for c in range(k):
            A = set(u[ol == c])
            if not A:
                jac[b, c] = np.nan; continue
            jac[b, c] = max(len(A & set(u[bl == c2])) / len(A | set(u[bl == c2])) for c2 in range(k))
    return np.nanmean(jac, 0)


def cramers_v(a, b):
    t = pd.crosstab(a, b)
    if t.shape[0] < 2 or t.shape[1] < 2:
        return np.nan, np.nan
    chi2, _, _, _ = chi2_contingency(t, correction=False)
    v = np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1)))
    return v, t


def perm_p_cramers(a, b, rng, n=2000):
    v0, _ = cramers_v(a, b)
    a = np.asarray(a); cnt = 0
    for _ in range(n):
        v, _ = cramers_v(rng.permutation(a), b)
        cnt += v >= v0 - 1e-12
    return v0, (cnt + 1) / (n + 1)


# ---------- анализ одной когорты ----------
def analyse(name, cohort, rng, feats):
    global FEATS
    FEATS = feats
    ids = cohort["report_id"].tolist()
    Xdf = method_matrix("C", ids)
    X = Xdf.to_numpy(float)
    Dm = gower(X)
    ksel = []
    labs = {}
    for k in K_RANGE:
        lab, med = pam(Dm, k, rng)
        labs[k] = lab
        ksel.append({"cohort": name, "k": k, "silhouette": sil(Dm, lab),
                     "min_cluster": int(np.bincount(lab).min())})
    ksel = pd.DataFrame(ksel)
    k_best = int(ksel.loc[ksel.silhouette.idxmax(), "k"])
    lab = labs[k_best]
    nul = null_silhouettes(X, k_best, rng)
    ksel["chosen"] = ksel.k == k_best
    ksel.loc[ksel.chosen, "null_sil_mean"] = nul.mean()
    ksel.loc[ksel.chosen, "null_sil_p95"] = np.percentile(nul, 95)
    ksel.loc[ksel.chosen, "p_vs_null"] = (np.sum(nul >= ksel.loc[ksel.chosen, "silhouette"].iloc[0]) + 1) / (N_NULL + 1)
    jac = bootstrap_jaccard(Dm, lab, k_best, rng)

    # упорядочим кластеры по средней выраженности трудностей (для читаемости)
    sev = [np.nanmean(X[lab == c] / [max(D.SCALE[f]) for f in FEATS]) for c in range(k_best)]
    order = np.argsort(sev); remap = {old: new + 1 for new, old in enumerate(order)}
    lab1 = np.array([remap[c] for c in lab]); jac = jac[order]

    prof = []
    for c in range(1, k_best + 1):
        m = lab1 == c
        row = {"cohort": name, "cluster": c, "n": int(m.sum()), "jaccard": jac[c - 1]}
        for j, f in enumerate(FEATS):
            col = X[m, j]; kn = col[~np.isnan(col)]
            row[f"{f}_mean"] = kn.mean() if len(kn) else np.nan
            row[f"{f}_pct_difficulty"] = (kn > 0).mean() if len(kn) else np.nan
            row[f"{f}_pct_unknown"] = np.isnan(col).mean()
        prof.append(row)
    prof = pd.DataFrame(prof)

    # проверки на артефакты
    co = cohort.assign(cluster=lab1)
    assoc = []
    for var in ["specialist", "module", "sex"]:
        sub = co[co[var].astype(str) != "Unknown"]
        if sub[var].nunique() < 2:
            continue
        v, p = perm_p_cramers(sub["cluster"].to_numpy(), sub[var].astype(str).to_numpy(), rng)
        assoc.append({"cohort": name, "variable": var, "test": "Cramér's V (перестановочный p)", "stat": v, "p": p,
                      "n": len(sub)})
    for var in ["age_months", "css"]:
        vals = pd.to_numeric(co[var], errors="coerce")
        groups = [vals[(co.cluster == c) & vals.notna()] for c in range(1, k_best + 1)]
        if all(len(g) >= 2 for g in groups):
            h, p = kruskal(*groups)
            assoc.append({"cohort": name, "variable": var, "test": "Kruskal–Wallis H", "stat": h, "p": p,
                          "n": int(vals.notna().sum()),
                          "medians_by_cluster": "; ".join(f"{c}:{g.median():.1f}" for c, g in enumerate(groups, 1))})
    # кластеризация по меткам правил R
    XR = method_matrix("R", ids).to_numpy(float)
    labR, _ = pam(gower(XR), k_best, rng)
    assoc.append({"cohort": name, "variable": "кластеры по R", "test": "ARI с кластерами по C",
                  "stat": adjusted_rand_score(lab1, labR), "p": np.nan, "n": len(ids)})
    LABELS[name] = dict(zip(ids, lab1))
    XS[name] = (X, feats, cohort.assign(cluster=lab1), float(ksel.loc[ksel.chosen, "silhouette"].iloc[0]))
    return ksel, prof, pd.DataFrame(assoc), k_best


XS = {}  # когорта -> (X, признаки, когорта с кластерами, наблюдаемый силуэт); только в памяти


def extra_checks():
    """Дополнительные проверки по замечаниям рецензента (2026-12-09). Отдельный генератор случайных чисел,
    запускаются после основного анализа — основные числа не меняются.
      1) нулевая модель с выбором k внутри каждой перестановки (как для наблюдаемых данных: максимум силуэта
         по k = 2..6, те же N_INIT рестартов), N_NULL_KSEL перестановок;
      2) связь кластеров с набором меток (validation / dev / protocols): при C_LABELS=v33 валидационные
         отчёты размечены другой процедурой (Claude Code), остальные — в чате."""
    global FEATS
    rng2 = np.random.default_rng(SEED + 1)
    sets = D.load_c_sets()
    rows_k, rows_a = [], []
    for name in ["Модули 1–2, РАС", "Модуль 1, РАС (проверка)"]:
        X, feats, co, s_obs = XS[name]
        FEATS = feats
        nul = []
        for _ in range(N_NULL_KSEL):
            Xp = np.column_stack([rng2.permutation(X[:, j]) for j in range(X.shape[1])])
            Dp = gower(Xp)
            nul.append(max(sil(Dp, pam(Dp, k, rng2)[0]) for k in K_RANGE))
        nul = np.array(nul)
        rows_k.append({"cohort": name, "observed_max_silhouette": s_obs, "n_perm": N_NULL_KSEL,
                       "null_max_sil_mean": nul.mean(), "null_max_sil_p95": np.percentile(nul, 95),
                       "p_vs_null_ksel": (np.sum(nul >= s_obs) + 1) / (N_NULL_KSEL + 1)})
        lab_set = co["report_id"].map(sets).fillna("нет").to_numpy()
        v, p = perm_p_cramers(co["cluster"].to_numpy(), lab_set, rng2)
        rows_a.append({"cohort": name, "variable": "набор меток (validation/dev/protocols)",
                       "test": "Cramér's V (перестановочный p)", "stat": v, "p": p, "n": len(co)})
    return pd.DataFrame(rows_k), pd.DataFrame(rows_a)


def mask_small(K, P):
    """В CSV не раскрываем размеры групп < MIN_CELL (правило проекта)."""
    K = K.copy(); P = P.copy()
    K["min_cluster"] = K["min_cluster"].map(lambda v: v if v >= MIN_CELL else f"<{MIN_CELL}")
    small = P["n"] < MIN_CELL
    feat_cols = [c for c in P.columns if c not in ("cohort", "cluster", "n", "jaccard")]
    P.loc[small, feat_cols] = np.nan
    P["n"] = P["n"].map(lambda v: v if v >= MIN_CELL else f"<{MIN_CELL}")
    return K, P


def main():
    rng = np.random.default_rng(SEED)
    co = CO.load_cohort()
    co = co[~co["is_excluded"]]
    asd12 = co[co.module.isin(["1", "2"]) & co.asd]
    # порядок важен: генератор случайных чисел общий, новые когорты добавляются только в конец
    cohorts = {
        "Модули 1–2, РАС": (asd12, FEATS_MAIN),
        "Модуль 1, РАС (проверка)": (co[(co.module == "1") & co.asd], FEATS_MAIN),
        "Toddler, обеспокоенность ≥ умеренной": (co[co.toddler_concern_mod_plus], FEATS_MAIN),
        "Модули 1–2, РАС, + признаки 13–15 (чувствительность)": (asd12, FEATS_PLUS),
    }
    K, P, A, unk = [], [], [], {}
    for name, (c, feats) in cohorts.items():
        print(f"{name}: n={len(c)}", flush=True)
        ks, pr, asc, kb = analyse(name, c.reset_index(drop=True), rng, feats)
        K.append(ks); P.append(pr); A.append(asc)
        unk[name] = method_matrix("C", c.report_id.tolist()).isna().mean().round(2).to_dict()
    main_name, plus_name = "Модули 1–2, РАС", "Модули 1–2, РАС, + признаки 13–15 (чувствительность)"
    ids = list(LABELS[main_name])
    A.append(pd.DataFrame([{"cohort": plus_name, "variable": "кластеры основного набора (11 признаков)",
                            "test": "ARI с основными кластерами",
                            "stat": adjusted_rand_score([LABELS[main_name][i] for i in ids],
                                                        [LABELS[plus_name][i] for i in ids]),
                            "p": np.nan, "n": len(ids)}]))
    NK, NA = extra_checks()
    A.append(NA)
    K, P, A = (pd.concat(x, ignore_index=True) for x in (K, P, A))
    Km, Pm = mask_small(K, P)
    Km.to_csv(OUT / "rq2_k_selection.csv", index=False, encoding="utf-8-sig")
    Pm.to_csv(OUT / "rq2_profiles.csv", index=False, encoding="utf-8-sig")
    A.to_csv(OUT / "rq2_associations.csv", index=False, encoding="utf-8-sig")
    NK.to_csv(OUT / "rq2_null_ksel.csv", index=False, encoding="utf-8-sig")
    write_summary(K, P, A, {n: len(c) for n, (c, _) in cohorts.items()}, unk,
                  {n: f for n, (_, f) in cohorts.items()}, NK)
    print("ok: results/rq2_*.csv, rq2_summary_ru.md")


def f2(x):
    return "—" if pd.isna(x) else f"{x:.2f}"


def write_summary(K, P, A, sizes, unk, feats_of, NK=None):
    s = ["# RQ2: поведенческие профили (сгенерировано evaluation/rq2_clusters.py)\n",
         "Признаки — метки Claude: основной набор — 11 признаков (1–12 без «дружбы»); в проверке чувствительности "
         "добавлены 13–15 (интонация, неуказательные жесты, разделённое удовольствие; в RQ1 проверены только "
         "на 15 заключениях). Расстояние Гауэра, PAM, k по силуэту. "
         f"Нулевая модель — {N_NULL} перестановок признаков; устойчивость — бутстрап-Жаккар ({N_BOOT} повторов). "
         f"seed {SEED}. Только агрегаты; группы < {MIN_CELL} не раскрываются.\n",
         "## Когорты\n", "| Когорта | n |", "|---|---|"]
    s += [f"| {k} | {v} |" for k, v in sizes.items()]
    s.append("\nДоля «Неизвестно» по признакам (метки C):\n")
    s.append("| Признак | " + " | ".join(unk) + " |"); s.append("|---|" + "---|" * len(unk))
    for f in FEATS_PLUS:
        s.append(f"| {RU[f]} | " + " | ".join(f2(unk[c].get(f, np.nan)) for c in unk) + " |")
    for name in sizes:
        FEATS_NAME = feats_of[name]
        k = K[K.cohort == name]
        s.append(f"\n## {name}\n")
        s.append("| k | силуэт | мин. кластер | выбран |"); s.append("|---|---|---|---|")
        for _, r in k.iterrows():
            mc = r.min_cluster if r.min_cluster >= MIN_CELL else f"<{MIN_CELL}"
            s.append(f"| {r.k} | {f2(r.silhouette)} | {mc} | {'да' if r.chosen else ''} |")
        ch = k[k.chosen].iloc[0]
        s.append(f"\nНулевая модель при выбранном k: средний силуэт {f2(ch.null_sil_mean)}, "
                 f"95-й перцентиль {f2(ch.null_sil_p95)}, p = {ch.p_vs_null:.3f}.\n")
        p = P[P.cohort == name]
        s.append("| Признак | " + " | ".join(
            f"Кл. {int(r.cluster)} (n={int(r.n) if r.n >= MIN_CELL else '<' + str(MIN_CELL)}, J={f2(r.jaccard)})"
            for _, r in p.iterrows()) + " |")
        s.append("|---|" + "---|" * len(p))
        for f in FEATS_NAME:
            s.append(f"| {RU[f]} (ср. уровень / % трудн.) | " + " | ".join(
                (f"{f2(r[f'{f}_mean'])} / {r[f'{f}_pct_difficulty'] * 100:.0f}%" if r.n >= MIN_CELL else "—")
                for _, r in p.iterrows()) + " |")
        a = A[A.cohort == name]
        s.append("\nПроверки на артефакты:\n")
        s.append("| Переменная | Метрика | Значение | p | n | медианы по кластерам |"); s.append("|---|---|---|---|---|---|")
        for _, r in a.iterrows():
            s.append(f"| {r.variable} | {r.test} | {f2(r.stat)} | {'—' if pd.isna(r.p) else f'{r.p:.3f}'} | {r.n} | "
                     f"{r.get('medians_by_cluster', '') if isinstance(r.get('medians_by_cluster', ''), str) else ''} |")
    if NK is not None and len(NK):
        s.append("\n## Дополнительно: нулевая модель с выбором k внутри перестановок\n")
        s.append("Максимум силуэта по k = 2..6 в каждой перестановке (как для наблюдаемых данных), "
                 f"{N_INIT} рестартов; отдельный генератор (seed {SEED + 1}).\n")
        s.append("| Когорта | наблюдаемый силуэт | перестановок | нулевой: среднее | нулевой: 95-й перц. | p |")
        s.append("|---|---|---|---|---|---|")
        for _, r in NK.iterrows():
            s.append(f"| {r.cohort} | {f2(r.observed_max_silhouette)} | {r.n_perm} | {f2(r.null_max_sil_mean)} | "
                     f"{f2(r.null_max_sil_p95)} | {r.p_vs_null_ksel:.3f} |")
    (OUT / "rq2_summary_ru.md").write_text("\n".join(s), encoding="utf-8")


if __name__ == "__main__":
    main()
