"""Расчёты по рецензии academic-research-skills (2026-12-10), только агрегаты.

RQ1 (H_SET=75 C_LABELS=v33), отложенные отчёты (партии 4–5, 45 отчётов), по признакам:
  R7  κw(C,A), κw(C,B), κw(A,B) и парные контрасты с кластерным бутстрапом по отчётам:
      κw(C,A) − κw(B,A), κw(C,B) − κw(A,B), среднее(κw(C,A), κw(C,B)) − κw(A,B);
  R9  только партия 5 (30 отчётов): κw C и R против A;
  S9  число несогласий и известных пар (для ячеек κw = 1.00);
  S10 баланс уровней у A и B (доли);
  S12 поправка Холма для Δκw(C − R) против A (двусторонний бутстрап-p).
RQ2 (C_LABELS=v33): R17 — по кластерам основной когорты: число известных признаков на ребёнка,
  модуль, возраст внутри модуля 1 (группы < 10 маскируются).

    H_SET=75 C_LABELS=v33 python -I -X utf8 evaluation/ars_revision_checks.py
Выход: results/v33_h75/ars_rq1_checks.csv, results/v33_h75/ars_rq2_checks.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import metrics as M  # noqa: E402
from run_eval import enc  # noqa: E402

assert D.H_SET == "75" and D.C_LABELS in ("v33", "api")
OUT = D.OUT_DIR
FEATS = [f for f, _, _ in D.FEATURES if f != "friendships"]


def wide():
    A, B = D.human_reference("A"), D.human_reference("B")
    held = lambda d: d[d["part"].map(D.subset_of) == D.HELD]
    A, B = held(A)[["report_id", "feature", "H", "part"]], held(B)[["report_id", "feature", "H"]]
    C = D.load_method("C")[["report_id", "feature", "C"]]
    R = D.load_method("R")[["report_id", "feature", "R"]]
    w = A.rename(columns={"H": "A"}).merge(B.rename(columns={"H": "B"}), on=["report_id", "feature"]) \
         .merge(C, on=["report_id", "feature"]).merge(R, on=["report_id", "feature"])
    w = w[w["A"].notna() & w["B"].notna()]
    for c in "ABCR":
        w[c] = w[c].map(enc)
    w["batch"] = w["part"].astype(str).str[:5]
    return w


def kw(x, y, cats):
    x, y = np.asarray(x), np.asarray(y)
    kn = (x != M.UNK) & (y != M.UNK)
    return M.kappa(x[kn], y[kn], cats, True) if kn.sum() > 1 else np.nan


def stats(g, cats):
    return {"CA": kw(g.A, g.C, cats), "CB": kw(g.B, g.C, cats), "AB": kw(g.A, g.B, cats),
            "RA": kw(g.A, g.R, cats)}


def rq1(n_boot=M.N_BOOT, seed=M.SEED):
    w = wide()
    rows, pvals = [], {}
    for f in FEATS:
        g = w[w.feature == f]
        cats = D.SCALE[f]
        groups = [x for _, x in g.groupby("report_id")]
        s = stats(g, cats)
        rng = np.random.default_rng(seed)
        bs = []
        for _ in range(n_boot):
            b = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))])
            bs.append(stats(b, cats))
        bs = pd.DataFrame(bs)
        con = {"C_A_minus_B_A": bs.CA - bs.AB, "C_B_minus_A_B": bs.CB - bs.AB,
               "meanC_minus_AB": (bs.CA + bs.CB) / 2 - bs.AB, "C_minus_R_vsA": bs.CA - bs.RA}
        point = {"C_A_minus_B_A": s["CA"] - s["AB"], "C_B_minus_A_B": s["CB"] - s["AB"],
                 "meanC_minus_AB": (s["CA"] + s["CB"]) / 2 - s["AB"], "C_minus_R_vsA": s["CA"] - s["RA"]}
        r = {"feature": f, "n_reports": len(groups),
             "kw_C_A": s["CA"], "kw_C_B": s["CB"], "kw_A_B": s["AB"], "kw_R_A": s["RA"]}
        for k in ["CA", "CB", "AB"]:
            v = bs[k].dropna()
            r[f"kw_{k[0]}_{k[1]}_lo"], r[f"kw_{k[0]}_{k[1]}_hi"] = np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)
            r[f"kw_{k[0]}_{k[1]}_undefined_resamples"] = int(bs[k].isna().sum())
        for k, v in con.items():
            v = v.dropna()
            r[k] = point[k]
            r[k + "_lo"], r[k + "_hi"] = np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)
            if k == "C_minus_R_vsA" and len(v):
                pvals[f] = min(1.0, 2 * min((v <= 0).mean(), (v >= 0).mean()))
        # S9: несогласия на известных парах
        kn = (g.A != M.UNK) & (g.C != M.UNK)
        r["C_A_known_pairs"], r["C_A_disagreements"] = int(kn.sum()), int((g.A[kn] != g.C[kn]).sum())
        kn = (g.B != M.UNK) & (g.C != M.UNK)
        r["C_B_known_pairs"], r["C_B_disagreements"] = int(kn.sum()), int((g.B[kn] != g.C[kn]).sum())
        # S10: баланс уровней (доли, Unknown отдельно)
        for who in "AB":
            vc = g[who].map(lambda v: "U" if v == M.UNK else str(v)).value_counts(normalize=True)
            r[f"balance_{who}"] = "; ".join(f"{k}:{vc[k]:.2f}" for k in sorted(vc.index))
        # R9: только партия 5
        g5 = g[g.batch == "part5"]
        r["batch5_n_reports"] = g5.report_id.nunique()
        r["batch5_kw_C_A"], r["batch5_kw_R_A"] = kw(g5.A, g5.C, cats), kw(g5.A, g5.R, cats)
        g5g = [x for _, x in g5.groupby("report_id")]
        rng = np.random.default_rng(seed)
        b5 = []
        for _ in range(n_boot):
            b = pd.concat([g5g[i] for i in rng.integers(0, len(g5g), len(g5g))])
            b5.append((kw(b.A, b.C, cats), kw(b.A, b.R, cats)))
        b5 = pd.DataFrame(b5, columns=["c", "r"])
        for c in ["c", "r"]:
            v = b5[c].dropna()
            r[f"batch5_kw_{c.upper()}_A_lo"], r[f"batch5_kw_{c.upper()}_A_hi"] = np.percentile(v, [2.5, 97.5]) if len(v) else (np.nan, np.nan)
        rows.append(r)
    T = pd.DataFrame(rows)
    # S12: Холм по Δκw(C − R) против A
    ps = pd.Series(pvals).dropna().sort_values()
    m = len(ps)
    adj, prev = {}, 0
    for i, (f, p) in enumerate(ps.items()):
        prev = max(prev, min(1.0, (m - i) * p)); adj[f] = prev
    T["C_minus_R_p_boot"] = T.feature.map(pvals)
    T["C_minus_R_p_holm"] = T.feature.map(adj)
    T.to_csv(OUT / "ars_rq1_checks.csv", index=False, encoding="utf-8-sig")
    return T


def rq2():
    import rq2_clusters as Q
    import cohort as CO
    rng = np.random.default_rng(Q.SEED)
    co = CO.load_cohort(); co = co[~co["is_excluded"]]
    asd12 = co[co.module.isin(["1", "2"]) & co.asd].reset_index(drop=True)
    Q.analyse("main", asd12, rng, Q.FEATS_MAIN)  # тот же порядок ГСЧ, что и в основном прогоне
    lab = Q.LABELS["main"]
    X = Q.method_matrix("C", asd12.report_id.tolist())
    c = asd12.assign(cluster=asd12.report_id.map(lab), n_known=X.notna().sum(1).to_numpy())
    rows = []
    for k, g in c.groupby("cluster"):
        m1 = g[g.module == "1"]
        mc = g.module.value_counts()
        rows.append({"cluster": k, "n": len(g),
                     "known_features_median": g.n_known.median(), "known_features_min": g.n_known.min(),
                     "known_features_mean": g.n_known.mean(),
                     "module1_n": int(mc.get("1", 0)) if mc.get("1", 0) >= 10 else "<10",
                     "module2_n": int(mc.get("2", 0)) if mc.get("2", 0) >= 10 else "<10",
                     "age_months_median_module1": pd.to_numeric(m1.age_months, errors="coerce").median() if len(m1) >= 10 else np.nan})
    from scipy.stats import mannwhitneyu
    a = [c[c.cluster == k].n_known for k in sorted(c.cluster.unique())]
    m1 = c[c.module == "1"]
    b = [pd.to_numeric(m1[m1.cluster == k].age_months, errors="coerce").dropna() for k in sorted(c.cluster.unique())]
    T = pd.DataFrame(rows)
    T["p_known_features_MWU"] = mannwhitneyu(*a).pvalue if len(a) == 2 else np.nan
    T["p_age_within_module1_MWU"] = mannwhitneyu(*b).pvalue if len(b) == 2 and min(map(len, b)) >= 10 else np.nan
    T.to_csv(OUT / "ars_rq2_checks.csv", index=False, encoding="utf-8-sig")
    return T


if __name__ == "__main__":
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60)
    OUT.mkdir(parents=True, exist_ok=True)
    T = rq1()
    print(T[["feature", "kw_C_A", "kw_C_B", "kw_A_B", "C_A_minus_B_A", "C_A_minus_B_A_lo", "C_A_minus_B_A_hi",
             "C_B_minus_A_B", "C_B_minus_A_B_lo", "C_B_minus_A_B_hi", "meanC_minus_AB", "meanC_minus_AB_lo",
             "meanC_minus_AB_hi"]].round(3).to_string(index=False))
    print(T[["feature", "batch5_n_reports", "batch5_kw_C_A", "batch5_kw_C_A_lo", "batch5_kw_C_A_hi", "batch5_kw_R_A",
             "C_A_known_pairs", "C_A_disagreements", "C_minus_R_p_boot", "C_minus_R_p_holm"]].round(3).to_string(index=False))
    print(T[["feature", "balance_A", "balance_B"]].to_string(index=False))
    if D.C_LABELS == "v33" or "--rq2" in sys.argv:
        print(rq2().round(3).to_string(index=False))
