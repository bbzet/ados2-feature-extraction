"""Expert B on the 30 protocol-set report texts: B vs P, A vs B, and C vs both experts.
Analysis plan fixed before B's labels were analysed: results/api_h75/expertB_protocol_plan.md (+ .sha256).

Run from the project root:  H_SET=75 C_LABELS=api python -I -X utf8 evaluation/protocol_expertB.py
Inputs: by_experts30.xlsx (A = E), by_expertB_30.xlsx (B); private (report ids). Output: aggregates only:
results/api_h75/protocol_expertB.csv, protocol_expertB_pooled.csv, protocol_expertB_ru.md.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import metrics as M  # noqa: E402

OUT = D.OUT_DIR
PLAN = D.ROOT / "results" / "api_h75" / "expertB_protocol_plan.md"
RU = {k: ru for k, ru, _ in D.FEATURES}
N_BOOT = 20000


def enc(v):
    return M.UNK if v == D.U else int(v)


def load_expert(path, name):
    df = pd.read_excel(path, dtype=object)
    df["report_id"] = df["report_id"].astype(str).str.strip()
    df = df.rename(columns=D.RU2KEY)
    return D._wide_to_long(df, name)


def conf_by_report(ids, x, y, cats, uniq):
    """Per-report confusion counts of known pairs: array (n_reports, k*k)."""
    k = len(cats)
    pos = np.full(max(cats) + 1, -1); pos[cats] = np.arange(k)
    kn = (x != M.UNK) & (y != M.UNK)
    ridx = pd.Index(uniq).get_indexer(ids[kn])
    cell = pos[x[kn]] * k + pos[y[kn]]
    C = np.zeros((len(uniq), k * k))
    np.add.at(C, (ridx, cell), 1)
    return C


def kw_from_counts(Cw, k):
    """Weighted kappa for a batch of confusion matrices (B, k*k)."""
    O = Cw.reshape(-1, k, k)
    n = O.sum((1, 2), keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        O = O / n
        E = O.sum(2)[:, :, None] * O.sum(1)[:, None, :]
        W = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1)
        den = (W * E).sum((1, 2))
        return np.where(den > 0, 1 - (W * O).sum((1, 2)) / den, np.nan)


def main():
    print("plan sha256:", hashlib.sha256(PLAN.read_bytes()).hexdigest())
    A = load_expert(D.ROOT / "by_experts30.xlsx", "A")
    B = load_expert(D.ROOT / "by_expertB_30.xlsx", "B")
    P, _ = D.load_protocols()
    Cm = D.load_method("C")
    lab = A.merge(B, on=["report_id", "feature"]).merge(Cm, on=["report_id", "feature"], how="left")
    assert lab.report_id.nunique() == 30 and lab["C"].notna().all()
    audit = {"B_empty_cells": int(lab.B.isna().sum()), "A_empty_cells": int(lab.A.isna().sum()),
             "B_unknown_cells": int((lab.B == D.U).sum())}
    ab = lab[lab.A.notna() & lab.B.notna()].copy()
    for c in ["A", "B", "C"]:
        ab[c] = ab[c].map(enc)
    pab = P[P["P"].notna()].merge(ab, on=["report_id", "feature"])
    pab["P"] = pab["P"].map(enc)
    audit["cells_vs_P"] = len(pab); audit["cells_AB"] = len(ab)

    uniq = np.array(sorted(ab.report_id.unique()))
    rng = np.random.default_rng(M.SEED)
    Wb = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=N_BOOT).astype(float)

    # --- primary 1: pooled raw agreement with P, D1 = C - mean(A, B)
    ridx = pd.Index(uniq).get_indexer(pab.report_id)
    def per_report(v):
        return np.bincount(ridx, weights=v.astype(float), minlength=len(uniq))
    n_r = per_report(np.ones(len(pab)))
    agr = {x: per_report((pab[x] == pab.P).to_numpy()) for x in ["A", "B", "C"]}
    est = {x: agr[x].sum() / n_r.sum() for x in agr}
    bt = {x: (Wb @ agr[x]) / (Wb @ n_r) for x in agr}
    d1 = bt["C"] - (bt["A"] + bt["B"]) / 2
    pooled = [{"analysis": "raw agreement with P", "A": est["A"], "B": est["B"], "C": est["C"],
               "estimate": est["C"] - (est["A"] + est["B"]) / 2,
               "lo": np.percentile(d1, 2.5), "hi": np.percentile(d1, 97.5)}]
    for x in ["A", "B", "C"]:
        pooled.append({"analysis": f"raw {x} vs P", "estimate": est[x],
                       "lo": np.percentile(bt[x], 2.5), "hi": np.percentile(bt[x], 97.5)})
    dBA = bt["B"] - bt["A"]
    pooled.append({"analysis": "raw B minus A vs P", "estimate": est["B"] - est["A"],
                   "lo": np.percentile(dBA, 2.5), "hi": np.percentile(dBA, 97.5)})

    # --- per feature + primary 2: symmetric contrast on the protocol texts
    rows, sym_pt, sym_bt = [], [], []
    for feat in D.FEAT_KEYS:
        cats = D.SCALE[feat]; k = len(cats)
        g = ab[ab.feature == feat]; gp = pab[pab.feature == feat]
        ids = g.report_id.to_numpy()
        row = {"feature": feat, "feature_ru": RU[feat], "n_reports": g.report_id.nunique(),
               "n_cells_vs_P": len(gp), "B_U": int((g.B == M.UNK).sum())}
        cnt = {}
        for a, b in [("A", "B"), ("C", "A"), ("C", "B")]:
            cnt[a + b] = conf_by_report(ids, g[a].to_numpy(int), g[b].to_numpy(int), cats, uniq)
            row[f"kw_{a}{b}"] = M.kappa(*[g.loc[(g[a] != M.UNK) & (g[b] != M.UNK), c].to_numpy(int) for c in (a, b)], cats)
            row[f"known_{a}{b}"] = int(cnt[a + b].sum())
        for x in ["A", "B", "C"]:
            if len(gp):
                s = M.point_metrics(gp.P.to_numpy(int), gp[x].to_numpy(int), cats)
                row[f"kw_{x}P"], row[f"raw_{x}P"] = s["kappa_w"], s["raw_agree"]
                kn = (gp.P != M.UNK) & (gp[x] != M.UNK) & (gp[x] != gp.P)
                row[f"{x}_above_P"] = int((gp.loc[kn, x] > gp.loc[kn, "P"]).sum())
                row[f"{x}_below_P"] = int((gp.loc[kn, x] < gp.loc[kn, "P"]).sum())
        ok = min(row["known_AB"], row["known_CA"], row["known_CB"]) >= 10 and not np.isnan(row["kw_AB"])
        row["in_symmetric_pool"] = bool(ok)
        if ok:
            kb = {key: kw_from_counts(Wb @ v, k) for key, v in cnt.items()}
            sb = (kb["CA"] + kb["CB"]) / 2 - kb["AB"]
            sym_pt.append((row["kw_CA"] + row["kw_CB"]) / 2 - row["kw_AB"]); sym_bt.append(sb)
            row["sym"] = sym_pt[-1]
            row["sym_lo"], row["sym_hi"] = np.nanpercentile(sb, 2.5), np.nanpercentile(sb, 97.5)
        rows.append(row)
    S = np.nanmean(np.vstack(sym_bt), axis=0)
    pooled.append({"analysis": f"symmetric contrast, {len(sym_pt)} features", "estimate": float(np.mean(sym_pt)),
                   "lo": np.percentile(S, 2.5), "hi": np.percentile(S, 97.5)})
    T = pd.DataFrame(rows); Pd = pd.DataFrame(pooled)
    for m in (-0.10, -0.05):
        Pd[f"lo_above_{m}"] = Pd["lo"] > m
    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "protocol_expertB.csv", index=False, encoding="utf-8-sig")
    Pd.to_csv(OUT / "protocol_expertB_pooled.csv", index=False, encoding="utf-8-sig")

    f = lambda x: "—" if pd.isna(x) else f"{x:.2f}"  # noqa: E731
    L = ["# Expert B on the protocol-set texts (30 reports)", "", f"Audit: {audit}", "",
         "## Pooled (20,000 cluster-bootstrap resamples)", "", "| Analysis | Estimate | 95% CI | lo > −0.10 | lo > −0.05 |", "|---|---|---|---|---|"]
    for _, r in Pd.iterrows():
        L.append(f"| {r.analysis} | {r.estimate:.3f} | [{r.lo:.3f}, {r.hi:.3f}] | {r['lo_above_-0.1']} | {r['lo_above_-0.05']} |")
    L += ["", "## Per feature", "", "| Feature | κw A–B | κw C–A | κw C–B | sym [95% CI] | κw A–P | κw B–P | κw C–P | B above/below P | A above/below P | C above/below P |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in T.iterrows():
        L.append(f"| {r.feature_ru} | {f(r.kw_AB)} | {f(r.kw_CA)} | {f(r.kw_CB)} | {f(r.get('sym'))} [{f(r.get('sym_lo'))}, {f(r.get('sym_hi'))}] | "
                 f"{f(r.get('kw_AP'))} | {f(r.get('kw_BP'))} | {f(r.get('kw_CP'))} | {r.get('B_above_P')}/{r.get('B_below_P')} | "
                 f"{r.get('A_above_P')}/{r.get('A_below_P')} | {r.get('C_above_P')}/{r.get('C_below_P')} |")
    (OUT / "protocol_expertB_ru.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
