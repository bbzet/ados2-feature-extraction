"""Round-7 (ARS) checks of the pooled symmetric contrast on the 45 held-out reports.

Symmetric contrast per feature: mean(kw(C,A), kw(C,B)) - kw(A,B); kw = linear-weighted kappa on pairs where both
labels are known (as in ars_revision_checks.kw). Pooled = unweighted mean over the 14 evaluable features.

Outputs (cluster bootstrap over reports; in "reports+runs" each resampled report also takes C from run1 or run2):
  1. pooled kw contrast with B = 20,000 (percentile CI) and the Monte Carlo SE of each CI bound
     (SD of the bound over 20 independent seeds), for B = 2,000 and B = 20,000;
  2. pooled contrast on raw agreement (Unknown is its own category, all 45 reports per feature), per-feature mean
     and over all cells;
  3. symmetric trimming: without the 4 features with kw(A,B) = 1 AND the feature with kw(A,B) < 0.6;
     and a pooled kw contrast weighted by the number of known A-B pairs;
  4. post hoc margins -0.05 and -0.10: whether the lower CI bound lies above each.
All post hoc. Aggregates only.

    H_SET=75 C_LABELS=api python -I -X utf8 evaluation/r7_pooled_checks.py
Output: results/api_h75/r7_pooled_checks.csv, r7_pooled_mcse.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import metrics as M  # noqa: E402
from ars_revision_checks import wide, FEATS  # noqa: E402
import json  # noqa: E402
from run_eval import enc  # noqa: E402


def load_run(run):
    rows = []
    for line in (D.STAGE / "claude" / "api_v33" / run / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if "labels" in r:
            for i, k in enumerate(D.FEAT_KEYS, 1):
                rows.append({"report_id": str(r["report_id"]).strip(), "feature": k,
                             f"C_{run}": enc(D.norm_value(r["labels"][str(i)]))})
    return pd.DataFrame(rows)

RUNS = ["run1", "run2"]
B_MAIN = 20000
N_SEEDS = 20


def setup():
    w = wide().drop(columns="C")
    for run in RUNS:
        w = w.merge(load_run(run), on=["report_id", "feature"], how="left")
    assert w[[f"C_{r}" for r in RUNS]].notna().all().all()
    ids = np.array(sorted(w.report_id.unique()))
    F = {}
    for f in FEATS:
        g = w[w.feature == f].set_index("report_id").reindex(ids)
        assert g[["A", "B"]].notna().all().all()
        cats = D.SCALE[f]
        F[f] = {"cats": cats, "A": g.A.to_numpy(int), "B": g.B.to_numpy(int),
                "C": [g[f"C_{r}"].to_numpy(int) for r in RUNS]}
    return ids, F


def onehot(x, y, cats):
    """n x K*K pair indicator, zero rows where either label is Unknown."""
    k = len(cats)
    pos = np.full(max(cats) + 1, -1)
    pos[cats] = np.arange(k)
    kn = (x != M.UNK) & (y != M.UNK)
    out = np.zeros((len(x), k * k))
    out[np.where(kn)[0], pos[x[kn]] * k + pos[y[kn]]] = 1
    return out


def kappa_from_counts(Cn, k):
    """Cn: (..., k*k) weighted counts -> linear-weighted kappa (nan if undefined)."""
    O = Cn.reshape(Cn.shape[:-1] + (k, k))
    tot = O.sum((-1, -2), keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        O = O / tot
        E = O.sum(-1)[..., :, None] * O.sum(-2)[..., None, :]
        W = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1)
        den = (W * E).sum((-1, -2))
        val = 1 - (W * O).sum((-1, -2)) / den
    return np.where(den > 0, val, np.nan)


def weights(n, n_boot, rng, mix_runs):
    idx = rng.integers(0, n, (n_boot, n))
    run = rng.integers(0, len(RUNS), (n_boot, n)) if mix_runs else np.zeros((n_boot, n), int)
    Ws = []
    for r in range(len(RUNS)):
        Wr = np.zeros((n_boot, n))
        rows = np.repeat(np.arange(n_boot), n)
        m = (run == r).ravel()
        np.add.at(Wr, (rows[m], idx.ravel()[m]), 1)
        Ws.append(Wr)
    return Ws  # list per run: (n_boot, n) multiplicities


def stats(F, Ws):
    """Per-feature kw contrast and raw-agreement contrast for each bootstrap row (Ws) or the point (Ws=None)."""
    out = {}
    for f, d in F.items():
        k = len(d["cats"])
        AB = onehot(d["A"], d["B"], d["cats"])
        CA = [onehot(d["A"], c, d["cats"]) for c in d["C"]]
        CB = [onehot(d["B"], c, d["cats"]) for c in d["C"]]
        rAB = (d["A"] == d["B"]).astype(float)
        rCA = [(d["A"] == c).astype(float) for c in d["C"]]
        rCB = [(d["B"] == c).astype(float) for c in d["C"]]
        if Ws is None:
            Ws_ = [np.ones((1, len(d["A"]))), np.zeros((1, len(d["A"])))]
        else:
            Ws_ = Ws
        Wall = sum(Ws_)
        kab = kappa_from_counts(Wall @ AB, k)
        kca = kappa_from_counts(sum(Wr @ m for Wr, m in zip(Ws_, CA)), k)
        kcb = kappa_from_counts(sum(Wr @ m for Wr, m in zip(Ws_, CB)), k)
        n = Wall.sum(1)
        ab_raw = Wall @ rAB / n
        ca_raw = sum(Wr @ v for Wr, v in zip(Ws_, rCA)) / n
        cb_raw = sum(Wr @ v for Wr, v in zip(Ws_, rCB)) / n
        out[f] = {"kw_con": (kca + kcb) / 2 - kab, "kab": kab, "raw_con": (ca_raw + cb_raw) / 2 - ab_raw,
                  "n_ab_known": Wall @ AB.sum(1), "cells": n,
                  "raw_ab_sum": Wall @ rAB, "raw_c_sum": (sum(Wr @ v for Wr, v in zip(Ws_, rCA)) +
                                                          sum(Wr @ v for Wr, v in zip(Ws_, rCB))) / 2}
    return out


def pooled(s, point):
    ceil = [f for f in FEATS if point[f]["kab"][0] == 1.0]
    low = [f for f in FEATS if point[f]["kab"][0] < 0.6]
    trim = [f for f in FEATS if f not in ceil and f not in low]
    kw = np.vstack([s[f]["kw_con"] for f in FEATS])
    nk = np.vstack([s[f]["n_ab_known"] for f in FEATS])
    res = {
        "kw_pooled_14": np.nanmean(kw, 0),
        f"kw_pooled_trim_{len(trim)}": np.nanmean(np.vstack([s[f]["kw_con"] for f in trim]), 0),
        "kw_pooled_weighted_by_known_pairs": np.nansum(kw * nk, 0) / np.nansum(np.where(np.isnan(kw), 0, nk), 0),
        "raw_pooled_14_feature_mean": np.mean(np.vstack([s[f]["raw_con"] for f in FEATS]), 0),
        "raw_pooled_all_cells": (sum(s[f]["raw_c_sum"] for f in FEATS) - sum(s[f]["raw_ab_sum"] for f in FEATS))
        / sum(s[f]["cells"] for f in FEATS),
    }
    return res, ceil, low, trim


def main():
    ids, F = setup()
    n = len(ids)
    point_s = stats(F, None)
    point, ceil, low, trim = pooled(point_s, point_s)
    rows = []
    for mix in (False, True):
        rng = np.random.default_rng(M.SEED)
        bs, _, _, _ = pooled(stats(F, weights(n, B_MAIN, rng, mix)), point_s)
        for name, v in bs.items():
            v = v[~np.isnan(v)]
            lo, hi = np.percentile(v, [2.5, 97.5])
            rows.append({"resampling": "reports+runs" if mix else "reports", "n_boot": B_MAIN, "statistic": name,
                         "point_run1": float(point[name][0]), "lo": lo, "hi": hi,
                         "share_below_0": float((v < 0).mean()),
                         "lo_above_minus_0.05": lo > -0.05, "lo_above_minus_0.10": lo > -0.10})
    T = pd.DataFrame(rows)
    T["ceiling_features"] = ";".join(ceil)
    T["low_ab_features"] = ";".join(low)
    T.to_csv(D.OUT_DIR / "r7_pooled_checks.csv", index=False, encoding="utf-8-sig")
    print(T.drop(columns=["ceiling_features", "low_ab_features"]).round(4).to_string(index=False))
    print("ceiling:", ceil, "low:", low, "trim n:", len(trim))

    mc = []
    for nb in (2000, B_MAIN):
        for mix in (False, True):
            los, his = [], []
            for s in range(N_SEEDS):
                rng = np.random.default_rng(M.SEED + 1000 + s)
                v = pooled(stats(F, weights(n, nb, rng, mix)), point_s)[0]["kw_pooled_14"]
                v = v[~np.isnan(v)]
                lo, hi = np.percentile(v, [2.5, 97.5])
                los.append(lo); his.append(hi)
            mc.append({"n_boot": nb, "resampling": "reports+runs" if mix else "reports", "n_seeds": N_SEEDS,
                       "lo_mean": np.mean(los), "lo_mcse": np.std(los, ddof=1),
                       "hi_mean": np.mean(his), "hi_mcse": np.std(his, ddof=1),
                       "hi_min": np.min(his), "hi_max": np.max(his)})
    MC = pd.DataFrame(mc)
    MC.to_csv(D.OUT_DIR / "r7_pooled_mcse.csv", index=False, encoding="utf-8-sig")
    print(MC.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
