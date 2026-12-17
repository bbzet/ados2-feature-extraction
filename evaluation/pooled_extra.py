"""Pooled symmetric contrast on the 45 held-out reports, round-6 review checks.

1. Pooled over the 14 features and over the features where the experts did not agree perfectly (κw(A,B) < 1),
   since a feature with κw(A,B) = 1 can only pull the contrast down.
2. Run-to-run variation inside the CI: in each bootstrap resample every report takes its labels from one of the
   given runs at random (run1/run2 of C, or the two runs of C0).
3. Median κw with A over the 14 features, with the same resampling.
Cluster bootstrap over reports, 2000 resamples, seed 20261204. Aggregates only.

    H_SET=75 C_LABELS=api python -I -X utf8 evaluation/pooled_extra.py run1,run2 C
    H_SET=75 C_LABELS=api python -I -X utf8 evaluation/pooled_extra.py noG_run1,noG_run2 C0
Output: results/api_h75/pooled_extra_<tag>.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import metrics as M  # noqa: E402
from ars_revision_checks import wide, kw, FEATS  # noqa: E402
from run_eval import enc  # noqa: E402

RUNS = sys.argv[1].split(",")
TAG = sys.argv[2]


def load_run(run):
    rows = []
    for line in (D.STAGE / "claude" / "api_v33" / run / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if "labels" in r:
            for i, k in enumerate(D.FEAT_KEYS, 1):
                rows.append({"report_id": str(r["report_id"]).strip(), "feature": k,
                             f"C_{run}": enc(D.norm_value(r["labels"][str(i)]))})
    return pd.DataFrame(rows)


def contrasts(g):
    out = {}
    for f in FEATS:
        h = g[g.feature == f]
        cats = D.SCALE[f]
        ab = kw(h.A, h.B, cats)
        ca, cb = kw(h.A, h.C, cats), kw(h.B, h.C, cats)
        out[f] = ((ca + cb) / 2 - ab, ca, ab)
    return out


def summarise(c, keep):
    con = [c[f][0] for f in keep]
    return np.nanmean(con), np.nanmedian([c[f][1] for f in FEATS])


def main(n_boot=M.N_BOOT, seed=M.SEED):
    w = wide().drop(columns="C")
    for run in RUNS:
        w = w.merge(load_run(run), on=["report_id", "feature"], how="left")
    assert w[[f"C_{r}" for r in RUNS]].notna().all().all(), "some held-out reports lack labels in a run"
    w["C"] = w[f"C_{RUNS[0]}"]
    point = contrasts(w)
    ceil = [f for f in FEATS if point[f][2] == 1.0]
    nonceil = [f for f in FEATS if f not in ceil]
    ids = np.array(sorted(w.report_id.unique()))
    by = {rid: g for rid, g in w.groupby("report_id")}
    rng = np.random.default_rng(seed)
    B = {"fixed": [], "runs": []}
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids))
        runs = rng.integers(0, len(RUNS), len(ids))
        parts_fixed, parts_runs = [], []
        for rid, k in zip(pick, runs):
            g = by[rid]
            parts_fixed.append(g)
            parts_runs.append(g.assign(C=g[f"C_{RUNS[k]}"]))
        for key, parts in (("fixed", parts_fixed), ("runs", parts_runs)):
            c = contrasts(pd.concat(parts))
            B[key].append((summarise(c, FEATS)[0], summarise(c, nonceil)[0], summarise(c, FEATS)[1]))
    rows = []
    pt14, med = summarise(point, FEATS)
    pt10 = summarise(point, nonceil)[0]
    for key in B:
        a = np.array(B[key])
        for j, (name, pt) in enumerate([("pooled_contrast_14", pt14), (f"pooled_contrast_{len(nonceil)}_noceiling", pt10),
                                        ("median_kw_CA", med)]):
            v = a[:, j][~np.isnan(a[:, j])]
            lo, hi = np.percentile(v, [2.5, 97.5])
            rows.append({"tag": TAG, "runs": ",".join(RUNS), "resampling": "reports" if key == "fixed" else "reports+runs",
                         "statistic": name, "point_run1": pt, "lo": lo, "hi": hi, "share_below_0": float((v < 0).mean())})
    T = pd.DataFrame(rows)
    T["ceiling_features"] = ";".join(ceil)
    T.to_csv(D.OUT_DIR / f"pooled_extra_{TAG}.csv", index=False, encoding="utf-8-sig")
    print(T.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
