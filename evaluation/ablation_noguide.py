"""Guideline ablation (C0, no guideline) against C (v3.3): analyses 2-5 of results/api_noguide/analysis_plan.md.

- protocol set (30): raw agreement of C, C0 and E with P (all features), paired C - C0 with cluster-bootstrap CI;
  initiation of JA: C0 above / below P;
- Unknown: share per feature for C0 (held-out and protocol set);
- sensitivity: C0's Unknown on features 9-12 recoded to 0, pooled raw agreement with A (held-out) and with P;
- run-to-run: C0 run1 vs run2 on the 45 held-out reports;
- version baseline: raw agreement with H (features 1-12) on parts 1-3 minus on held-out parts 4-5, for C0, v3.3, v3.0.
Aggregates only.

    H_SET=75 C_LABELS=api python -I -X utf8 evaluation/ablation_noguide.py
Output: results/api_noguide/ablation_summary.json, ablation_unknown.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
import metrics as M  # noqa: E402
from run_eval import enc  # noqa: E402

OUT = D.ROOT / "results" / "api_noguide"
U = M.UNK
F912 = D.FEAT_KEYS[8:12]


def run_long(run, name):
    rows = []
    for line in (D.STAGE / "claude" / "api_v33" / run / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if "labels" in r:
            for k, v in r["labels"].items():
                rows.append({"report_id": str(r["report_id"]).strip(), "feature": D.FEAT_KEYS[int(k) - 1],
                             name: enc(D.norm_value(v))})
    return pd.DataFrame(rows)


def boot_diff(d, ref, a, b, n=M.N_BOOT, seed=M.SEED):
    ids = np.array(sorted(d.report_id.unique()))
    by = {i: g for i, g in d.groupby("report_id")}
    rng = np.random.default_rng(seed)
    v = []
    for _ in range(n):
        g = pd.concat([by[i] for i in rng.choice(ids, len(ids))])
        v.append(((g[a] == g[ref]).mean() - (g[b] == g[ref]).mean()))
    pt = (d[a] == d[ref]).mean() - (d[b] == d[ref]).mean()
    lo, hi = np.percentile(v, [2.5, 97.5])
    return {"point": float(pt), "lo": float(lo), "hi": float(hi)}


def to0(s, feat):
    return np.where(feat.isin(F912) & (s == U), 0, s)


def main():
    S = {}
    C, C0, C0b = run_long("run1", "C"), run_long("noG_run1_clip", "C0"), run_long("noG_run2_clip", "C0b")
    V30 = run_long("v30_val", "V30")
    # protocol set
    P, _ = D.load_protocols()
    P = P[P["P"].notna()].copy()
    P["P"] = P["P"].map(enc)
    from protocol_experts import load_expert
    E, _ = load_expert()
    E = E[E["E"].notna()].copy()
    E["E"] = E["E"].map(enc)
    ep = P.merge(E, on=["report_id", "feature"]).merge(C, on=["report_id", "feature"]).merge(C0, on=["report_id", "feature"])
    S["protocol_cells"] = len(ep)
    for x in ["E", "C", "C0"]:
        S[f"protocol_raw_{x}"] = float((ep[x] == ep.P).mean())
    S["protocol_C_minus_C0"] = boot_diff(ep, "P", "C", "C0")
    S["protocol_C0_minus_E"] = boot_diff(ep, "P", "C0", "E")
    ep["C0s"] = to0(ep.C0, ep.feature)
    S["protocol_raw_C0_unknown912_as0"] = float((ep.C0s == ep.P).mean())
    S["protocol_C_minus_C0_unknown912_as0"] = boot_diff(ep, "P", "C", "C0s")
    ja = ep[ep.feature == "ja_initiation"]
    for x in ["E", "C", "C0"]:
        kn = (ja[x] != U) & (ja.P != U) & (ja[x] != ja.P)
        S[f"ja_init_{x}_above_below_P"] = [int((ja.loc[kn, x] > ja.loc[kn, "P"]).sum()), int((ja.loc[kn, x] < ja.loc[kn, "P"]).sum())]
    # held-out vs A
    A = D.human_reference("A")
    A = A[A["part"].map(D.subset_of) == D.HELD][["report_id", "feature", "H"]].rename(columns={"H": "A"})
    A = A[A.A.notna()].copy()
    A["A"] = A.A.map(enc)
    hw = A.merge(C, on=["report_id", "feature"]).merge(C0, on=["report_id", "feature"]).merge(C0b, on=["report_id", "feature"])
    hw = hw[hw.feature != "friendships"]
    S["heldout_reports"] = int(hw.report_id.nunique())
    S["heldout_raw_C"], S["heldout_raw_C0"] = float((hw.C == hw.A).mean()), float((hw.C0 == hw.A).mean())
    S["heldout_C_minus_C0_raw"] = boot_diff(hw, "A", "C", "C0")
    hw["C0s"] = to0(hw.C0, hw.feature)
    S["heldout_raw_C0_unknown912_as0"] = float((hw.C0s == hw.A).mean())
    S["heldout_C_minus_C0_raw_unknown912_as0"] = boot_diff(hw, "A", "C", "C0s")
    S["C0_run1_vs_run2_raw"] = float((hw.C0 == hw.C0b).mean())
    S["C_unknown_where_A_level"] = int(((hw.C == U) & (hw.A != U)).sum())
    S["C0_unknown_where_A_level"] = int(((hw.C0 == U) & (hw.A != U)).sum())
    # Unknown shares
    unk = []
    for f in D.FEAT_KEYS:
        unk.append({"feature": f, "C0_heldout": float((hw[hw.feature == f].C0 == U).mean()) if f != "friendships" else np.nan,
                    "C_heldout": float((hw[hw.feature == f].C == U).mean()) if f != "friendships" else np.nan,
                    "A_heldout": float((hw[hw.feature == f].A == U).mean()) if f != "friendships" else np.nan,
                    "C0_protocol": float((ep[ep.feature == f].C0 == U).mean()),
                    "C_protocol": float((ep[ep.feature == f].C == U).mean())})
    pd.DataFrame(unk).to_csv(OUT / "ablation_unknown.csv", index=False, encoding="utf-8-sig")
    # version baseline: parts 1-3 minus held-out, features 1-12, raw agreement with H (Unknown own category)
    H = D.human_reference("A")
    H = H[H.H.notna() & H.feature.isin(D.FEAT_KEYS[:12])].copy()
    H["H"] = H.H.map(enc)
    H["sub"] = H.part.map(D.subset_of)
    base = H.merge(C, on=["report_id", "feature"]).merge(C0, on=["report_id", "feature"]).merge(V30, on=["report_id", "feature"])
    for x in ["C", "C0", "V30"]:
        a13 = base[base["sub"] == "part1–3"]
        ah = base[base["sub"] == D.HELD]
        S[f"gap_parts13_minus_heldout_{x}"] = float((a13[x] == a13.H).mean() - (ah[x] == ah.H).mean())
        S[f"raw_parts13_{x}"], S[f"raw_heldout_{x}"] = float((a13[x] == a13.H).mean()), float((ah[x] == ah.H).mean())
    d = base.copy()
    d["g"] = np.where(d["sub"] == "part1–3", 1, 0)
    # bootstrap the gap for C0 and the DiD C(v3.3) - C0, resampling reports within each part
    rng = np.random.default_rng(M.SEED)
    parts = {k: {i: g for i, g in d[d.g == k].groupby("report_id")} for k in (0, 1)}
    gaps = {"C0": [], "C": [], "did_C_vs_C0": []}
    for _ in range(M.N_BOOT):
        bb = {k: pd.concat([parts[k][i] for i in rng.choice(list(parts[k]), len(parts[k]))]) for k in (0, 1)}
        g = {x: (bb[1][x] == bb[1].H).mean() - (bb[0][x] == bb[0].H).mean() for x in ["C", "C0"]}
        gaps["C0"].append(g["C0"]); gaps["C"].append(g["C"]); gaps["did_C_vs_C0"].append(g["C"] - g["C0"])
    for k, v in gaps.items():
        S[f"gap_ci_{k}"] = [float(x) for x in np.percentile(v, [2.5, 97.5])]
    S["did_C_vs_C0_point"] = S["gap_parts13_minus_heldout_C"] - S["gap_parts13_minus_heldout_C0"]
    (OUT / "ablation_summary.json").write_text(json.dumps(S, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(S, ensure_ascii=False, indent=1))
    print(pd.DataFrame(unk).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
