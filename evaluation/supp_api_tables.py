"""Supplement tables (S2, S3, S5, S6, S7, S8, S12, S13) for the API relabelling, as markdown (aggregates only).

    H_SET=75 C_LABELS=api python -I -X utf8 evaluation/supp_api_tables.py
Reads results/api_h75/*.csv (produced by run_eval.py, ars_revision_checks.py, rq1_api_summary.py) and
writes results/api_h75/supplement_tables_api.md, one block per table, headed "### <id>".
"""
import json, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import ars_revision_checks as X  # noqa: E402

ROOT = D.ROOT
R = ROOT / "results" / "api_h75"
NAME = {"eye_contact": "Eye contact", "response_to_name": "Response to name", "pointing": "Pointing",
        "showing": "Showing", "ja_initiation": "Initiation of JA", "ja_response": "Response to JA",
        "pretend_play": "Pretend play", "friendships": "Friendships", "movements_mannerisms": "Mannerisms",
        "interests": "Repetitive interests", "sensory": "Sensory interest", "anxiety": "Anxiety",
        "intonation": "Intonation", "gestures": "Non-pointing gestures", "shared_enjoyment": "Shared enjoyment"}
SHORT = {"response_to_name": "Resp. to name", "ja_initiation": "Init. of JA", "ja_response": "Resp. to JA",
         "interests": "Rep. interests", "sensory": "Sensory int.", "gestures": "Gestures",
         "shared_enjoyment": "Shared enjoym."}


def n2(v):
    if pd.isna(v):
        return "—"
    s = f"{v:.2f}"
    if s in ("-0.00", "0.00") and v != 0:
        s = f"{v:.1g}"  # keep the sign and size of bounds that round to zero
    if s == "-0.00":
        s = "0.00"
    return s.replace("-", "−")


def ci(v, lo, hi):
    return f"{n2(v)} [{n2(lo)}, {n2(hi)}]"


def bal(s):
    return str(s).replace("Н:", "U:") if isinstance(s, str) else "—"


def p3(p):
    if pd.isna(p):
        return "—"
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def ph(p):
    if pd.isna(p):
        return "—"
    return "< 0.01" if p < 0.01 else f"{p:.3f}"


out = []
A = pd.read_csv(R / "a_text_extraction.csv")
ORDER = D.FEAT_KEYS

# S2 pooled (A, all 74/75 reports)
t = A[(A.ref_variant == "A") & (A.subset == "все") & (A.module == "все")].set_index("feature").loc[ORDER]
out += ["### S2-pooled", "| Feature | n | Balance | Raw C | Raw R | C: P / R | C: F1 [CI] | R: P / R | R: F1 [CI] |",
        "|---|---|---|---|---|---|---|---|---|"]
for f, r in t.iterrows():
    rare = " ⚠" if isinstance(r.rare_flag, str) else ""
    if f == "friendships":
        out.append(f"| Friendships ⚠ | {r.n_reports} | known values < 10; U:{bal(r.ref_balance).split('U:')[-1]} | "
                   f"{ci(r.C_raw_agree, r.C_raw_agree_lo, r.C_raw_agree_hi)} | {ci(r.R_raw_agree, r.R_raw_agree_lo, r.R_raw_agree_hi)} | — | — | — | — |")
        continue
    out.append(f"| {NAME[f]}{rare} | {r.n_reports} | {bal(r.ref_balance)} | {ci(r.C_raw_agree, r.C_raw_agree_lo, r.C_raw_agree_hi)} | "
               f"{ci(r.R_raw_agree, r.R_raw_agree_lo, r.R_raw_agree_hi)} | {n2(r.C_precision)} / {n2(r.C_recall)} | "
               f"{ci(r.C_f1, r.C_f1_lo, r.C_f1_hi)} | {n2(r.R_precision)} / {n2(r.R_recall)} | {ci(r.R_f1, r.R_f1_lo, r.R_f1_hi)} |")

# S2 held-out (A)
t = A[(A.ref_variant == "A") & (A.subset == "held-out") & (A.module == "все")].set_index("feature").loc[ORDER]
out += ["", "### S2-held", "| Feature | κw C | κw R | Δκw | F1 C/R |", "|---|---|---|---|---|"]
for f, r in t.iterrows():
    if f == "friendships":
        continue
    out.append(f"| {NAME[f]} | {ci(r.C_kappa_w, r.C_kappa_w_lo, r.C_kappa_w_hi)} | {ci(r.R_kappa_w, r.R_kappa_w_lo, r.R_kappa_w_hi)} | "
               f"{ci(r.diff_kappa_w, r.diff_kappa_w_lo, r.diff_kappa_w_hi)} | {n2(r.C_f1)}/{n2(r.R_f1)} |")
t13 = A[(A.ref_variant == "A") & (A.subset == "part1–3") & (A.module == "все")].set_index("feature")
r = t13.loc["ja_initiation"]
out.append(f"\nS2-held-note: batches 1–3 initiation of JA C κw {ci(r.C_kappa_w, r.C_kappa_w_lo, r.C_kappa_w_hi)}")

# S3 (B)
for sub in ["все", "held-out"]:
    t = A[(A.ref_variant == "B") & (A.subset == sub) & (A.module == "все")].set_index("feature").loc[ORDER]
    ex = [NAME[f] for f, r in t.iterrows() if r.diff_kappa_w_lo > 0]
    out.append(f"\nS3 {sub}: C>R (CI>0) under B: {', '.join(ex)}")
    if sub == "все":
        for f in ["eye_contact", "pretend_play", "shared_enjoyment", "ja_initiation", "sensory"]:
            r = t.loc[f]
            out.append(f"S3 pooled {NAME[f]}: C {ci(r.C_kappa_w, r.C_kappa_w_lo, r.C_kappa_w_hi)}; R {ci(r.R_kappa_w, r.R_kappa_w_lo, r.R_kappa_w_hi)}; Δ {ci(r.diff_kappa_w, r.diff_kappa_w_lo, r.diff_kappa_w_hi)}")

# S5 within one level (A, all reports)
t = A[(A.ref_variant == "A") & (A.subset == "все") & (A.module == "все")].set_index("feature").loc[ORDER]
out += ["", "### S5", "| Feature | C exact | C ±1 | C ±1 chance | R exact | R ±1 | R ±1 chance |", "|---|---|---|---|---|---|---|"]
for f, r in t.iterrows():
    if f == "friendships":
        continue
    out.append(f"| {NAME[f]} | {n2(r.C_exact_known)} | {n2(r.C_within1)} | {n2(r.C_within1_chance)} | {n2(r.R_exact_known)} | {n2(r.R_within1)} | {n2(r.R_within1_chance)} |")
E = pd.read_csv(R / "c_end_to_end.csv")
e = E[(E.subset == "все 30") & (E.module == "все")].set_index("feature")
out += ["", "### S5-protocols", "| Feature | C exact | C ±1 | C ±1 chance |", "|---|---|---|---|"]
for f in ["pretend_play", "ja_initiation", "interests"]:
    r = e.loc[f]
    out.append(f"| {NAME[f]} | {n2(r.C_exact_known)} | {n2(r.C_within1)} | {n2(r.C_within1_chance)} |")

# S6 disagreements
T = pd.read_csv(R / "error_types.csv")
out += ["", "### S6", "| Comparison | Cells | Disagreements | Method U, ref. level | Method level, ref. U | Missed | False | Higher | Lower |",
        "|---|---|---|---|---|---|---|---|---|"]
for lab, key in [("C vs H", "a) C vs H (part4=A)"), ("R vs H", "a) R vs H (part4=A)"), ("C vs P", "c) C vs P"), ("R vs P", "c) R vs P")]:
    g = T[T.comparison == key].sum(numeric_only=True)
    out.append(f"| {lab} | {int(g.n_cells):,} | {int(g.n_errors)} | {int(g.missed_mention)} | {int(g.extra_mention)} | "
               f"{int(g.missed_difficulty)} | {int(g.false_difficulty)} | {int(g.severity_higher)} | {int(g.severity_lower)} |")
for key in ["c) C vs P", "a) C vs H (part4=A)"]:
    g = T[T.comparison == key].set_index("feature")
    for f in ["pretend_play", "interests", "ja_initiation", "anxiety", "eye_contact"]:
        if f in g.index:
            r = g.loc[f]
            out.append(f"S6 {key} {f}: n={r.n_errors} below(missed+lower)={r.missed_difficulty + r.severity_lower} "
                       f"above(false+higher)={r.false_difficulty + r.severity_higher} false={r.false_difficulty}")

# S7 API runs
def load(run):
    d = {}
    for l in (ROOT / "stageA" / "claude" / "api_v33" / run / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        x = json.loads(l)
        if "labels" in x:
            d[x["report_id"]] = x["labels"]
    return d
r1, r2 = load("run1"), load("run2")
ids = sorted(r2)
out += ["", "### S7-api", "| Feature | Raw agreement | κw | Known pairs |", "|---|---|---|---|"]
tot = 0
for i, f in enumerate(ORDER, 1):
    x = [D.norm_value(r1[j][str(i)]) for j in ids]
    y = [D.norm_value(r2[j][str(i)]) for j in ids]
    same = np.mean([a == b for a, b in zip(x, y)])
    tot += sum(a == b for a, b in zip(x, y))
    xe, ye = np.array([X.enc(v) for v in x]), np.array([X.enc(v) for v in y])
    kn = int(((xe != X.M.UNK) & (ye != X.M.UNK)).sum())
    kwv = X.kw(xe, ye, D.SCALE[f]) if kn >= 10 else np.nan
    out.append(f"| {NAME[f]} | {n2(same)} | {n2(kwv) if kn >= 10 else '— (known pairs < 10)'} | {kn} |")
out.append(f"S7 total: {tot}/{len(ids) * 15} = {tot / (len(ids) * 15):.3f}")

# S8a / S8b
out += ["", "### S8a", "| Feature | n | κw C | κw R | Δκw | Raw C/R |", "|---|---|---|---|---|---|"]
for f in ORDER:
    if f == "friendships":
        continue
    r = e.loc[f]
    rare = " ⚠" if isinstance(r.rare_flag, str) else ""
    nm = SHORT.get(f, NAME[f])
    out.append(f"| {nm}{rare} | {r.n_reports} | {ci(r.C_kappa_w, r.C_kappa_w_lo, r.C_kappa_w_hi)} | {ci(r.R_kappa_w, r.R_kappa_w_lo, r.R_kappa_w_hi)} | "
               f"{ci(r.diff_kappa_w, r.diff_kappa_w_lo, r.diff_kappa_w_hi)} | {n2(r.C_raw_agree)}/{n2(r.R_raw_agree)} |")
out += ["", "### S8b", "| Feature | n | Protocol balance | F1 C | F1 R |", "|---|---|---|---|---|"]
for f in ORDER:
    if f == "friendships":
        continue
    r = e.loc[f]
    rare = " ⚠" if isinstance(r.rare_flag, str) else ""
    out.append(f"| {NAME[f]}{rare} | {r.n_reports} | {bal(r.ref_balance)} | {n2(r.C_f1)} | {n2(r.R_f1)} |")
ex = [NAME[f] for f, r in e.iterrows() if r.diff_kappa_w_lo > 0]
out.append(f"S8 C>R all30: {', '.join(ex)}")
e2 = E[(E.subset == "без «Проверить»") & (E.module == "все")].set_index("feature")
ex = [NAME[f] for f, r in e2.iterrows() if r.diff_kappa_w_lo > 0]
out.append(f"S8 C>R without flagged: {', '.join(ex)}")
for f in ["response_to_name", "pointing", "showing", "ja_response", "ja_initiation", "pretend_play", "interests", "movements_mannerisms", "sensory"]:
    r = e2.loc[f]
    out.append(f"S8 w/o flagged {f}: C {n2(r.C_kappa_w)}; Δ {ci(r.diff_kappa_w, r.diff_kappa_w_lo, r.diff_kappa_w_hi)}")

# S12a / S12b
S = pd.read_csv(R / "ars_rq1_checks.csv").set_index("feature")
def balfmt(s):
    return s.replace("; ", "; ").replace("U:", "U:")
out += ["", "### S12a", "| Feature | Balance A | Balance B | C–A: disagreements / known pairs | C–B: disagreements / known pairs |", "|---|---|---|---|---|"]
for f, r in S.iterrows():
    out.append(f"| {NAME[f]} | {r.balance_A} | {r.balance_B} | {r.C_A_disagreements} / {r.C_A_known_pairs} | {r.C_B_disagreements} / {r.C_B_known_pairs} |")
def kcell(v, lo, hi, dis, n):
    return f"1.00 (0 of {n})" if dis == 0 else ci(v, lo, hi)
out += ["", "### S12b", "| Feature | κw C–A | κw C–B | κw A–B | (C–A) − (B–A) | (C–B) − (A–B) | Symmetric |", "|---|---|---|---|---|---|---|"]
for f, r in S.iterrows():
    out.append(f"| {NAME[f]} | {kcell(r.kw_C_A, r.kw_C_A_lo, r.kw_C_A_hi, r.C_A_disagreements, r.C_A_known_pairs)} | "
               f"{kcell(r.kw_C_B, r.kw_C_B_lo, r.kw_C_B_hi, r.C_B_disagreements, r.C_B_known_pairs)} | {ci(r.kw_A_B, r.kw_A_B_lo, r.kw_A_B_hi)} | "
               f"{ci(r.C_A_minus_B_A, r.C_A_minus_B_A_lo, r.C_A_minus_B_A_hi)} | {ci(r.C_B_minus_A_B, r.C_B_minus_A_B_lo, r.C_B_minus_A_B_hi)} | "
               f"{ci(r.meanC_minus_AB, r.meanC_minus_AB_lo, r.meanC_minus_AB_hi)} |")
out.append("S12 exact: " + "; ".join(f"{f} sym {r.meanC_minus_AB:.4f} [{r.meanC_minus_AB_lo:.4f}, {r.meanC_minus_AB_hi:.4f}] undefA_B {r.kw_A_B_undefined_resamples} undefCA {r.kw_C_A_undefined_resamples} undefCB {r.kw_C_B_undefined_resamples}" for f, r in S.iterrows()))
out.append("S12 margin met (lo > -0.10): " + ", ".join(NAME[f] for f, r in S.iterrows() if r.meanC_minus_AB_lo > -0.10))


# S12 extras: eye-contact PABAK and upper bounds for zero-disagreement cells
w = X.wide()
g = w[w.feature == "eye_contact"]
for a, b in [("C", "A"), ("C", "B"), ("A", "B")]:
    po = (g[a] == g[b]).mean()
    out.append(f"S12 eye PABAK {a}-{b}: raw {po:.2f} PABAK {2 * po - 1:.2f} n {len(g)}")
for f, r in S.iterrows():
    for k in ["A", "B"]:
        if r[f"C_{k}_disagreements"] == 0:
            n = r[f"C_{k}_known_pairs"]
            out.append(f"S12 upper bound {f} C-{k} 0/{n}: {1 - 0.05 ** (1 / n):.3f}")

# S13
out += ["", "### S13", "| Feature | κw C–A, batch 5 | κw R–A, batch 5 | Δκw C − R, held out | Bootstrap p | Holm-adjusted p |", "|---|---|---|---|---|---|"]
for f, r in S.iterrows():
    c5 = "1.00 (no disagreement)" if r.batch5_kw_C_A == 1 and r.batch5_kw_C_A_lo == 1 else ci(r.batch5_kw_C_A, r.batch5_kw_C_A_lo, r.batch5_kw_C_A_hi)
    r5 = "1.00 (no disagreement)" if r.batch5_kw_R_A == 1 and r.batch5_kw_R_A_lo == 1 else ci(r.batch5_kw_R_A, r.batch5_kw_R_A_lo, r.batch5_kw_R_A_hi)
    d = "0.00 (both 1.00)" if r.kw_C_A == 1 and r.kw_R_A == 1 else ci(r.C_minus_R_vsA, r.C_minus_R_vsA_lo, r.C_minus_R_vsA_hi)
    out.append(f"| {NAME[f]} | {c5} | {r5} | {d} | {p3(r.C_minus_R_p_boot)} | {ph(r.C_minus_R_p_holm)} |")

(R / "supplement_tables_api.md").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))
