"""RQ1 for method L (local open LLM) on the 45 held-out reports, same metrics as for C (ars_revision_checks.py).

Per feature: kw(L,A), kw(L,B), kw(C,A), kw(A,B); symmetric contrast mean(kw(L,A), kw(L,B)) - kw(A,B);
kw(L,A) - kw(C,A) and kw(L,A) - kw(R,A); cluster bootstrap over reports (same N_BOOT and seed);
raw agreement with A on features 1-12 and 1-15; share of Unknown cells. Aggregates only.

    H_SET=75 C_LABELS=v33 python -I -X utf8 evaluation/rq1_local_llm.py qwen3.5_9b
Output: results/local_llm/<model>/rq1_L.csv, rq1_L_summary_ru.md
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import metrics as M  # noqa: E402
from run_eval import enc  # noqa: E402
from ars_revision_checks import wide, kw  # noqa: E402

assert D.H_SET == "75" and D.C_LABELS in ("v33", "api")
SUF = "_api" if D.C_LABELS == "api" else ""  # C = API run (main text) or chat v3.3 labels
MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3.5_9b"
OUT = D.ROOT / "results" / "local_llm" / MODEL
FEATS = [f for f, _, _ in D.FEATURES if f != "friendships"]


def load_L():
    lab = json.loads((OUT / "labels.json").read_text(encoding="utf-8"))
    rows = [{"report_id": str(rid), "feature": D.FEAT_KEYS[int(k) - 1], "L": enc(D.norm_value(v))}
            for rid, d in lab.items() for k, v in d.items()]
    return pd.DataFrame(rows)


def stats(g, cats):
    return {"LA": kw(g.A, g.L, cats), "LB": kw(g.B, g.L, cats), "CA": kw(g.A, g.C, cats),
            "AB": kw(g.A, g.B, cats), "RA": kw(g.A, g.R, cats)}


def pct(v):
    v = pd.Series(v).dropna()
    return tuple(np.percentile(v, [2.5, 97.5])) if len(v) else (np.nan, np.nan)


def main(n_boot=M.N_BOOT, seed=M.SEED):
    w = wide().merge(load_L(), on=["report_id", "feature"], how="inner")
    n_rep = w.report_id.nunique()
    rows = []
    for f in FEATS:
        g = w[w.feature == f]
        if g.empty:  # e.g. guideline v3.0 has features 1-12 only
            continue
        cats = D.SCALE[f]
        groups = [x for _, x in g.groupby("report_id")]
        s = stats(g, cats)
        rng = np.random.default_rng(seed)
        bs = pd.DataFrame([stats(pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))]), cats)
                           for _ in range(n_boot)])
        r = {"feature": f, "n_reports": len(groups)}
        for k in ["LA", "LB", "CA", "AB", "RA"]:
            r[f"kw_{k}"] = s[k]
        con = {"meanL_minus_AB": ((bs.LA + bs.LB) / 2 - bs.AB, (s["LA"] + s["LB"]) / 2 - s["AB"]),
               "L_minus_C_vsA": (bs.LA - bs.CA, s["LA"] - s["CA"]),
               "L_minus_R_vsA": (bs.LA - bs.RA, s["LA"] - s["RA"])}
        for k, (b, p) in con.items():
            r[k] = p
            r[k + "_lo"], r[k + "_hi"] = pct(b)
        r["L_unknown_share"] = float((g.L == M.UNK).mean())
        r["A_unknown_share"] = float((g.A == M.UNK).mean())
        rows.append(r)
    T = pd.DataFrame(rows)
    T.to_csv(OUT / f"rq1_L{SUF}.csv", index=False, encoding="utf-8-sig")

    def raw(sub, who):
        x = w[w.feature.isin(sub)]
        return float((x[who] == x.A).mean())
    f12, f15 = D.FEAT_KEYS[:12], D.FEAT_KEYS
    f2 = lambda x: "—" if pd.isna(x) else f"{x:.2f}"
    s = [f"# RQ1: метод L ({MODEL}, локально) на отложенных отчётах (сгенерировано evaluation/rq1_local_llm.py)\n",
         f"Отчётов: {n_rep}. Эталон A и B; κw на известных парах; CI — кластерный бутстрап по отчётам "
         f"({n_boot}, seed {seed}). Только агрегаты.\n",
         "Сырое согласие с A (все ячейки, вкл. «Неизвестно»):\n",
         "| | признаки 1–12 | признаки 1–15 |", "|---|---|---|"]
    for who in ["L", "C", "R", "B"]:
        s.append(f"| {who} | {f2(raw(f12, who))} | {f2(raw(f15, who))} |")
    s += ["\n| Признак | κw L–A | κw C–A | κw R–A | κw A–B | L − эксперты [95% CI] | L − C (против A) [95% CI] | доля Unknown L / A |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in T.iterrows():
        s.append(f"| {r.feature} | {f2(r.kw_LA)} | {f2(r.kw_CA)} | {f2(r.kw_RA)} | {f2(r.kw_AB)} | "
                 f"{f2(r.meanL_minus_AB)} [{f2(r.meanL_minus_AB_lo)}, {f2(r.meanL_minus_AB_hi)}] | "
                 f"{f2(r.L_minus_C_vsA)} [{f2(r.L_minus_C_vsA_lo)}, {f2(r.L_minus_C_vsA_hi)}] | "
                 f"{f2(r.L_unknown_share)} / {f2(r.A_unknown_share)} |")
    low = T[T.meanL_minus_AB_hi < 0].feature.tolist()
    worseC = T[T.L_minus_C_vsA_hi < 0].feature.tolist()
    s.append(f"\nL надёжно ниже согласия экспертов (верхняя граница CI < 0): {len(low)} из {len(T)} — {', '.join(low) or 'нет'}.")
    s.append(f"L надёжно ниже C (против A): {len(worseC)} из {len(T)} — {', '.join(worseC) or 'нет'}.")
    (OUT / f"rq1_L{SUF}_summary_ru.md").write_text("\n".join(s), encoding="utf-8")
    print("\n".join(s))


if __name__ == "__main__":
    main()
