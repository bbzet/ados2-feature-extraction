"""RQ1 with the API relabelling (Opus 5.5, guideline v3.3, 2026-12-15) next to the previous labels (v3.3 via chat).

Run after: H_SET=75 C_LABELS=api python -I -X utf8 evaluation/ars_revision_checks.py
    H_SET=75 C_LABELS=api python -I -X utf8 evaluation/rq1_api_summary.py
Output (aggregates only): results/api_h75/rq1_api_summary_ru.md, results/api_h75/rq1_api_vs_chat.csv
Equivalence margin -0.10 for meanC - AB was chosen after the analysis (post hoc) and is reported as such.
"""
import json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import ars_revision_checks as X  # noqa: E402

assert D.H_SET == "75" and D.C_LABELS == "api"
ROOT = D.ROOT
NEW = pd.read_csv(ROOT / "results" / "api_h75" / "ars_rq1_checks.csv")
OLD = pd.read_csv(ROOT / "results" / "v33_h75" / "ars_rq1_checks.csv")
MARGIN = -0.10


def raw(w, a, b):
    return (w[a] == w[b]).mean()


def run_agreement():
    """Run 1 vs run 2 on the 45 held-out reports: same labels, all 15 features."""
    def load(run):
        out = {}
        for l in (ROOT / "stageA" / "claude" / "api_v33" / run / "labels.jsonl").read_text(encoding="utf-8").splitlines():
            r = json.loads(l)
            if "labels" in r:
                out[r["report_id"]] = r["labels"]
        return out
    r1, r2 = load("run1"), load("run2")
    ids = sorted(set(r2))
    rows = []
    for i, k in enumerate(D.FEAT_KEYS, 1):
        x = [D.norm_value(r1[j][str(i)]) for j in ids]
        y = [D.norm_value(r2[j][str(i)]) for j in ids]
        xe, ye = [X.enc(v) for v in x], [X.enc(v) for v in y]
        rows.append({"feature": k, "raw_run1_run2": np.mean([a == b for a, b in zip(x, y)]),
                     "kw_run1_run2": X.kw(xe, ye, D.SCALE[k])})
    t = pd.DataFrame(rows)
    allpairs = np.mean([D.norm_value(r1[j][str(i)]) == D.norm_value(r2[j][str(i)]) for j in ids for i in range(1, 16)])
    return t, allpairs, len(ids)


def main():
    w = X.wide()
    raw_new = {"C–A": raw(w, "C", "A"), "C–B": raw(w, "C", "B"), "A–B": raw(w, "A", "B"), "R–A": raw(w, "R", "A")}
    os.environ["C_LABELS"] = "v33"
    t = pd.DataFrame({"feature": NEW.feature})
    for tag, T in (("chat", OLD), ("api", NEW)):
        T = T.set_index("feature").loc[t.feature]
        t[f"kw_C_A_{tag}"] = T.kw_C_A.values
        t[f"meanC_minus_AB_{tag}"] = T.meanC_minus_AB.values
        t[f"lo_{tag}"] = T.meanC_minus_AB_lo.values
        t[f"hi_{tag}"] = T.meanC_minus_AB_hi.values
        t[f"meets_margin_{tag}"] = T.meanC_minus_AB_lo.values > MARGIN
        t[f"C_minus_R_{tag}"] = T.C_minus_R_vsA.values
        t[f"holm_p_C_minus_R_{tag}"] = T.C_minus_R_p_holm.values
    t["kw_A_B"] = NEW.set_index("feature").loc[t.feature].kw_A_B.values
    t.to_csv(ROOT / "results" / "api_h75" / "rq1_api_vs_chat.csv", index=False, encoding="utf-8-sig")
    ra, allpairs, nrep = run_agreement()

    f = lambda v: "—" if pd.isna(v) else f"{v:.2f}"
    L = ["# RQ1 после переразметки через API (Opus 5.5, v3.3) — 45 отложенных отчётов\n",
         "Граница эквивалентности −0.10 для среднее(κw(C,A), κw(C,B)) − κw(A,B) выбрана после анализа (post hoc).\n",
         "## Доля совпадений, признаки 1–15 (API)\n"]
    L += [f"- {k}: {v:.3f}" for k, v in raw_new.items()]
    L += ["\n## По признакам: прежняя разметка (чат) → новая (API)\n",
          "| признак | κw(C,A) чат | κw(C,A) API | κw(A,B) | контраст чат [95% ДИ] | контраст API [95% ДИ] | граница −0.10: чат / API | C−R API (p Холма) |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in t.iterrows():
        L.append(f"| {r.feature} | {f(r.kw_C_A_chat)} | {f(r.kw_C_A_api)} | {f(r.kw_A_B)} | "
                 f"{f(r.meanC_minus_AB_chat)} [{f(r.lo_chat)}, {f(r.hi_chat)}] | {f(r.meanC_minus_AB_api)} [{f(r.lo_api)}, {f(r.hi_api)}] | "
                 f"{'да' if r.meets_margin_chat else 'нет'} / {'да' if r.meets_margin_api else 'нет'} | "
                 f"{f(r.C_minus_R_api)} ({f(r.holm_p_C_minus_R_api)}) |")
    n_chat, n_api = int(t.meets_margin_chat.sum()), int(t.meets_margin_api.sum())
    sig = t[(t.holm_p_C_minus_R_api < 0.05)]
    L += [f"\nГраница −0.10 выполнена: чат — {n_chat} из {len(t)}, API — {n_api} из {len(t)} признаков.",
          f"C лучше R (p Холма < 0.05, API): {', '.join(sig[sig.C_minus_R_api > 0].feature) or 'нет'}; "
          f"R лучше C: {', '.join(sig[sig.C_minus_R_api < 0].feature) or 'нет'}.",
          f"Нижние границы контраста (API): от {t.lo_api.min():.2f} до {t.lo_api.max():.2f}.\n",
          f"## Согласие двух прогонов API на {nrep} отложенных отчётах\n",
          f"Доля совпадающих меток, все 15 признаков: {allpairs:.3f}.\n",
          "| признак | совпадение | κw |", "|---|---|---|"]
    L += [f"| {r.feature} | {r.raw_run1_run2:.2f} | {f(r.kw_run1_run2)} |" for _, r in ra.iterrows()]
    out = ROOT / "results" / "api_h75" / "rq1_api_summary_ru.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
