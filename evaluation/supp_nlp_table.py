"""Supplement table S2e: per-feature kappa_w with expert A for C, R, distilled models D and the open-weight LLM.

Run after nlp_distill.py and rq1_local_llm.py for nlp_tfidf, nlp_tfidf_f1, nlp_rubert, qwen3.5_9b.
    python -I -X utf8 evaluation/supp_nlp_table.py   -> results/local_llm/supp_nlp_table.md (aggregates only)
"""
import csv
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "local_llm"
M = [("nlp_tfidf", "TF-IDF"), ("nlp_tfidf_f1", "TF-IDF (macro-F1, post hoc)"), ("nlp_rubert", "ruBERT-tiny2"), ("qwen3.5_9b", "Qwen 3.5 9B")]
T = {m: {r["feature"]: r for r in csv.DictReader(open(ROOT / m / "rq1_L_api.csv", encoding="utf-8-sig"))} for m, _ in M}
feats = list(T["nlp_tfidf"])
f = lambda x: f"{float(x):.2f}"
head = "| Feature | C | R | " + " | ".join(n for _, n in M) + " | A–B |"
lines = [head, "|" + "---|" * (len(M) + 4)]
for k in feats:
    r0 = T["nlp_tfidf"][k]
    lines.append(f"| {k} | {f(r0['kw_CA'])} | {f(r0['kw_RA'])} | " + " | ".join(f(T[m][k]["kw_LA"]) for m, _ in M) + f" | {f(r0['kw_AB'])} |")
med = lambda col, m="nlp_tfidf": st.median(float(T[m][k][col]) for k in feats)
lines.append(f"| **median** | {med('kw_CA'):.2f} | {med('kw_RA'):.2f} | " + " | ".join(f"{med('kw_LA', m):.2f}" for m, _ in M) + f" | {med('kw_AB'):.2f} |")
below = {m: sum(float(T[m][k]["meanL_minus_AB_hi"]) < 0 for k in feats) for m, _ in M}
lines.append("")
lines.append("Reliably below expert agreement (upper CI bound of mean(κw vs A, κw vs B) − κw A–B < 0): " +
             "; ".join(f"{n} {below[m]} of {len(feats)}" for m, n in M) + ".")
belowc = {m: sum(float(T[m][k]["L_minus_C_vsA_hi"]) < 0 for k in feats) for m, _ in M}
lines.append("Reliably below C against A (upper CI bound of κw(model, A) − κw(C, A) < 0): " + "; ".join(f"{n} {belowc[m]} of {len(feats)}" for m, n in M) + ".")
out = "\n".join(lines)
(ROOT / "supp_nlp_table.md").write_text(out, encoding="utf-8")
print(out)
