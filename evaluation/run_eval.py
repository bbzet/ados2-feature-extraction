"""Этап 2: оценка. Запуск из корня проекта:  python evaluation/run_eval.py

Сравнения (никогда не сводятся в одну «точность»):
  a) C vs H и R vs H — извлечение из текста (эталон H: part1–3 + part4 разметчика A или B);
     + согласие разметчиков A vs B на part4;
  c) C vs P и R vs P — сквозное сравнение с протоколами ADOS-2.
  b) H vs P не считается: H и P не пересекаются по отчётам (проверяется ниже).
Выход — только агрегаты, без идентификаторов отчётов и текстов: results/*.csv, results/summary_ru.md.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import metrics as M  # noqa: E402

OUT = D.OUT_DIR
OUT.mkdir(parents=True, exist_ok=True)
MIN_REPORTS_FOR_CI = 10


def enc(v):
    return M.UNK if v == D.U else int(v)


def evaluate(df, ref_col, pred_cols, group_cols):
    """df: ячейки с непустыми ref и pred (закодированы). Строка результата на группу × признак."""
    rows = []
    for keys, g in df.groupby(group_cols + ["feature"], sort=False):
        keys = keys if isinstance(keys, tuple) else (keys,)
        feat = keys[-1]
        cats = D.SCALE[feat]
        ref = g[ref_col].to_numpy(int)
        row = dict(zip(group_cols + ["feature"], keys))
        row["feature_ru"] = dict((k, ru) for k, ru, _ in D.FEATURES)[feat]
        row["n_reports"] = g["report_id"].nunique()
        row["n_cells"] = len(g)
        row["ref_balance"] = M.balance(ref)
        row["rare_flag"] = M.rare_flag(ref)
        preds = {p: g[p].to_numpy(int) for p in pred_cols}
        for p, arr in preds.items():
            for k, v in M.point_metrics(ref, arr, cats).items():
                if k != "n_cells":
                    row[f"{p}_{k}"] = v
        if row["n_reports"] >= MIN_REPORTS_FOR_CI:
            bs = M.bootstrap(g["report_id"].to_numpy(), ref, preds, cats)
            for p in pred_cols:
                for k in M.BOOT_KEYS:
                    row[f"{p}_{k}_lo"], row[f"{p}_{k}_hi"] = bs[p][k]
            if "diff" in bs:
                for k in M.BOOT_KEYS:
                    row[f"diff_{k}"] = row[f"{pred_cols[0]}_{k}"] - row[f"{pred_cols[1]}_{k}"]
                    row[f"diff_{k}_lo"], row[f"diff_{k}_hi"] = bs["diff"][k]
        rows.append(row)
    return pd.DataFrame(rows)


def with_all(df, col, label="все"):
    a = df.copy(); a[col] = label
    return pd.concat([a, df], ignore_index=True)


def main():
    audit = {}
    C, R = D.load_method("C"), D.load_method("R")
    methods = C.merge(R, on=["report_id", "feature"], how="inner")
    assert methods[["C", "R"]].notna().all().all(), "пустые метки у C/R"
    sets = D.load_c_sets()

    # ---------- a) извлечение из текста ----------
    a_tables = []
    for variant in ["A", "B"]:
        H = D.human_reference(variant)
        audit[f"H_{variant}_cells_blank_excluded"] = int(H["H"].isna().sum())
        H = H[H["H"].notna()]
        df = H.merge(methods, on=["report_id", "feature"], how="left")
        assert df[["C", "R"]].notna().all().all(), "нет меток C/R для части отчётов H"
        for c in ["H", "C", "R"]:
            df[c] = df[c].map(enc)
        df["subset"] = df["part"].map(D.subset_of)
        df["ref_variant"] = variant
        audit[f"H_{variant}_reports"] = int(df["report_id"].nunique())
        audit[f"H_{variant}_sets"] = pd.Series([sets[i] for i in df["report_id"].unique()]).value_counts().to_dict()
        d2 = with_all(with_all(df, "subset", "все"), "module", "все")
        d2 = d2.drop_duplicates(["report_id", "feature", "subset", "module"])
        a_tables.append(evaluate(d2, "H", ["C", "R"], ["ref_variant", "subset", "module"]))
    A = pd.concat(a_tables, ignore_index=True)
    A.to_csv(OUT / "a_text_extraction.csv", index=False, encoding="utf-8-sig")

    # ---------- согласие разметчиков на part4 ----------
    held_parts = [p[:-2] for p in D.HUMAN_FILES if p.endswith("_A") and p.startswith(D.HELD_PREFIXES)]
    iaa_all = []
    for hp in held_parts:
        ha, hb = D.load_human(f"{hp}_A"), D.load_human(f"{hp}_B")
        x = ha.merge(hb[["report_id", "feature", "H"]], on=["report_id", "feature"], suffixes=("_A", "_B"))
        iaa_all.append(x[x["H_A"].notna() & x["H_B"].notna()])
    iaa = pd.concat(iaa_all, ignore_index=True)
    for c in ["H_A", "H_B"]:
        iaa[c] = iaa[c].map(enc)
    iaa["pair"] = "A vs B"
    iaa = with_all(iaa.rename(columns={"part": "iaa_part"}).assign(iaa_part=lambda d: d.iaa_part.str[:5]), "iaa_part", "все")
    if len(held_parts) == 1:
        iaa = iaa[iaa.iaa_part == "все"]
    IAA = evaluate(iaa.drop_duplicates(["report_id", "feature", "iaa_part"]), "H_A", ["H_B"], ["pair", "iaa_part"])
    IAA.to_csv(OUT / "iaa_part4.csv", index=False, encoding="utf-8-sig")

    # ---------- c) сквозное: C/R vs P ----------
    P, p_audit = D.load_protocols()
    audit["P_conversion"] = p_audit
    audit["P_reports"] = int(P["report_id"].nunique())
    audit["P_flagged_reports"] = int(P.loc[P["flagged"], "report_id"].nunique())
    audit["P_sets"] = pd.Series([sets.get(i) for i in P["report_id"].unique()]).value_counts(dropna=False).to_dict()
    audit["H_P_overlap_reports"] = len(set(P["report_id"]) & set(D.human_reference("A")["report_id"]))
    P = P[P["P"].notna()]
    dfp = P.merge(methods, on=["report_id", "feature"], how="left")
    assert dfp[["C", "R"]].notna().all().all(), "нет меток C/R для части протоколов"
    for c in ["P", "C", "R"]:
        dfp[c] = dfp[c].map(enc)
    dfp["subset"] = "все 30"
    sens = dfp[~dfp["flagged"]].copy(); sens["subset"] = "без «Проверить»"
    dc = with_all(pd.concat([dfp, sens], ignore_index=True), "module", "все")
    Ct = evaluate(dc, "P", ["C", "R"], ["subset", "module"])
    Ct.to_csv(OUT / "c_end_to_end.csv", index=False, encoding="utf-8-sig")

    # ---------- проверка привязки к C: part1–3 против part4 ----------
    anchor = anchoring_check()
    anchor.to_csv(OUT / "a_anchoring_check.csv", index=False, encoding="utf-8-sig")

    # ---------- структура ошибок ----------
    err = []
    for variant in ["A", "B"]:
        H = D.human_reference(variant)
        H = H[H["H"].notna()].merge(methods, on=["report_id", "feature"])
        for c in ["H", "C", "R"]:
            H[c] = H[c].map(enc)
        for p in ["C", "R"]:
            err.append(error_types(H, "H", p, f"a) {p} vs H (part4={variant})"))
    for p in ["C", "R"]:
        err.append(error_types(dfp, "P", p, f"c) {p} vs P"))
    E = pd.concat(err, ignore_index=True)
    E.to_csv(OUT / "error_types.csv", index=False, encoding="utf-8-sig")

    (OUT / "data_audit.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    write_summary(A, IAA, Ct, audit, anchor, E)
    print("ok: results/a_text_extraction.csv, iaa_part4.csv, c_end_to_end.csv, data_audit.json, summary_ru.md")


ERROR_TYPES = [
    ("missed_mention", "метод «Н», эталон — уровень"),
    ("extra_mention", "метод — уровень, эталон «Н»"),
    ("missed_difficulty", "метод 0, эталон > 0"),
    ("false_difficulty", "метод > 0, эталон 0"),
    ("severity_higher", "оба > 0, метод выше"),
    ("severity_lower", "оба > 0, метод ниже"),
]


def classify(ref, pred):
    if ref == pred:
        return None
    if pred == M.UNK:
        return "missed_mention"
    if ref == M.UNK:
        return "extra_mention"
    if pred == 0:
        return "missed_difficulty"
    if ref == 0:
        return "false_difficulty"
    return "severity_higher" if pred > ref else "severity_lower"


def error_types(df, ref, pred, label):
    t = df.assign(err=[classify(r, p) for r, p in zip(df[ref], df[pred])])
    t = t[t["err"].notna()]
    out = t.groupby(["feature", "err"]).size().unstack(fill_value=0)
    out = out.reindex(df["feature"].unique(), fill_value=0)
    out.index.name = "feature"
    for k, _ in ERROR_TYPES:
        if k not in out.columns:
            out[k] = 0
    out = out[[k for k, _ in ERROR_TYPES]]
    out["n_errors"] = out.sum(axis=1)
    out["n_cells"] = df.groupby("feature").size().reindex(out.index)
    out = out.reset_index()
    out.insert(0, "comparison", label)
    return out


def anchoring_check(n_boot=M.N_BOOT, seed=M.SEED):
    """Доля полного совпадения C с H (признаки 1–12, все ячейки) в part1–3 и part4;
    разность part1–3 минус part4 с бутстрап-CI (выборки отчётов внутри каждой части независимо)."""
    C = D.load_method("C")
    feats12 = D.FEAT_KEYS[:12]
    rows = []
    rng = np.random.default_rng(seed)

    def cells(parts):
        h = pd.concat([D.load_human(p) for p in parts])
        h = h[h["H"].notna() & h["feature"].isin(feats12)].merge(C, on=["report_id", "feature"])
        h["eq"] = [enc(a) == enc(b) for a, b in zip(h["H"], h["C"])]
        return h

    base = cells(["part1", "part2", "part3"])
    for v in ["A", "B"]:
        p4 = cells([f"{hp}_{v}" for hp in ("part4", "part5") if hp.startswith(D.HELD_PREFIXES)])
        groups = [[g["eq"].to_numpy() for _, g in x.groupby("report_id")] for x in (base, p4)]
        diffs = []
        for _ in range(n_boot):
            m = []
            for gs in groups:
                pick = rng.integers(0, len(gs), len(gs))
                m.append(np.concatenate([gs[i] for i in pick]).mean())
            diffs.append(m[0] - m[1])
        rows.append({"part4_annotator": v,
                     "part1_3_cells": len(base), "part1_3_agree": base["eq"].mean(),
                     "part4_cells": len(p4), "part4_agree": p4["eq"].mean(),
                     "diff": base["eq"].mean() - p4["eq"].mean(),
                     "diff_lo": np.percentile(diffs, 2.5), "diff_hi": np.percentile(diffs, 97.5)})
    return pd.DataFrame(rows)


# ---------- сводка ----------
def f2(x):
    return "—" if pd.isna(x) else f"{x:.2f}"


def ci(r, p, k):
    v, lo, hi = r.get(f"{p}_{k}"), r.get(f"{p}_{k}_lo"), r.get(f"{p}_{k}_hi")
    if pd.isna(v):
        return "—"
    if lo is None or pd.isna(lo):
        return f2(v)
    return f"{f2(v)} [{f2(lo)}; {f2(hi)}]"


def table(df, preds, title):
    lines = [f"\n### {title}\n"]
    hdr = "| Признак | n отч. | эталон (баланс) | " + " | ".join(
        f"{p}: κw | {p}: совп. | {p}: F1 | {p}: Н при изв." for p in preds)
    if len(preds) == 2:
        hdr += " | Δκw C−R |"
    else:
        hdr += " |"
    lines.append(hdr)
    lines.append("|" + "---|" * (3 + 4 * len(preds) + (1 if len(preds) == 2 else 0)))
    for _, r in df.iterrows():
        cells = [r["feature_ru"] + (f" ⚠ {r['rare_flag']}" if r["rare_flag"] else ""), str(r["n_reports"]), r["ref_balance"]]
        for p in preds:
            cells += [ci(r, p, "kappa_w"), ci(r, p, "raw_agree"), ci(r, p, "f1"), str(int(r[f"{p}_ref_known_pred_U"]))]
        if len(preds) == 2:
            cells.append(ci(r, "diff", "kappa_w"))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def table_within(df, preds, title):
    scale = {k: "/".join(map(str, s)) if len(s) == 2 else f"{s[0]}–{s[-1]}" for k, _, s in D.FEATURES}
    lines = [f"\n### {title}\n",
             "| Признак | шкала | " + " | ".join(
                 f"{p}: изв. пар | {p}: точно | {p}: ±1 уровень | {p}: ±1 случайно" for p in preds) + " |",
             "|" + "---|" * (2 + 4 * len(preds))]
    for _, r in df.iterrows():
        cells = [r["feature_ru"] + (" ⚠" if r["rare_flag"] else ""), scale[r["feature"]]]
        for p in preds:
            cells += [str(int(r[f"{p}_n_both_known"])), f2(r[f"{p}_exact_known"]),
                      ci(r, p, "within1"), f2(r[f"{p}_within1_chance"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_summary(A, IAA, Ct, audit, anchor, E):
    s = ["# Этап 2: результаты оценки (сгенерировано evaluation/run_eval.py)\n",
         "Только агрегаты. κw — каппа Коэна с линейными весами (по парам, где уровень известен у обоих); "
         "совп. — доля полного совпадения, «Неизвестно» (Н) — отдельная категория; F1 — бинарно (0 против >0); "
         "«Н при изв.» — число ячеек, где эталон известен, а метод поставил «Неизвестно». "
         f"В скобках — 95% бутстрап-интервал по отчётам ({M.N_BOOT} повторов, seed {M.SEED}); "
         f"для групп < {MIN_REPORTS_FOR_CI} отчётов и при неопределённой метрике интервал не приводится. "
         "⚠ — признак слишком редок для оценки.\n",
         "## Данные\n", "```", json.dumps(audit, ensure_ascii=False, indent=1), "```"]
    s.append("\n## a) Извлечение из текста: C и R против H (part1–3 и part4 объединены)")
    s.append("\nОбъединение обосновано проверкой ниже. Раздельные расчёты по part1–3 и part4 — "
             "results/a_text_extraction.csv (столбец subset).")
    for v in ["A", "B"]:
        t = A[(A.ref_variant == v) & (A.subset == "все") & (A.module == "все")]
        s.append(table(t, ["C", "R"], f"Эталон H: part1–3 + part4 разметчика {v}"))
    s.append("\n### Проверка: отличается ли согласие C с H в part1–3 от слепой part4 (признаки 1–12, все ячейки)\n")
    s.append("| part4 | part1–3: ячеек | part1–3: совп. | part4: ячеек | part4: совп. | разность [95% CI] |")
    s.append("|---|---|---|---|---|---|")
    for _, r in anchor.iterrows():
        s.append(f"| {r.part4_annotator} | {r.part1_3_cells} | {f2(r.part1_3_agree)} | {r.part4_cells} | "
                 f"{f2(r.part4_agree)} | {f2(r['diff'])} [{f2(r.diff_lo)}; {f2(r.diff_hi)}] |")
    s.append("\n## Согласие разметчиков (part4, A против B)")
    for ip, g in IAA.groupby("iaa_part", sort=False):
        s.append(table(g, ["H_B"], f"A — эталон, B — сравниваемый; часть: {ip}"))
    s.append("\n## c) Сквозное: C и R против протоколов P")
    for sub in ["все 30", "без «Проверить»"]:
        t = Ct[(Ct.subset == sub) & (Ct.module == "все")]
        s.append(table(t, ["C", "R"], f"Подвыборка: {sub}"))
    s.append("\n## Вторичная метрика: совпадение в пределах 1 уровня (по признакам)\n")
    s.append("Только пары, где уровень известен у обоих. «точно» — точное совпадение на тех же парах; "
             "«±1 случайно» — ожидаемое значение при независимых метках с теми же частотами уровней. "
             "Для шкалы 0/2 «±1» совпадает с точным совпадением; на шкалах 0–2 промах — только 0↔2. "
             "Сводное число по всем признакам не приводится: шкалы несопоставимы.")
    s.append(table_within(A[(A.ref_variant == "A") & (A.subset == "все") & (A.module == "все")], ["C", "R"],
                          "a) Эталон H (part4 = разметчик A)"))
    s.append(table_within(Ct[(Ct.subset == "все 30") & (Ct.module == "все")], ["C", "R"], "c) Протоколы, все 30"))
    s.append("\n## Структура расхождений (все признаки; по признакам — results/error_types.csv)\n")
    s.append("| Сравнение | ячеек | расхождений | " + " | ".join(ru for _, ru in ERROR_TYPES) + " |")
    s.append("|" + "---|" * (3 + len(ERROR_TYPES)))
    for comp, g in E.groupby("comparison", sort=False):
        s.append(f"| {comp} | {int(g.n_cells.sum())} | {int(g.n_errors.sum())} | "
                 + " | ".join(str(int(g[k].sum())) for k, _ in ERROR_TYPES) + " |")
    s.append("\nПо модулям — в results/a_text_extraction.csv и results/c_end_to_end.csv (столбец module).")
    (OUT / "summary_ru.md").write_text("\n".join(s), encoding="utf-8")


if __name__ == "__main__":
    main()
