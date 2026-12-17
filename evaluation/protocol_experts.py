"""Эксперт (E) по текстам 30 отчётов протокольного набора против кодов протоколов (P);
на тех же ячейках — C и R против P, а также C и R против E.

Запуск из корня:  H_SET=75 C_LABELS=api python -I -X utf8 evaluation/protocol_experts.py
Вход: by_experts30.xlsx (разметка эксперта по текстам, протоколы эксперт не видел; приватный — id отчётов).
Выход — только агрегаты: results/api_h75/protocol_experts.csv, protocol_experts_ru.md.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import metrics as M  # noqa: E402

E_FILE = D.ROOT / "by_experts30.xlsx"
OUT = D.OUT_DIR
RU = {k: ru for k, ru, _ in D.FEATURES}


def enc(v):
    return M.UNK if v == D.U else int(v)


def load_expert():
    df = pd.read_excel(E_FILE, dtype=object)
    df["report_id"] = df["report_id"].astype(str).str.strip()
    df = df.rename(columns=D.RU2KEY)
    df["module_E"] = df["Модуль"].map(D.norm_module)
    long = D._wide_to_long(df, "E")
    return long, df[["report_id", "module_E"]]


def stats(g, ref, pred, feat):
    r, p = g[ref].to_numpy(int), g[pred].to_numpy(int)
    m = M.point_metrics(r, p, D.SCALE[feat])
    return {k: m[k] for k in ("raw_agree", "kappa_w", "exact_known", "n_both_known")}


def direction(g, ref, pred):
    kn = (g[ref] != M.UNK) & (g[pred] != M.UNK) & (g[ref] != g[pred])
    return int((g.loc[kn, pred] > g.loc[kn, ref]).sum()), int((g.loc[kn, pred] < g.loc[kn, ref]).sum())


def main():
    E, modE = load_expert()
    P, _ = D.load_protocols()
    methods = D.load_method("C").merge(D.load_method("R"), on=["report_id", "feature"])
    audit = {
        "E_reports": E["report_id"].nunique(),
        "E_P_same_ids": len(set(E["report_id"]) & set(P["report_id"])),
        "E_empty_cells": int(E["E"].isna().sum()),
        "E_unknown_cells": int((E["E"] == D.U).sum()),
    }
    pm = P.drop_duplicates("report_id")[["report_id", "module"]].merge(modE, on="report_id")
    audit["module_match"] = f"{int((pm.module == pm.module_E).sum())}/{len(pm)}"
    assert audit["E_P_same_ids"] == 30

    # все ячейки E (для C/R vs E) и ячейки, где есть код P
    eall = E[E["E"].notna()].merge(methods, on=["report_id", "feature"], how="left")
    assert eall[["C", "R"]].notna().all().all()
    for c in ["E", "C", "R"]:
        eall[c] = eall[c].map(enc)
    ep = P[P["P"].notna()].merge(E[E["E"].notna()], on=["report_id", "feature"]).merge(methods, on=["report_id", "feature"])
    for c in ["P", "E", "C", "R"]:
        ep[c] = ep[c].map(enc)
    audit["cells_E_vs_P"] = len(ep)
    audit["cells_P_total_nonnull"] = int(P["P"].notna().sum())

    rows = []
    for subset, d in [("все 30", ep), ("без «Проверить»", ep[~ep["flagged"]])]:
        for feat in D.FEAT_KEYS + ["__all__"]:
            g = d if feat == "__all__" else d[d.feature == feat]
            if g.empty:
                continue
            row = {"subset": subset, "feature": feat, "feature_ru": RU.get(feat, "все признаки"),
                   "n_reports": g.report_id.nunique(), "n_cells": len(g),
                   "P_U": int((g.P == M.UNK).sum()), "E_U": int((g.E == M.UNK).sum()), "C_U": int((g.C == M.UNK).sum())}
            for name in ["E", "C", "R"]:
                if feat == "__all__":
                    row[f"{name}_vs_P_raw"] = float((g[name] == g.P).mean())
                    kn = (g[name] != M.UNK) & (g.P != M.UNK)
                    row[f"{name}_vs_P_exact_known"] = float((g.loc[kn, name] == g.loc[kn, "P"]).mean())
                else:
                    s = stats(g, "P", name, feat)
                    row[f"{name}_vs_P_raw"] = s["raw_agree"]
                    row[f"{name}_vs_P_kw"] = s["kappa_w"]
                    row[f"{name}_vs_P_exact_known"] = s["exact_known"]
                up, down = direction(g, "P", name)
                row[f"{name}_above_P"], row[f"{name}_below_P"] = up, down
            if feat != "__all__" and row["n_reports"] >= 10:
                bs = M.bootstrap(g.report_id.to_numpy(), g.P.to_numpy(int),
                                 {"C": g.C.to_numpy(int), "E": g.E.to_numpy(int)}, D.SCALE[feat])
                row["E_kw_lo"], row["E_kw_hi"] = bs["E"]["kappa_w"]
                row["C_minus_E_kw_lo"], row["C_minus_E_kw_hi"] = bs["diff"]["kappa_w"]
                row["C_minus_E_raw_lo"], row["C_minus_E_raw_hi"] = bs["diff"]["raw_agree"]
            rows.append(row)
    T = pd.DataFrame(rows)

    # общая доля совпадений (все признаки): CI для E, C и разности C−E против P; C/R против E
    def pooled(d, ref, a, b):
        bs = M.bootstrap(d.report_id.to_numpy(), d[ref].to_numpy(int),
                         {a: d[a].to_numpy(int), b: d[b].to_numpy(int)}, [0, 1, 2, 3])
        return {f"{a}": bs[a]["raw_agree"], f"{b}": bs[b]["raw_agree"], f"{a}-{b}": bs["diff"]["raw_agree"]}
    audit["pooled_vs_P_CI"] = pooled(ep, "P", "C", "E")
    audit["pooled_vs_P_CI_noflag"] = pooled(ep[~ep["flagged"]], "P", "C", "E")
    audit["pooled_vs_E_CI"] = pooled(eall, "E", "C", "R")

    # C и R против E (все ячейки эксперта, 15 признаков)
    rows2 = []
    for feat in D.FEAT_KEYS + ["__all__"]:
        g = eall if feat == "__all__" else eall[eall.feature == feat]
        row = {"feature": feat, "feature_ru": RU.get(feat, "все признаки"), "n_cells": len(g)}
        for name in ["C", "R"]:
            row[f"{name}_vs_E_raw"] = float((g[name] == g.E).mean())
            if feat != "__all__":
                row[f"{name}_vs_E_kw"] = stats(g, "E", name, feat)["kappa_w"]
        rows2.append(row)
    T2 = pd.DataFrame(rows2)

    OUT.mkdir(parents=True, exist_ok=True)
    T.to_csv(OUT / "protocol_experts.csv", index=False, encoding="utf-8-sig")
    T2.to_csv(OUT / "protocol_experts_C_vs_E.csv", index=False, encoding="utf-8-sig")

    f = lambda x: "—" if pd.isna(x) else f"{x:.2f}"  # noqa: E731
    L = ["# Эксперт по текстам vs коды протоколов (30 отчётов)", "",
         f"Аудит: {audit}", ""]
    for subset in T.subset.unique():
        L += [f"## {subset}", "",
              "| Признак | ячеек | U: P/E/C | κw E–P [95% CI] | κw C–P | κw R–P | C−E κw [95% CI] | raw E/C/R | E выше/ниже P | C выше/ниже P |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for _, r in T[T.subset == subset].iterrows():
            L.append(f"| {r.feature_ru} | {r.n_cells} | {r.P_U}/{r.E_U}/{r.C_U} | "
                     f"{f(r.get('E_vs_P_kw'))} [{f(r.get('E_kw_lo'))}, {f(r.get('E_kw_hi'))}] | "
                     f"{f(r.get('C_vs_P_kw'))} | {f(r.get('R_vs_P_kw'))} | "
                     f"{f(r.get('C_vs_P_kw') - r.get('E_vs_P_kw') if pd.notna(r.get('C_vs_P_kw')) and pd.notna(r.get('E_vs_P_kw')) else np.nan)} "
                     f"[{f(r.get('C_minus_E_kw_lo'))}, {f(r.get('C_minus_E_kw_hi'))}] | "
                     f"{f(r.E_vs_P_raw)}/{f(r.C_vs_P_raw)}/{f(r.R_vs_P_raw)} | {r.E_above_P}/{r.E_below_P} | {r.C_above_P}/{r.C_below_P} |")
        L.append("")
    L += ["## C и R против эксперта (все ячейки, 30 отчётов)", "", "| Признак | ячеек | raw C | κw C | raw R | κw R |", "|---|---|---|---|---|---|"]
    for _, r in T2.iterrows():
        L.append(f"| {r.feature_ru} | {r.n_cells} | {f(r.C_vs_E_raw)} | {f(r.get('C_vs_E_kw'))} | {f(r.R_vs_E_raw)} | {f(r.get('R_vs_E_kw'))} |")
    (OUT / "protocol_experts_ru.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
