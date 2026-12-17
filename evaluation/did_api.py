"""Сравнение версий инструкции одной процедурой (API, 2026-12-15): v3.0 против v3.3, признаки 1–12.

Обе версии размечены через API с одинаковыми настройками (claude-opus-5-5, effort medium, по одному отчёту):
  v3.3 — stageA/claude/api_v33/run1 (основной прогон), v3.0 — stageA/claude/api_v33/v30_val.
Доля полного совпадения с H (Неизвестно — своя категория) на пачках 1–3 и на 45 отложенных (part4/5),
разность «пачки 1–3 минус отложенные» для каждой версии и разность разностей (DiD).
Кластерный бутстрап по отчётам внутри каждой части (2000, seed metrics.SEED). Эталон отложенных — A; проверка — B.

    H_SET=75 C_LABELS=api python -I -X utf8 evaluation/did_api.py
Выход: results/api_h75/did_api.csv, results/api_h75/did_api_ru.md (только агрегаты).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402
import metrics as M  # noqa: E402

FEATS = D.FEAT_KEYS[:12]
OUT = D.OUT_DIR


def load_api(run):
    rows = []
    for line in (D.STAGE / "claude" / "api_v33" / run / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        if "labels" not in x:
            continue
        for i, f in enumerate(FEATS, 1):
            rows.append({"report_id": x["report_id"], "feature": f, "v": D.norm_value(x["labels"][str(i)])})
    return pd.DataFrame(rows)


def enc(v):
    return "U" if v in (None, D.U) else str(int(v))


def build(variant):
    H = D.human_reference(variant)
    H = H[H["H"].notna() & H.feature.isin(FEATS)].copy()
    a = load_api("run1").rename(columns={"v": "C33"})
    b = load_api("v30_val").rename(columns={"v": "C30"})
    df = H.merge(a, on=["report_id", "feature"]).merge(b, on=["report_id", "feature"])
    for c in ["H", "C33", "C30"]:
        df[c] = df[c].map(enc)
    df["subset"] = df["part"].map(D.subset_of)
    return df


def agree(cells, col):
    return float((cells[col] == cells.H).mean())


def analyse(df, label, rng):
    parts = {s: [g for _, g in df[df.subset == s].groupby("report_id")] for s in ["part1–3", D.HELD]}
    def stats(p13, ph):
        c13, ch = pd.concat(p13), pd.concat(ph)
        r = {f"{v}_{k}": agree(c, v) for v in ["C30", "C33"] for k, c in [("p13", c13), ("held", ch)]}
        r["gap30"] = r["C30_p13"] - r["C30_held"]; r["gap33"] = r["C33_p13"] - r["C33_held"]
        r["did"] = r["gap30"] - r["gap33"]
        return r
    point = stats(parts["part1–3"], parts[D.HELD])
    bs = {k: [] for k in ["gap30", "gap33", "did"]}
    for _ in range(M.N_BOOT):
        b13 = [parts["part1–3"][i] for i in rng.integers(0, len(parts["part1–3"]), len(parts["part1–3"]))]
        bh = [parts[D.HELD][i] for i in rng.integers(0, len(parts[D.HELD]), len(parts[D.HELD]))]
        s = stats(b13, bh)
        for k in bs:
            bs[k].append(s[k])
    row = {"reference": label, "cells_p13": len(pd.concat(parts["part1–3"])), "cells_held": len(pd.concat(parts[D.HELD])),
           "reports_p13": len(parts["part1–3"]), "reports_held": len(parts[D.HELD]), **point}
    for k, v in bs.items():
        row[f"{k}_lo"], row[f"{k}_hi"] = np.percentile(v, 2.5), np.percentile(v, 97.5)
    # согласие двух версий между собой (сколько меток изменилось)
    row["C30_vs_C33_same"] = float((df.C30 == df.C33).mean())
    return row


UNCHANGED = ["eye_contact", "response_to_name", "pointing", "showing", "ja_response", "pretend_play", "friendships"]


def variant_u0(df):
    """v3.0 с правилом v3.1 «не описано → 0» для признаков 9–12, применённым после разметки."""
    d = df.copy()
    m = d.feature.isin(FEATS[8:12]) & (d.C30 == "U")
    d.loc[m, "C30"] = "0"
    return d


def main():
    rng = np.random.default_rng(M.SEED)
    rows = []
    for ref in ["A", "B"]:
        df = build(ref)
        rows.append(analyse(df, f"{ref}: признаки 1–12", rng))
        rows.append(analyse(variant_u0(df), f"{ref}: 1–12, v3.0 с «не описано → 0» для 9–12", rng))
        rows.append(analyse(df[df.feature.isin(UNCHANGED)], f"{ref}: 7 признаков без изменений в определении", rng))
    T = pd.DataFrame(rows)
    T.to_csv(OUT / "did_api.csv", index=False, encoding="utf-8-sig")
    f = lambda x: f"{x:.3f}"
    s = ["# Версии инструкции v3.0 и v3.3, обе через API (evaluation/did_api.py)\n",
         "Признаки 1–12; доля полного совпадения с H (Неизвестно — своя категория); пачки 1–3 — эталон периода "
         "разработки (один эксперт), отложенные — part4–5 с экспертом A или B. Кластерный бутстрап 2000.\n",
         "| Эталон отложенных | v3.0: 1–3 / отлож. | v3.3: 1–3 / отлож. | разность v3.0 [CI] | разность v3.3 [CI] | DiD [CI] | ячеек 1–3 / отлож. |",
         "|---|---|---|---|---|---|---|"]
    for _, r in T.iterrows():
        s.append(f"| {r.reference} | {f(r.C30_p13)} / {f(r.C30_held)} | {f(r.C33_p13)} / {f(r.C33_held)} | "
                 f"{f(r.gap30)} [{f(r.gap30_lo)}, {f(r.gap30_hi)}] | {f(r.gap33)} [{f(r.gap33_lo)}, {f(r.gap33_hi)}] | "
                 f"{f(r.did)} [{f(r.did_lo)}, {f(r.did_hi)}] | {r.cells_p13} / {r.cells_held} |")
    s.append(f"\nСовпадение меток v3.0 и v3.3 между собой на этих ячейках: {f(T.C30_vs_C33_same.iloc[0])}.")
    (OUT / "did_api_ru.md").write_text("\n".join(s) + "\n", encoding="utf-8")
    print("\n".join(s))


if __name__ == "__main__":
    main()
