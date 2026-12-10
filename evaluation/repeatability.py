"""Повторяемость метода C: повторная разметка 20 заключений в новой сессии против основных меток C.

Файл повторных меток: строки «ID v1 … v15», порядок признаков — как в data.FEATURES
(тот же, что в столбцах claude_labels_all.xlsx); «U» — «Неизвестно».

Запуск:
  python -I evaluation/repeatability.py <путь к drift_labels.txt>
Выход: results/repeatability.csv, results/repeatability_summary_ru.md. Только агрегаты, без ID.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd

import data as D
import metrics as M

OUT = D.ROOT / "results"
FEATS = [k for k, _, _ in D.FEATURES]
RU = {k: ru for k, ru, _ in D.FEATURES}


def enc(v):
    if isinstance(v, str) and v.strip() == "U":  # «Неизвестно» в файле повторных меток
        return M.UNK
    v = D.norm_value(v)
    if v is None:
        raise ValueError("пустое значение")
    return M.UNK if v == D.U else int(v)


def load_repeat(path):
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 1 + len(FEATS):
            raise ValueError(f"ожидалось {1 + len(FEATS)} полей, получено {len(parts)}")
        rows.append([parts[0]] + parts[1:])
    return pd.DataFrame(rows, columns=["report_id"] + FEATS)


def main(path):
    rep = load_repeat(path)
    raw = pd.read_excel(D.STAGE / "claude" / "claude_labels_all.xlsx", dtype=object)
    raw["report_id"] = raw["report_id"].astype(str).str.strip()
    main_ = raw.set_index("report_id")
    ids = rep["report_id"].tolist()
    missing = [i for i in ids if i not in main_.index]
    assert not missing, f"{len(missing)} ID нет в основных метках"
    sets = main_.loc[ids, "set"].value_counts().to_dict()
    n_excl = int(main_.loc[ids, "excluded_manual"].notna().sum())

    ref_all, pred_all, rid_all, rows = [], [], [], []
    for f in FEATS:
        cats = D.SCALE[f]
        a = np.array([enc(v) for v in main_.loc[ids, f]])   # основной прогон
        b = np.array([enc(v) for v in rep[f]])               # повторный прогон
        m = M.point_metrics(a, b, cats)
        ci = M.bootstrap(np.array(ids), a, {"repeat": b}, cats)["repeat"]
        # направление расхождений среди известных пар
        kn = (a != M.UNK) & (b != M.UNK)
        rows.append({"feature": f, "feature_ru": RU[f], "n_reports": len(ids),
                     "balance_main": M.balance(a), "rare_flag": M.rare_flag(a),
                     **m,
                     "raw_agree_lo": ci["raw_agree"][0], "raw_agree_hi": ci["raw_agree"][1],
                     "kappa_w_lo": ci["kappa_w"][0], "kappa_w_hi": ci["kappa_w"][1],
                     "repeat_higher": int((kn & (b > a)).sum()), "repeat_lower": int((kn & (b < a)).sum())})
        ref_all.append(a); pred_all.append(b); rid_all.append(np.array(ids))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "repeatability.csv", index=False, encoding="utf-8-sig")

    A = np.concatenate(ref_all); B = np.concatenate(pred_all); RID = np.concatenate(rid_all)
    agree = int((A == B).sum())
    # CI общей доли совпадения: кластерный бутстрап по отчётам
    rng = np.random.default_rng(M.SEED)
    uniq = np.array(ids)
    rows_of = {u: np.flatnonzero(RID == u) for u in uniq}
    boots = []
    for _ in range(M.N_BOOT):
        idx = np.concatenate([rows_of[u] for u in rng.choice(uniq, len(uniq))])
        boots.append((A[idx] == B[idx]).mean())
    lo, hi = np.percentile(boots, [2.5, 97.5])
    u_flip = int(((A == M.UNK) != (B == M.UNK)).sum())

    def fmt(x):
        return "—" if pd.isna(x) else f"{x:.2f}"

    lines = ["# Повторяемость метода C (сгенерировано evaluation/repeatability.py)", "",
             "Основной прогон C против повторной разметки тех же заключений в новой сессии, без доступа к прежним меткам. "
             "Только агрегаты. κw — по парам, где уровень известен в обоих прогонах; совп. — с «Неизвестно» как отдельной категорией; "
             f"95% бутстрап-интервал по отчётам ({M.N_BOOT} повторов, seed {M.SEED}).", "",
             f"Заключений: {len(ids)}; наборы: {sets}; исключённых вручную среди них: {n_excl}.", "",
             f"**Всего ячеек: {len(A)}; совпало {agree} ({agree / len(A):.2f} [{lo:.2f}; {hi:.2f}]); "
             f"переходов «Неизвестно» ↔ уровень: {u_flip}.**", "",
             "| Признак | баланс (осн.) | совп. | κw | изв. пар | повтор выше | повтор ниже | Н↔уровень |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        flag = f" ⚠ {r['rare_flag']}" if r["rare_flag"] else ""
        kw = fmt(r["kappa_w"]) + ("" if pd.isna(r["kappa_w_lo"]) else f" [{r['kappa_w_lo']:.2f}; {r['kappa_w_hi']:.2f}]")
        lines.append(f"| {r['feature_ru']}{flag} | {r['balance_main']} | {fmt(r['raw_agree'])} "
                     f"[{r['raw_agree_lo']:.2f}; {r['raw_agree_hi']:.2f}] | {kw} | {r['n_both_known']} | "
                     f"{r['repeat_higher']} | {r['repeat_lower']} | {r['ref_known_pred_U'] + r['ref_U_pred_known']} |")
    (OUT / "repeatability_summary_ru.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("written: results/repeatability_summary_ru.md")


if __name__ == "__main__":
    main(sys.argv[1])
