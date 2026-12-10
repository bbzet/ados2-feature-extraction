"""Метрики согласия и кластерный бутстрап по отчётам.

Кодировка: уровень — int >= 0, «Неизвестно» — -1 (UNK).
«Неизвестно» — отдельная категория: входит в долю полного совпадения (raw_agree) и считается отдельно
(ref_known_pred_U, ref_U_pred_known). Каппа и P/R/F1 — только по парам, где уровень известен у обоих.
"""
import numpy as np

UNK = -1
N_BOOT = 2000
SEED = 20261204


def kappa(a, b, cats, weighted=True):
    if len(a) == 0:
        return np.nan
    k = len(cats)
    pos = np.full(max(cats) + 1, -1)
    pos[cats] = np.arange(k)
    ia, ib = pos[a], pos[b]
    if (ia < 0).any() or (ib < 0).any():
        raise ValueError("значение вне шкалы признака")
    O = np.bincount(ia * k + ib, minlength=k * k).reshape(k, k) / len(a)
    E = np.outer(O.sum(1), O.sum(0))
    if weighted and k > 1:
        W = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) / (k - 1)
    else:
        W = 1.0 - np.eye(k)
    den = (W * E).sum()
    return np.nan if den == 0 else 1 - (W * O).sum() / den


def binary_prf(ref, pred):
    """Положительный класс — любая трудность (уровень > 0)."""
    r, p = ref > 0, pred > 0
    tp = int((r & p).sum()); fp = int((~r & p).sum()); fn = int((r & ~p).sum())
    prec = tp / (tp + fp) if tp + fp else np.nan
    rec = tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * tp / (2 * tp + fp + fn) if (tp + fp) and (tp + fn) else np.nan
    return prec, rec, f1


def point_metrics(ref, pred, cats):
    ref, pred = np.asarray(ref), np.asarray(pred)
    out = {"n_cells": len(ref)}
    out["raw_agree"] = float((ref == pred).mean()) if len(ref) else np.nan
    kn = (ref != UNK) & (pred != UNK)
    out["n_both_known"] = int(kn.sum())
    out["ref_known_pred_U"] = int(((ref != UNK) & (pred == UNK)).sum())
    out["ref_U_pred_known"] = int(((ref == UNK) & (pred != UNK)).sum())
    out["kappa_w"] = kappa(ref[kn], pred[kn], cats, True)
    out["kappa"] = kappa(ref[kn], pred[kn], cats, False)
    out["precision"], out["recall"], out["f1"] = binary_prf(ref[kn], pred[kn])
    out["exact_known"] = float((ref[kn] == pred[kn]).mean()) if kn.any() else np.nan
    out["within1"] = within1(ref[kn], pred[kn])
    out["within1_chance"] = within1_chance(ref[kn], pred[kn], cats)
    return out


def within1(ref, pred):
    """Вторичная метрика: доля известных пар, где уровни различаются не больше чем на 1.
    Для шкалы 0/2 (зрительный контакт) совпадает с точным совпадением."""
    return float((np.abs(ref - pred) <= 1).mean()) if len(ref) else np.nan


def within1_chance(ref, pred, cats):
    """Ожидаемая доля «в пределах 1 уровня» при независимых метках с теми же частотами уровней."""
    if len(ref) == 0:
        return np.nan
    c = np.asarray(cats)
    pr = np.array([(ref == x).mean() for x in c]); pp = np.array([(pred == x).mean() for x in c])
    close = np.abs(np.subtract.outer(c, c)) <= 1
    return float((np.outer(pr, pp) * close).sum())


BOOT_KEYS = ["raw_agree", "kappa_w", "f1", "within1"]


def _fast(ref, pred, cats):
    kn = (ref != UNK) & (pred != UNK)
    return {"raw_agree": float((ref == pred).mean()) if len(ref) else np.nan,
            "kappa_w": kappa(ref[kn], pred[kn], cats, True),
            "f1": binary_prf(ref[kn], pred[kn])[2],
            "within1": within1(ref[kn], pred[kn])}


def bootstrap(report_ids, ref, preds, cats, n_boot=N_BOOT, seed=SEED):
    """Кластерный бутстрап: выборка отчётов с возвращением.
    preds: dict name -> array. Если методов два — ещё CI разности первый минус второй."""
    rng = np.random.default_rng(seed)
    report_ids = np.asarray(report_ids)
    uniq = np.unique(report_ids)
    rows_of = [np.flatnonzero(report_ids == u) for u in uniq]
    names = list(preds)
    acc = {n: {k: [] for k in BOOT_KEYS} for n in names}
    diff = {k: [] for k in BOOT_KEYS}
    for _ in range(n_boot):
        idx = np.concatenate([rows_of[i] for i in rng.integers(0, len(uniq), len(uniq))])
        vals = {n: _fast(ref[idx], np.asarray(preds[n])[idx], cats) for n in names}
        for n in names:
            for k in BOOT_KEYS:
                acc[n][k].append(vals[n][k])
        if len(names) == 2:
            for k in BOOT_KEYS:
                diff[k].append(vals[names[0]][k] - vals[names[1]][k])

    def ci(x):
        x = np.asarray(x, float); x = x[~np.isnan(x)]
        if len(x) < 0.9 * n_boot:  # метрика не определена в >10% выборок — CI не приводим
            return (np.nan, np.nan)
        return (float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5)))

    out = {n: {k: ci(v) for k, v in acc[n].items()} for n in names}
    if len(names) == 2:
        out["diff"] = {k: ci(v) for k, v in diff.items()}
    return out


def balance(ref):
    ref = np.asarray(ref)
    vals, cnt = np.unique(ref, return_counts=True)
    parts = [f"{v}:{c}" for v, c in zip(vals, cnt) if v != UNK]
    if (ref == UNK).any():
        parts.append(f"Н:{int((ref == UNK).sum())}")
    return "; ".join(parts)


def rare_flag(ref):
    """Слишком редко для оценки: <10 известных значений эталона, один уровень,
    или меньший бинарный класс (0 / >0) < 5."""
    known = np.asarray(ref)[np.asarray(ref) != UNK]
    if len(known) < 10:
        return "мало известных (<10)"
    if len(np.unique(known)) < 2:
        return "один уровень в эталоне"
    pos = int((known > 0).sum())
    if min(pos, len(known) - pos) < 5:
        return "редкий класс (<5)"
    return ""
