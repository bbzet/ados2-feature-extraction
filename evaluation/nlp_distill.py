"""Supervised NLP baselines distilled from method C (labels of the Claude API run on development reports).

Train: 403 development reports, targets = C labels (API run 1, guideline v3.3), one classifier per feature,
       classes = observed levels incl. Unknown. No expert labels are used for training.
Test:  45 held-out reports (batches 4-5); evaluated against experts A and B by rq1_local_llm.py.

Models
  tfidf  : word 1-2-grams + char_wb 2-5-grams TF-IDF, logistic regression; C chosen by 5-fold CV accuracy on dev (--select f1: C and class weights by macro-F1, post hoc).
  rubert : cointegrated/rubert-tiny2 fine-tuned with 15 classification heads (CPU), see --epochs.

    python -I -X utf8 evaluation/nlp_distill.py tfidf
    python -I -X utf8 evaluation/nlp_distill.py rubert --epochs 8
    H_SET=75 C_LABELS=api python -I -X utf8 evaluation/rq1_local_llm.py nlp_tfidf
Output: results/local_llm/nlp_<model>/labels.json ({report_id: {"1".."15": level}}), train_info.json.
Texts are read only to train and predict; nothing from them is printed or saved.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "stageA"
SECTIONS = ["Игра", "Речь и общение", "Социальное взаимодействие",
            "Стереотипные формы поведения", "Другие аномальные формы поведения"]
NF = 15
SEED = 20261216


def clean(x):
    return "" if x is None or (isinstance(x, float) and pd.isna(x)) else str(x).strip()


def load_dev():
    d = pd.read_excel(ROOT / "reports_deidentified_dev_protocols.xlsx", sheet_name="Без исключённых 433", dtype=object)
    d = d[d["set"] == "dev"]
    return {str(r["report_id"]).strip(): f"Модуль: {clean(r['module'])}\n" + "\n".join(clean(r[s]) for s in SECTIONS)
            for _, r in d.iterrows()}


def load_held():
    v = pd.read_excel(STAGE / "human" / "part1.xlsx", dtype=object)
    v["report_id"] = v["report_id"].astype(str).str.strip()
    ids = set()
    for p in ("part4", "part5"):
        ids |= set(pd.read_excel(STAGE / "human" / f"{p}.xlsx", dtype=object)["report_id"].astype(str).str.strip())
    v = v[v["report_id"].isin(ids)]
    return {r["report_id"]: f"Модуль: {clean(r['Модуль'])}\n" + clean(r["Текст заключения (разделы)"]) for _, r in v.iterrows()}


def load_c():
    lab = {}
    for line in (STAGE / "claude" / "api_v33" / "run1" / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if "labels" in r:
            lab[str(r["report_id"]).strip()] = r["labels"]
    return lab


def data():
    dev, held, c = load_dev(), load_held(), load_c()
    ids = sorted(i for i in dev if i in c)
    X = [dev[i] for i in ids]
    Y = np.array([[c[i][str(k)] for k in range(1, NF + 1)] for i in ids], dtype=object)
    hid = sorted(held)
    assert len(hid) == 45, len(hid)
    return X, Y, hid, [held[i] for i in hid]


def run_tfidf(X, Y, Xh, select):
    from scipy.sparse import hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score
    vw = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, lowercase=True)
    vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True, max_features=200000)
    A = hstack([vw.fit_transform(X), vc.fit_transform(X)]).tocsr()
    Ah = hstack([vw.transform(Xh), vc.transform(Xh)]).tocsr()
    pred, info = [], {}
    for k in range(NF):
        y = Y[:, k]
        vals, cnt = np.unique(y, return_counts=True)
        if len(vals) == 1:
            pred.append([vals[0]] * Ah.shape[0]); info[k + 1] = {"constant": str(vals[0])}; continue
        nfold = int(min(5, cnt.min())) if cnt.min() >= 2 else 0
        # chosen on development reports only. 'acc' (pre-specified): C by accuracy, no class weights;
        # 'f1' (added after the first test result): C and class weighting by macro-F1
        grid = [(cc, None) for cc in (1.0, 10.0, 100.0)] if select == "acc" else \
            [(cc, cw) for cc in (1.0, 10.0, 100.0) for cw in (None, "balanced")]
        best = (10.0, None)
        if nfold >= 2:
            cv = StratifiedKFold(nfold, shuffle=True, random_state=SEED)
            sc = {(cc, cw): cross_val_score(LogisticRegression(C=cc, class_weight=cw, max_iter=3000), A, y, cv=cv,
                                            scoring="accuracy" if select == "acc" else "f1_macro").mean()
                  for cc, cw in grid}
            best = max(sc, key=sc.get)
        m = LogisticRegression(C=best[0], class_weight=best[1], max_iter=3000).fit(A, y)
        pred.append(list(m.predict(Ah)))
        info[k + 1] = {"C": best[0], "class_weight": best[1], "classes": {str(a): int(b) for a, b in zip(vals, cnt)}}
    return np.array(pred, dtype=object).T, info


def run_rubert(X, Y, Xh, epochs, max_len, lr, bs):
    import torch
    from torch import nn
    from transformers import AutoModel, AutoTokenizer
    torch.manual_seed(SEED); np.random.seed(SEED)
    name = "cointegrated/rubert-tiny2"
    tok = AutoTokenizer.from_pretrained(name)
    enc = AutoModel.from_pretrained(name)
    classes = [sorted(set(Y[:, k])) for k in range(NF)]
    yi = np.array([[classes[k].index(Y[i, k]) for k in range(NF)] for i in range(len(X))])

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.enc = enc
            self.drop = nn.Dropout(0.1)
            self.heads = nn.ModuleList(nn.Linear(enc.config.hidden_size, len(c)) for c in classes)

        def forward(self, ids, mask):
            h = self.enc(input_ids=ids, attention_mask=mask).last_hidden_state
            h = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)  # mean pooling
            h = self.drop(h)
            return [hd(h) for hd in self.heads]

    def tokenize(texts):
        t = tok(texts, truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
        return t["input_ids"], t["attention_mask"]

    ids, mask = tokenize(X)
    hids, hmask = tokenize(Xh)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=0.01)
    yt = torch.tensor(yi, dtype=torch.long)
    loss_f = nn.CrossEntropyLoss()
    n = len(X)
    for ep in range(epochs):
        net.train()
        perm = np.random.permutation(n)
        tot = 0.0
        for s in range(0, n, bs):
            b = perm[s:s + bs]
            out = net(ids[b], mask[b])
            loss = sum(loss_f(o, yt[b, k]) for k, o in enumerate(out)) / NF
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss) * len(b)
        print(f"epoch {ep + 1}/{epochs} loss {tot / n:.4f}", flush=True)
    net.eval()
    with torch.no_grad():
        out = net(hids, hmask)
    pred = np.array([[classes[k][int(out[k][i].argmax())] for k in range(NF)] for i in range(len(Xh))], dtype=object)
    return pred, {"model": name, "epochs": epochs, "max_len": max_len, "lr": lr, "batch": bs,
                  "classes": {k + 1: classes[k] for k in range(NF)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["tfidf", "rubert"])
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--select", choices=["acc", "f1"], default="acc")
    a = ap.parse_args()
    t0 = time.time()
    X, Y, hid, Xh = data()
    print(f"train {len(X)} dev reports, test {len(hid)} held-out reports", flush=True)
    pred, info = run_tfidf(X, Y, Xh, a.select) if a.model == "tfidf" else run_rubert(X, Y, Xh, a.epochs, a.max_len, a.lr, a.bs)
    out = ROOT / "results" / "local_llm" / (f"nlp_{a.model}" + ("_f1" if a.model == "tfidf" and a.select == "f1" else ""))
    out.mkdir(parents=True, exist_ok=True)
    lab = {rid: {str(k + 1): str(pred[i, k]) for k in range(NF)} for i, rid in enumerate(hid)}
    (out / "labels.json").write_text(json.dumps(lab, ensure_ascii=False, indent=1), encoding="utf-8")
    info["seconds"] = round(time.time() - t0, 1)
    info["n_train"] = len(X)
    (out / "train_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"done in {info['seconds']} s -> {out}")


if __name__ == "__main__":
    sys.exit(main())
