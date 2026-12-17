"""Method L: local open LLM (Ollama) labels reports with the same guideline v3.3 as method C.

Runs fully on this computer (http://localhost:11434); report texts never leave it.
Input texts: stageA/human/part1.xlsx (99 validation reports, column "Текст заключения (разделы)").
Held-out set = report_ids in part4.xlsx and part5.xlsx (45 reports).

Usage:
  python -I -X utf8 evaluation/run_local_llm.py --model qwen3.5:9b --n 3        # pilot
  python -I -X utf8 evaluation/run_local_llm.py --model qwen3.5:9b --set held   # all 45 held-out
Output: results/local_llm/<model>/labels.json  ({report_id: {"1".."15": level}}), timing.csv.
Nothing from the texts is printed: only ids, timings and validity of the answer.
"""
import argparse, json, time, urllib.request
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "stageA"
INSTR = STAGE / "claude" / "v33_raw" / "instruction_v33.md"
LEVELS = {"0", "1", "2", "3", "Неизвестно"}

TASK = ("\n\n## Задача\nТебе дадут одно заключение. Следуй инструкции выше. Верни ТОЛЬКО JSON-объект с ключами "
        "\"1\"…\"15\" (номера признаков 4.1–4.15); значение — уровень строкой (\"0\", \"1\", \"2\", \"3\") "
        "или \"Неизвестно\". Для признаков 9–12 \"Неизвестно\" не используется: если не упомянуто, ставь \"0\".")

SCHEMA = {"type": "object",
          "properties": {str(i): {"type": "string", "enum": sorted(LEVELS)} for i in range(1, 16)},
          "required": [str(i) for i in range(1, 16)]}


def load_texts(which):
    v = pd.read_excel(STAGE / "human" / "part1.xlsx", dtype=object)
    v["report_id"] = v["report_id"].astype(str)
    if which in ("held", "dev"):
        ids = set()
        for p in ("part4", "part5"):
            ids |= set(pd.read_excel(STAGE / "human" / f"{p}.xlsx", dtype=object)["report_id"].astype(str))
        v = v[v["report_id"].isin(ids)] if which == "held" else v[~v["report_id"].isin(ids)]
    return v[["report_id", "Модуль", "Текст заключения (разделы)"]].reset_index(drop=True)


def ask(model, system, user, ctx, think):
    body = {"model": model, "stream": False, "format": SCHEMA, "think": think, "keep_alive": "30m",
            "options": {"temperature": 0, "num_ctx": ctx, "seed": 1},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    req = urllib.request.Request("http://localhost:11434/api/chat", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qwen3.5:9b")
    ap.add_argument("--set", default="held", choices=["held", "dev", "all99"])
    ap.add_argument("--tag", default="", help="suffix of the output folder")
    ap.add_argument("--instr", default=str(INSTR), help="guideline file")
    ap.add_argument("--n", type=int, default=0, help="only first n reports (pilot)")
    ap.add_argument("--ctx", type=int, default=16384)
    ap.add_argument("--think", action="store_true")
    a = ap.parse_args()

    system = Path(a.instr).read_text(encoding="utf-8") + TASK
    df = load_texts(a.set)
    if a.n:
        df = df.head(a.n)
    out = ROOT / "results" / "local_llm" / (a.model.replace(":", "_") + a.tag)
    out.mkdir(parents=True, exist_ok=True)
    lab_f = out / "labels.json"
    labels = json.loads(lab_f.read_text(encoding="utf-8")) if lab_f.exists() else {}
    tim = []
    for i, r in df.iterrows():
        rid = r["report_id"]
        if rid in labels:
            continue
        user = f"Модуль: {r['Модуль']}\n\n{'' if pd.isna(r['Текст заключения (разделы)']) else r['Текст заключения (разделы)']}"
        t0 = time.time()
        res = ask(a.model, system, user, a.ctx, a.think)
        dt = time.time() - t0
        ok = False
        try:
            lab = json.loads(res["message"]["content"])
            ok = all(str(lab.get(str(k))) in LEVELS for k in range(1, 16))
        except Exception:
            lab = None
        if ok:
            labels[rid] = {str(k): str(lab[str(k)]) for k in range(1, 16)}
            lab_f.write_text(json.dumps(labels, ensure_ascii=False, indent=1), encoding="utf-8")
        tim.append({"n": i + 1, "seconds": round(dt, 1), "prompt_tokens": res.get("prompt_eval_count"),
                    "prompt_s": round(res.get("prompt_eval_duration", 0) / 1e9, 1),
                    "out_tokens": res.get("eval_count"), "think_chars": len(res["message"].get("thinking") or ""), "valid": ok})
        print(f"{i + 1}/{len(df)}  {dt:.0f} s  prompt_tok={res.get('prompt_eval_count')}  valid={ok}", flush=True)
    pd.DataFrame(tim).to_csv(out / "timing.csv", mode="a", index=False, header=not (out / "timing.csv").exists(),
                             encoding="utf-8-sig")
    print("labelled:", len(labels))


if __name__ == "__main__":
    main()
