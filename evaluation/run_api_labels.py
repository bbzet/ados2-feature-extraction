"""Method C through the Claude API: one procedure for all reports, with model and settings logged.

Same guideline as before (stageA/claude/v33_raw/instruction_v33.md, version 3.3, unchanged).
One report per request; the guideline is the cached system prompt; the answer is constrained to a JSON schema.

Inputs (section-structured texts, de-identified):
  - development + protocol reports: reports_deidentified_dev_protocols.xlsx, sheet "Без исключённых 433";
  - validation reports: the 99-report batch file given to method C before (sheet "Тексты"), path via --val.
Credentials: ANTHROPIC_API_KEY, or the file %USERPROFILE%\\.anthropic_api_key (never stored in the project).

    python -I -X utf8 evaluation/run_api_labels.py --set dev --n 3           # pilot
    python -I -X utf8 evaluation/run_api_labels.py --set all --val <validation99.xlsx>
Output (private, not for release: comments may paraphrase report text):
  stageA/claude/api_v33/<run>/labels.jsonl  one line per report: labels, comment, model, usage, settings
Only ids, counts, tokens and cost are printed.
"""
import argparse, hashlib, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INSTR = ROOT / "stageA" / "claude" / "v33_raw" / "instruction_v33.md"
SECTIONS = ["Игра", "Речь и общение", "Социальное взаимодействие",
            "Стереотипные формы поведения", "Другие аномальные формы поведения"]
LEVELS = ["0", "1", "2", "3", "Неизвестно"]
PRICES = {  # USD per 1M tokens (Anthropic list prices); cache write = 1.25x input
    "claude-opus-5-5": {"in": 4.00, "out": 20.00, "cache_write": 5.00, "cache_read": 0.20},
    "claude-sonnet-5-5": {"in": 2.00, "out": 10.00, "cache_write": 2.50, "cache_read": 0.10}}
MODEL = "claude-opus-5-5"
PRICE = PRICES[MODEL]

TASK = ("\n\n## Задача\nТебе дадут одно заключение (модуль и текст по разделам). Следуй инструкции выше. "
        "Верни JSON: ключи \"1\"…\"15\" — уровни признаков 4.1–4.15 строкой (\"0\"–\"3\") или \"Неизвестно\"; "
        "для признаков 9–12 «Неизвестно» не используется (не упомянуто → \"0\"). "
        "Ключ \"comment\" — коротко (до 300 знаков), где выбор уровня был спорным; пустая строка, если спорного нет.")

SCHEMA = {"type": "object",
          "properties": {**{str(i): {"type": "string", "enum": LEVELS} for i in range(1, 16)},
                         "comment": {"type": "string"}},
          "required": [str(i) for i in range(1, 16)] + ["comment"],
          "additionalProperties": False}

# Guideline v3.0 (version comparison, 2026-12-15): 12 features; the rule "features 9–12: not mentioned → 0"
# first appeared in v3.1, so the v3.0 task text leaves it out. Everything else is identical.
TASK_V30 = ("\n\n## Задача\nТебе дадут одно заключение (модуль и текст по разделам). Следуй инструкции выше. "
            "Верни JSON: ключи \"1\"…\"12\" — уровни признаков 4.1–4.12 строкой (\"0\"–\"3\") или \"Неизвестно\". "
            "Ключ \"comment\" — коротко (до 300 знаков), где выбор уровня был спорным; пустая строка, если спорного нет.")
SCHEMA_V30 = {"type": "object",
              "properties": {**{str(i): {"type": "string", "enum": LEVELS} for i in range(1, 13)},
                             "comment": {"type": "string"}},
              "required": [str(i) for i in range(1, 13)] + ["comment"],
              "additionalProperties": False}


def client():
    if not os.environ.get("ANTHROPIC_API_KEY"):
        f = Path.home() / ".anthropic_api_key"
        if f.exists():
            k = f.read_text(encoding="utf-8-sig").strip()
            if not k.startswith("sk-ant-"):
                sys.exit(f"{f} does not hold an API key (expected sk-ant-...); nothing was sent")
            return anthropic.Anthropic(api_key=k)
    return anthropic.Anthropic()


def fmt(module, secs):
    parts = [f"Модуль: {module}\n"]
    for s in SECTIONS:
        v = secs.get(s)
        body = "(раздела нет)" if v is None or (isinstance(v, float) and pd.isna(v)) else (str(v).strip() or "(раздел пуст)")
        parts.append(f"\n### {s}\n{body}\n")
    return "".join(parts)


def load(which, val_path):
    rows = []
    if which in ("dev", "protocols", "all"):
        d = pd.read_excel(ROOT / "reports_deidentified_dev_protocols.xlsx", sheet_name="Без исключённых 433", dtype=object)
        if which != "all":
            d = d[d["set"] == which]
        for _, r in d.iterrows():
            rows.append((str(r["report_id"]), r["set"], fmt(r["module"], {s: r[s] for s in SECTIONS})))
    if which in ("validation", "held", "all"):
        if not val_path:
            sys.exit("--val <validation99.xlsx> is needed for the validation reports")
        v = pd.read_excel(val_path, sheet_name="Тексты", dtype=object)
        for _, r in v.iterrows():
            rows.append((str(r["report_id"]), "validation", fmt(r["module"], {s: r[s] for s in SECTIONS})))
    if which == "held":
        held = set()
        for part in ("part4.xlsx", "part5.xlsx"):
            held |= set(pd.read_excel(ROOT / "stageA" / "human" / part, usecols=["report_id"], dtype=str)["report_id"])
        rows = [r for r in rows if r[0] in held]
    return rows


def label(cl, system, effort, rid, setname, text):
    t0 = time.time()
    resp = cl.messages.create(
        model=MODEL, max_tokens=16000,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}], messages=[{"role": "user", "content": text}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}})
    rec = {"report_id": rid, "set": setname, "stop_reason": resp.stop_reason, "model": resp.model,
           "response_id": resp.id, "seconds": round(time.time() - t0, 1),
           "usage": {"input": resp.usage.input_tokens, "output": resp.usage.output_tokens,
                     "cache_write": resp.usage.cache_creation_input_tokens or 0,
                     "cache_read": resp.usage.cache_read_input_tokens or 0}}
    if resp.stop_reason == "end_turn":
        out = json.loads(next(b.text for b in resp.content if b.type == "text"))
        rec["labels"] = {k: out[k] for k in SCHEMA["required"] if k != "comment"}
        rec["comment"] = out.get("comment", "")
    return rec


def cost(u):
    return (u["input"] * PRICE["in"] + u["output"] * PRICE["out"] + u["cache_write"] * PRICE["cache_write"]
            + u["cache_read"] * PRICE["cache_read"]) / 1e6


def main():
    global MODEL, PRICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="dev", choices=["dev", "protocols", "validation", "held", "all"])
    ap.add_argument("--val", default="")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--run", default="run1")
    ap.add_argument("--model", default=MODEL, choices=list(PRICES))
    ap.add_argument("--ids", default="", help="file with report_ids to keep (one per line)")
    ap.add_argument("--dry", action="store_true", help="count and check inputs, send nothing")
    ap.add_argument("--guideline", default="v33", choices=["v33", "v30"])
    a = ap.parse_args()

    MODEL, PRICE = a.model, PRICES[a.model]
    global INSTR, TASK, SCHEMA
    if a.guideline == "v30":
        INSTR, TASK, SCHEMA = ROOT / "stageA" / "claude" / "api_v33" / "instruction_v30_api.md", TASK_V30, SCHEMA_V30
    instr = INSTR.read_text(encoding="utf-8")
    system = instr + TASK
    out = ROOT / "stageA" / "claude" / "api_v33" / a.run
    out.mkdir(parents=True, exist_ok=True)
    meta = {"guideline_version": a.guideline, "model_requested": MODEL, "effort": a.effort, "thinking": "adaptive (default)", "max_tokens": 16000,
            "structured_output": "json_schema", "one_report_per_request": True, "prompt_caching": "ephemeral",
            "server_side_fallback": "off (a refusal is logged, never relabelled by another model)",
            "guideline": str(INSTR.relative_to(ROOT)), "guideline_sha256": hashlib.sha256(instr.encode()).hexdigest(),
            "system_sha256": hashlib.sha256(system.encode()).hexdigest(), "sdk": anthropic.__version__,
            "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if not a.dry:
        (out / f"settings_{meta['started_utc'][:19].replace(':', '')}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")

    lab_f = out / "labels.jsonl"
    done = set()
    if lab_f.exists():
        done = {json.loads(l)["report_id"] for l in lab_f.read_text(encoding="utf-8").splitlines() if l.strip()
                and "labels" in json.loads(l)}
    rows = load(a.set, a.val)
    if a.ids:
        keep = set(Path(a.ids).read_text(encoding="utf-8").split())
        rows = [r for r in rows if r[0] in keep]
    rows = [r for r in rows if r[0] not in done]
    if a.n:
        rows = rows[:a.n]
    print(f"to label: {len(rows)} (already done: {len(done)}), effort={a.effort}", flush=True)
    if a.dry:
        ids = [r[0] for r in rows]
        print("sets:", pd.Series([r[1] for r in rows]).value_counts().to_dict(), "| duplicate ids:", len(ids) - len(set(ids)),
              "| reports with all 5 sections missing:", sum(r[2].count("(раздела нет)") == 5 for r in rows),
              "| chars min/median/max:", min(len(r[2]) for r in rows), int(pd.Series([len(r[2]) for r in rows]).median()), max(len(r[2]) for r in rows))
        return
    if not rows:
        return
    cl = client()
    # the first request writes the cache; the rest read it
    first = label(cl, system, a.effort, *rows[0])
    recs = [first]
    with open(lab_f, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(first, ensure_ascii=False) + "\n"); fh.flush()
        with ThreadPoolExecutor(a.workers) as ex:
            futs = {ex.submit(label, cl, system, a.effort, *r): r[0] for r in rows[1:]}
            for i, f in enumerate(as_completed(futs), 2):
                try:
                    rec = f.result()
                except Exception as e:  # any failure is logged and retried on the next run
                    rec = {"report_id": futs[f], "error": type(e).__name__}
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
                recs.append(rec)
                if i % 10 == 0 or i == len(rows):
                    print(f"{i}/{len(rows)}", flush=True)
    ok = [r for r in recs if "labels" in r]
    tot = {k: sum(r["usage"][k] for r in recs if "usage" in r) for k in ["input", "output", "cache_write", "cache_read"]}
    print(f"labelled: {len(ok)}/{len(recs)}; stop reasons: {pd.Series([r.get('stop_reason', r.get('error')) for r in recs]).value_counts().to_dict()}")
    print(f"models: {sorted({r['model'] for r in recs if 'model' in r})}")
    print(f"tokens: {tot}; cost ${cost(tot):.3f}; per report ${cost(tot) / max(len(recs), 1):.4f}; "
          f"mean seconds {sum(r.get('seconds', 0) for r in recs) / max(len(recs), 1):.1f}")


if __name__ == "__main__":
    main()
