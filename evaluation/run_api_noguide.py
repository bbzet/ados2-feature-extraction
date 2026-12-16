"""Guideline ablation for Method C: the same model, settings and output format, without the guideline.

The model gets only what the experts got (2026-12-16, from the authors): the report text, the 15 feature
columns, a drop-down 0/1/2/3/"Неизвестно" for each, and the note that levels correspond to ADOS-2 item codes.
No guideline, no level definitions, no rule for features 9–12, no examples.
Everything else is as in run_api_labels.py (model, effort medium, adaptive thinking, JSON schema, one report
per request, same input formatting).

    python -I -X utf8 evaluation/run_api_noguide.py --set validation --run noG_run1   # 99 validation reports
    python -I -X utf8 evaluation/run_api_noguide.py --set protocols  --run noG_run1   # 30 protocol reports
    python -I -X utf8 evaluation/run_api_noguide.py --set held       --run noG_run2   # 45 held-out, second run
Output (private): stageA/claude/api_v33/<run>/labels.jsonl. Only ids, counts, tokens and cost are printed.
"""
import argparse, hashlib, json, sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import anthropic
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_api_labels as base  # noqa: E402

ROOT = base.ROOT
VAL = ROOT / "reports_deidentified_validation99.xlsx"
NAMES = ["Зрительный контакт", "Реакция на имя", "Указательный жест", "Показывание предметов",
         "Инициирование совместного внимания", "Реакция на совместное внимание", "Игра понарошку / воображение",
         "Понимание отношений / дружба", "Стереотипные движения", "Повторяющиеся интересы и действия",
         "Сенсорные интересы", "Тревожность", "Интонация", "Неуказательные жесты", "Разделённое удовольствие"]
SYSTEM = ("Тебе дадут одно заключение по результатам обследования ADOS-2 (модуль и текст по разделам). "
          "Для каждого из 15 признаков выбери уровень из списка: 0, 1, 2, 3 или «Неизвестно». "
          "Уровни соответствуют кодам пунктов ADOS-2.\n\nПризнаки:\n"
          + "\n".join(f"4.{i}. {n}" for i, n in enumerate(NAMES, 1))
          + "\n\nВерни JSON: ключи \"1\"…\"15\" — уровни признаков 4.1–4.15 строкой (\"0\"–\"3\") или \"Неизвестно\". "
          "Ключ \"comment\" — коротко (до 300 знаков), где выбор уровня был спорным; пустая строка, если спорного нет.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["validation", "protocols", "held"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    out = ROOT / "stageA" / "claude" / "api_v33" / a.run
    rows = base.load(a.set, str(VAL))
    lab_f = out / "labels.jsonl"
    done = set()
    if lab_f.exists():
        done = {json.loads(l)["report_id"] for l in lab_f.read_text(encoding="utf-8").splitlines()
                if l.strip() and "labels" in json.loads(l)}
    rows = [r for r in rows if r[0] not in done]
    print(f"to label: {len(rows)} (already done: {len(done)}); system sha256 {hashlib.sha256(SYSTEM.encode()).hexdigest()[:12]}", flush=True)
    if a.dry or not rows:
        return
    out.mkdir(parents=True, exist_ok=True)
    meta = {"condition": "no guideline (expert-equivalent instruction)", "model_requested": base.MODEL,
            "effort": a.effort, "thinking": "adaptive (default)", "max_tokens": 16000, "structured_output": "json_schema",
            "one_report_per_request": True, "system_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
            "sdk": anthropic.__version__, "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out / f"settings_{meta['started_utc'][:19].replace(':', '')}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "system_prompt.txt").write_text(SYSTEM, encoding="utf-8")
    cl = base.client()
    recs = []
    with open(lab_f, "a", encoding="utf-8") as fh, ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(base.label, cl, SYSTEM, a.effort, *r): r[0] for r in rows}
        for i, f in enumerate(as_completed(futs), 1):
            try:
                rec = f.result()
            except Exception as e:
                rec = {"report_id": futs[f], "error": type(e).__name__}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n"); fh.flush()
            recs.append(rec)
            if i % 10 == 0 or i == len(rows):
                print(f"{i}/{len(rows)}", flush=True)
    tot = {k: sum(r["usage"][k] for r in recs if "usage" in r) for k in ["input", "output", "cache_write", "cache_read"]}
    print(f"labelled: {sum('labels' in r for r in recs)}/{len(recs)}; stop: "
          f"{pd.Series([r.get('stop_reason', r.get('error')) for r in recs]).value_counts().to_dict()}; "
          f"models: {sorted({r['model'] for r in recs if 'model' in r})}")
    print(f"tokens: {tot}; cost ${base.cost(tot):.3f}; mean seconds {sum(r.get('seconds', 0) for r in recs) / len(recs):.1f}")


if __name__ == "__main__":
    main()
