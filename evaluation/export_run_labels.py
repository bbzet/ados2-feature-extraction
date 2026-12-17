"""Copy the labels of an API run into results/local_llm/<name>/labels.json ({report_id: {"1".."k": level}}),
so that evaluation/rq1_local_llm.py can score it like any other method. No text, no comments.

    python -I -X utf8 evaluation/export_run_labels.py v30_val c_v30
"""
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
run, name = sys.argv[1], sys.argv[2]
lab = {}
for line in (ROOT / "stageA" / "claude" / "api_v33" / run / "labels.jsonl").read_text(encoding="utf-8").splitlines():
    r = json.loads(line)
    if "labels" in r:
        lab[str(r["report_id"]).strip()] = r["labels"]
out = ROOT / "results" / "local_llm" / name
out.mkdir(parents=True, exist_ok=True)
(out / "labels.json").write_text(json.dumps(lab, ensure_ascii=False), encoding="utf-8")
print(f"{name}: {len(lab)} reports, {len(next(iter(lab.values())))} features")
