"""C0 (no guideline) sometimes returned levels outside a feature's text scale (no scale was given, as for the
experts). Derived copies with such levels mapped onto the scale: above the maximum -> maximum (as the ADOS-2
algorithm counts 3 as 2); eye contact 1 -> 2 (scale 0 or 2). Originals are not changed. Prints counts only.

    python -I -X utf8 evaluation/clip_noguide.py noG_run1 noG_run2
Output: stageA/claude/api_v33/<run>_clip/labels.jsonl (private), results/api_noguide/out_of_scale.json
"""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402

base = D.STAGE / "claude" / "api_v33"
counts = {}
for run in sys.argv[1:]:
    c, n = Counter(), 0
    out = []
    for line in (base / run / "labels.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        if "labels" in r:
            lab = {}
            for k, v in r["labels"].items():
                f = D.FEAT_KEYS[int(k) - 1]; sc = D.SCALE[f]; n += 1
                if v != "Неизвестно" and int(v) not in sc:
                    c[f"{f}:{v}"] += 1
                    v = str(max(sc)) if int(v) > max(sc) else str(min(x for x in sc if x > int(v)))
                lab[k] = v
            out.append({"report_id": r["report_id"], "set": r.get("set"), "labels": lab})
    (base / f"{run}_clip").mkdir(exist_ok=True)
    (base / f"{run}_clip" / "labels.jsonl").write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in out) + "\n", encoding="utf-8")
    counts[run] = {"labels": n, "out_of_scale": sum(c.values()), "by_feature_level": dict(c)}
(D.ROOT / "results" / "api_noguide" / "out_of_scale.json").write_text(json.dumps(counts, indent=1), encoding="utf-8")
print(json.dumps(counts, indent=1))
