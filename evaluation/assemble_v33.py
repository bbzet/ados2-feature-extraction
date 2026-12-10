"""Сборка меток C по инструкции v3.3 для 99 валидационных отчётов (переразметка 2026-12-09).

Вход: папка с batch_NN_labels.json (ключи вида B01-1, признаки "1".."15") и JSON «код -> report_id».
Выход: stageA/claude/claude_labels_val_v33.xlsx (новый файл; исходный claude_labels_all.xlsx не меняется)
и stageA/claude/claude_labels_val_v33_comments.xlsx (комментарии разметчика, без текстов отчётов).

    python -I evaluation/assemble_v33.py <папка_с_json> <code_to_id.json>
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as D  # noqa: E402


def main(src, keyfile, out_name="claude_labels_val_v33.xlsx"):
    key = json.loads(Path(keyfile).read_text(encoding="utf-8"))
    rows, comments = [], []
    for f in sorted(Path(src).rglob("batch_*_labels.json")):
        for code, lab in json.loads(f.read_text(encoding="utf-8")).items():
            r = {"report_id": key[code], "set": "validation", "guideline": "v3.3"}
            for i, (k, _, scale) in enumerate(D.FEATURES, 1):
                v = str(lab[str(i)]).strip()
                nv = D.norm_value(v)
                if nv != D.U and nv not in scale:
                    raise ValueError(f"{code}: признак {i} вне шкалы: {v!r}")
                if nv == D.U and i in (9, 10, 11, 12):
                    raise ValueError(f"{code}: «Неизвестно» недопустимо для признака {i}")
                r[k] = "Неизвестно" if nv == D.U else nv
            rows.append(r)
            if lab.get("comment"):
                comments.append({"report_id": key[code], "comment": lab["comment"]})
    df = pd.DataFrame(rows)
    missing = set(key.values()) - set(df["report_id"])
    if missing or df["report_id"].duplicated().any():
        raise SystemExit(f"неполная разметка: нет {len(missing)} отчётов, дубликатов {df['report_id'].duplicated().sum()}")
    out = D.STAGE / "claude" / out_name
    if out.exists():
        raise SystemExit(f"{out} уже существует — не перезаписываю")
    df.to_excel(out, index=False)
    pd.DataFrame(comments).to_excel(out.with_name(out.stem + "_comments.xlsx"), index=False)
    print(f"ok: {len(df)} отчётов, комментариев {len(comments)} -> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
