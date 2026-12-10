import sys, json, random, pandas as pd
from pathlib import Path
sys.path.insert(0, "evaluation")
import data as D
src, out, keyf = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
ids = set(D.human_reference("A")["report_id"].astype(str))
df = pd.read_excel(src, sheet_name="Тексты", dtype=object)
df["report_id"] = df["report_id"].astype(str).str.strip()
df = df[df["report_id"].isin(ids)].sample(frac=1, random_state=20261209)  # другой порядок, чем в прогоне 1
secs = ["Игра","Речь и общение","Социальное взаимодействие","Стереотипные формы поведения","Другие аномальные формы поведения"]
key = {}
for b in range(0, len(df), 5):
    bi = b//5 + 1; g = 1 if bi <= 5 else 2
    d = out / f"group{g}"; d.mkdir(parents=True, exist_ok=True)
    parts = [f"# Пачка {bi:02d}\n"]
    for j, (_, r) in enumerate(df.iloc[b:b+5].iterrows(), 1):
        code = f"K{bi:02d}-{j}"; key[code] = r["report_id"]
        parts.append(f"\n## Заключение {code}\nМодуль: {r['module']}\n")
        for s in secs:
            v = r[s]
            parts.append(f"\n### {s}\n{'(раздела нет)' if pd.isna(v) else (str(v).strip() or '(раздел пуст)')}\n")
    (d / f"batch_{bi:02d}.md").write_text("".join(parts), encoding="utf-8")
Path(keyf).write_text(json.dumps(key, ensure_ascii=False), encoding="utf-8")
print("reports", len(df), "batches", (len(df)+4)//5, "H ids", len(ids))
