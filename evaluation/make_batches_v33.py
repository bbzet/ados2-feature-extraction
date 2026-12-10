import sys, json, pandas as pd
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
src, out = sys.argv[1], Path(sys.argv[2])
x = pd.read_excel(src, sheet_name=None, dtype=object)
print(x["Фильтр"].to_string())
df = x["Тексты"]
print("set:", df["set"].value_counts().to_dict(), "modules:", df["module"].value_counts().to_dict())
secs = ["Игра","Речь и общение","Социальное взаимодействие","Стереотипные формы поведения","Другие аномальные формы поведения"]
key = {}
n = 0
for b in range(0, len(df), 5):
    chunk = df.iloc[b:b+5]; bi = b//5 + 1
    group = (bi-1)//5 + 1  # 4 groups of up to 5 batches
    d = out / f"group{group}"; d.mkdir(parents=True, exist_ok=True)
    parts = [f"# Пачка {bi:02d}\n"]
    for j, (_, r) in enumerate(chunk.iterrows(), 1):
        code = f"B{bi:02d}-{j}"; key[code] = str(r["report_id"]); n += 1
        parts.append(f"\n## Заключение {code}\nМодуль: {r['module']}\n")
        for s in secs:
            v = r[s]
            parts.append(f"\n### {s}\n{'' if pd.isna(v) else str(v).strip() or '(раздел пуст)'}\n" if not pd.isna(v) else f"\n### {s}\n(раздела нет)\n")
    (d / f"batch_{bi:02d}.md").write_text("".join(parts), encoding="utf-8")
Path(sys.argv[3]).write_text(json.dumps(key, ensure_ascii=False), encoding="utf-8")
print("reports", n, "batches", (len(df)+4)//5)
