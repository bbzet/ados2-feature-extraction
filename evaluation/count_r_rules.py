"""Размер правил метода R: число регулярных выражений и строк кода (без комментариев) в актуальном наборе правил
(шкалы v3.0 для признаков 1–12 и признаки 13–15). Файл правил — путь, указанный пользователем.

    python -I -X utf8 evaluation/count_r_rules.py "C:/Users/ASUS/PycharmProjects/diploma/paper/supplement/method_R_rules_and_C_prompt.md"
Выход: results/r_rules_size.csv
"""
import re
import sys
from pathlib import Path

import pandas as pd

lines = Path(sys.argv[1]).read_text(encoding="utf-8").splitlines()
start = next(i for i, l in enumerate(lines) if l.startswith("# Шкалы инструкции v3.0"))
end = next(i for i, l in enumerate(lines) if l.startswith("## Метод C"))
code = lines[start:end]
src = "\n".join(code)
row = {
    "compiled_patterns_rx": len(re.findall(r"\brx\(", src)),
    "inline_patterns_re": len(re.findall(r"re\.(?:search|sub|match|findall|split)\(\s*r?[\"']", src)),
    "named_raw_patterns": len(re.findall(r"^[A-Z_]+\s*=\s*\(r[\"']", src, re.M)),
    "non_comment_code_lines": sum(1 for l in code if l.strip() and not l.strip().startswith(("#", "```"))),
}
row["regular_expressions_total"] = row["compiled_patterns_rx"] + row["inline_patterns_re"] + row["named_raw_patterns"]
out = Path(__file__).resolve().parents[1] / "results" / "r_rules_size.csv"
pd.DataFrame([row]).to_csv(out, index=False)
print(row)
