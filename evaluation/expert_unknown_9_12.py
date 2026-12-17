"""How experts (no codebook, no 'not described -> 0' rule) used Unknown on features 9-12.

Run: H_SET=75 C_LABELS=api python -I -X utf8 evaluation/expert_unknown_9_12.py
Output: results/api_h75/expert_unknown_9_12.csv (aggregates only).
"""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import data as D  # noqa: E402
from ars_revision_checks import wide, FEATS  # noqa: E402

w = wide()
rows = []
for f in FEATS:
    g = w[w.feature == f]
    r = {"feature": f, "n": len(g)}
    for col in ("A", "B", "C"):
        if col in g:
            r[f"{col}_unknown"] = int((g[col] == D.U).sum()) if g[col].dtype == object else int((g[col] == -1).sum())
            r[f"{col}_zero"] = int((g[col].astype(str) == "0").sum())
    rows.append(r)
out = pd.DataFrame(rows)
out.to_csv(D.OUT_DIR / "expert_unknown_9_12.csv", index=False)
print(out.to_string(index=False))
print(w.columns.tolist())
