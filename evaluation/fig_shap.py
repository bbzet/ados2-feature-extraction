"""Fig. 1 статьи: средний |SHAP| с 95% бутстрап-интервалами (метки C и метки R), модули 1–3.

Запуск: python -I evaluation/fig_shap.py  ->  paper/medprai/fig_shap.pdf (+ .png для просмотра)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import data as D

EN = {"eye_contact": "Eye contact", "response_to_name": "Response to name", "pointing": "Pointing",
      "showing": "Showing", "ja_initiation": "Initiation of JA", "ja_response": "Response to JA",
      "pretend_play": "Pretend play", "movements_mannerisms": "Mannerisms",
      "interests": "Repetitive interests", "sensory": "Sensory interest", "anxiety": "Anxiety",
      "module_2": "Module 2 (vs 1)", "module_3": "Module 3 (vs 1)"}


def main():
    df = pd.read_csv(D.OUT_DIR / "rq3_shap_importance.csv", encoding="utf-8-sig")
    main_ = df[df["analysis"].str.startswith("Основной")].set_index("feature")
    rules = df[df["analysis"].str.contains("правил")].set_index("feature")
    order = main_.sort_values("mean_abs_shap").index.tolist()
    unknown = [f for f in order if f not in EN]
    assert not unknown, unknown

    y = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    for d, off, mk, col, lab in [(main_, 0.17, "o", "#1f1f1f", "LLM labels (C)"),
                                 (rules, -0.17, "s", "#8a8a8a", "Rule labels (R)")]:
        v = d.loc[order]
        # интервал рисуется как есть (перцентильный CI может не содержать точечную оценку)
        ax.hlines(y + off, v["lo"], v["hi"], color=col, linewidth=1)
        ax.plot(v["mean_abs_shap"], y + off, mk, ms=4, color=col, label=lab)
    ax.set_yticks(y)
    ax.set_yticklabels([EN[f] for f in order], fontsize=8)
    ax.set_xlabel("Mean |SHAP| (CSS points), 95% bootstrap CI", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_xlim(left=0)
    ax.grid(axis="x", color="#dddddd", linewidth=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout()
    out = D.ROOT / "paper" / "medprai" / (D.C_LABELS if D.C_LABELS in ("v33", "api") else "")
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_shap.pdf")
    fig.savefig(out / "fig_shap.png", dpi=200)
    print("written:", out / "fig_shap.pdf")


if __name__ == "__main__":
    main()
