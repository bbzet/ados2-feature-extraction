# ADOS-2 report feature extraction: code, instructions and aggregate results

This repository holds the code and materials for a study that extracts ADOS-2-aligned behavioral features from
free-text Russian ADOS-2 assessment reports. The features are extracted by two methods, a rule-based method (R)
and an LLM (C, Claude Opus 5.5), and compared against expert annotation (RQ1). The extracted features are then
used to find behavioral profiles (RQ2) and in a SHAP analysis of the ADOS-2 comparison score (RQ3).
Authors: Baiastan Zamirbekov, Tattybubu Arap Kyzy (Ala-Too International University, Bishkek). Paper citation will be added once available.

Archive (all versions, resolves to the latest): [https://doi.org/10.5281/zenodo.25044587](https://doi.org/10.5281/zenodo.25044587).
Version 1.0: [https://doi.org/10.5281/zenodo.25044588](https://doi.org/10.5281/zenodo.25044588).

## Contents

| Folder | What it holds |
|---|---|
| `supplement.pdf` | Supplementary material of the paper (Sections S1–S18). |
| `evaluation/` | All analysis scripts (Python 3.11). Every number in the paper is produced by these scripts. |
| `instructions/` | The LLM labelling instruction: final version 3.3 (`instruction_v33.md`) and the post hoc variant 3.4 (`instruction_v34.md`), in which section 4.5 is replaced by the version-3.0 definition. Both are in Russian. Their examples are made-up phrasings, not quotes from reports. |
| `results/` | Aggregate outputs only (see below). |

Contents of `results/`:

- **Primary analysis (paper version):** `results/api_h75/` (RQ1; C labels from guideline 3.3 produced through the vendor API, one report per request, settings logged) and `results/api/` (RQ2, RQ3 and the sensitivity analysis without features 9–12).
  - Second expert on the protocol set: the analysis plan with margins, `results/api_h75/expertB_protocol_plan.md`, was written and its SHA-256 recorded (`expertB_protocol_plan.sha256`, 16 Dec 2026) before expert B's labels were analysed; both files are first published in this version, so the order rests on the authors' records; results in `protocol_expertB*.csv`.
  - Guideline ablation (C0): plan committed before the run (see the commit history); results in `pooled_extra_C0.csv` and `rq1_api_summary_ru.md`.
  - Additional check on the remaining 24 validation reports, labelled by both experts after all analyses were fixed: `val24_check.csv`.
- **Earlier analyses (agent-session labels):** `results/v33_h75/` (labels from guideline 3.3) and `results/h75/` (guideline-version comparisons, DiD, post hoc analysis).
  - Expert reference: 75 reports.
  - Held-out reports: 45 (batches 4–5), annotated independently by two experts without a guideline or codebook; the LLM guideline was already frozen.
- **Earlier analysis:** `results/v33/` and the files directly in `results/`, which use the 45-report reference.
- **Guideline 3.0 labels:** `results/v30_h75/`.
- **Leakage check:** `results/leakage_check.csv` — number of reports whose five report sections (the text given to the methods) contain ADOS-2 score, algorithm, classification or diagnosis terms, for the validation (99), development (403) and protocol (30) sets; counts of 1–9 are shown as `<10`.
- **What is not in it:**
  - report identifiers;
  - report texts;
  - per-child labels and raw LLM outputs;
  - groups smaller than 10 and per-module rows.

## Data availability

The assessment reports, expert labels, method labels and ADOS-2 scores concern minors and are not public. Access
may be possible on request to the data-providing center, subject to the center's approval. The expert annotation
codebook is available from the authors on request. The rules of Method R are in `rules/method_R_rules.md`; the residual-identifier screen is `evaluation/pii_check.py` (counts only, `results/pii_check.csv`).

The scripts expect the data in `stageA/` and in the CSS file named in `evaluation/cohort.py`. See
`evaluation/data.py` for the expected file layout.

## Running

```
pip install -r requirements.txt
H_SET=75 C_LABELS=v33 python -I -X utf8 evaluation/run_eval.py   # RQ1, primary (75-report reference)
H_SET=75 python -I -X utf8 evaluation/run_eval.py                # RQ1 with guideline-3.0 labels
H_SET=75 python -I -X utf8 evaluation/rq1_v33.py                 # 3.3 vs 3.0 vs R
H_SET=75 python -I -X utf8 evaluation/rq1_v33_run2.py            # two 3.3 runs; difference-in-differences
H_SET=75 python -I -X utf8 evaluation/posthoc_v34_ja.py          # post hoc: initiation of joint attention
C_LABELS=v33 python -I -X utf8 evaluation/rq2_clusters.py        # RQ2 (does not use the expert reference)
C_LABELS=v33 python -I -X utf8 evaluation/rq3_shap.py            # RQ3
C_LABELS=v33 python -I -X utf8 evaluation/rq3_extras.py
C_LABELS=v33 python -I -X utf8 evaluation/fig_shap.py
python -I -X utf8 evaluation/leakage_check.py                    # leakage keyword check -> results/leakage_check.csv
H_SET=75 C_LABELS=v33 python -I -X utf8 evaluation/ars_revision_checks.py   # C vs each expert (symmetric contrasts), batch 5 only, Holm, class balance, RQ2 checks
python -I -X utf8 evaluation/audit_agent_logs.py <log_dir> <work_dir> <agent ids>   # which files the labelling sub-agents opened
H_SET=75 python -I -X utf8 evaluation/ars_round2_checks.py   # held-out module mix, batch-4 two runs, upper bounds for kappa=1, eye-contact PABAK
H_SET=75 python -I -X utf8 evaluation/robustness_r13.py            # DiD (features 1-12, annotator B); batch 4 vs 5 incl. v3.0 control; expert agreement by batch; leakage on the C input file

# Paper version (API labels)
python -I -X utf8 evaluation/run_api_labels.py --set all --val <validation99.xlsx>   # C labels through the API (needs an API key)
H_SET=75 C_LABELS=api python -I -X utf8 evaluation/run_eval.py
H_SET=75 C_LABELS=api python -I -X utf8 evaluation/ars_revision_checks.py
H_SET=75 C_LABELS=api python -I -X utf8 evaluation/rq1_api_summary.py
H_SET=75 C_LABELS=api python -I -X utf8 evaluation/sym_contrast_extra.py
H_SET=75 C_LABELS=api python -I -X utf8 evaluation/pooled_extra.py run1,run2 C
H_SET=75 C_LABELS=api python -I -X utf8 evaluation/pooled_extra.py noG_run1,noG_run2 C0
H_SET=75 C_LABELS=api python -I -X utf8 evaluation/r7_pooled_checks.py
H_SET=75 C_LABELS=api python -I -X utf8 evaluation/did_api.py
H_SET=75 C_LABELS=api python -I -X utf8 evaluation/ablation_noguide.py
H_SET=75 C_LABELS=api python -I -X utf8 evaluation/protocol_experts.py
H_SET=75 C_LABELS=api python -I -X utf8 evaluation/protocol_expertB.py
H_SET=75 C_LABELS=api python -I -X utf8 evaluation/protocol_expertB_unflagged.py
H_SET=75 C_LABELS=api python -I -X utf8 evaluation/val24_check.py
python -I -X utf8 evaluation/nlp_distill.py tfidf                       # distilled models D (also: rubert --epochs 8)
python -I -X utf8 evaluation/run_local_llm.py --model qwen3.5:9b --set held
C_LABELS=api python -I -X utf8 evaluation/rq2_clusters.py
C_LABELS=api python -I -X utf8 evaluation/rq3_shap.py
C_LABELS=api python -I -X utf8 evaluation/rq3_simple_sum.py
C_LABELS=api python -I -X utf8 evaluation/sens_no9_12.py
```

- `H_SET=45`, the default, reproduces the earlier 45-report analysis.
- Bootstrap seeds are fixed in the scripts (`evaluation/metrics.py`).
- Labelling runs:
  - `make_batches_v33*.py` split de-identified reports into batches of five under neutral codes;
  - `assemble_v33.py` validates and assembles the returned labels;
  - `make_instruction_v34.py` builds the post hoc instruction.

## License

- Code (`evaluation/`): MIT, see `LICENSE`.
- Instructions and results: CC BY 4.0, see `LICENSE-docs`.
