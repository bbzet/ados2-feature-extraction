# Guideline ablation (C0): analysis plan, written before the API run

Written 2026-12-16, before any C0 label existed. Post hoc with respect to the study (all reference labels,
H, P and E, already existed and had been analysed), but specified before this run.

## Condition
- **C0** — the same model (claude-opus-5-5), effort medium, adaptive thinking, JSON schema, one report per request
  and the same input formatting as C (v3.3, run1/run2). The system prompt gives only what the experts had:
  the 15 feature names (4.1–4.15), the levels 0/1/2/3/«Неизвестно», and «levels correspond to ADOS-2 item codes».
  No guideline, no level definitions, no rule for features 9–12, no examples.
  Prompt: `evaluation/run_api_noguide.py` (SYSTEM), sha256 prefix 35613678eda5.
- Reports: 99 validation reports (54 in parts 1–3, 45 held-out in parts 4–5) and 30 protocol reports, once
  (`noG_run1`); the 45 held-out reports a second time (`noG_run2`). 174 requests.

## Analyses (all reported, whatever the result)
1. **Held-out, 45 reports, 14 features (friendships excluded as for C).** Per feature κw(C0,A), κw(C0,B);
   symmetric contrast mean(κw(C0,A), κw(C0,B)) − κw(A,B); paired difference κw(C0,A) − κw(C,A); pooled over
   features. Cluster bootstrap over reports, 2000 resamples, seed 20261204; Holm adjustment for the
   per-feature paired differences.
2. **Protocol set, 30 reports.** Raw agreement and κw of C0 with P, next to C and E; pooled paired difference
   C − C0 against P (bootstrap). Direction of disagreement with P on initiation of joint attention
   (C0 above / below P).
3. **Unknown.** Share of «Неизвестно» per feature for C0. Sensitivity: «Неизвестно» on features 9–12 recoded
   to 0 (the experts used no Unknown on 9–12), analyses 1–2 repeated.
4. **Run-to-run.** Raw agreement C0 run1 vs run2 on the 45 held-out reports.
5. **Version baseline.** Agreement of C0 with H on parts 1–3 minus on held-out parts 4–5, next to the same gap
   for C (v3.3) and v3.0; this checks whether the gap seen for the guideline versions also appears without
   any guideline (i.e. reflects the parts, not the guideline).

## Reading of outcomes (fixed in advance)
- C0 close to C against H and P → the guideline adds little; the concern that agreement comes from tuning the
  guideline to these experts is weakened.
- C0 lower against H but similar against P → the guideline mainly transfers the local convention of the
  experts, not instrument knowledge.
- C0 lower against both → the guideline adds measurable value beyond the model's prior knowledge of ADOS-2.
- C0 higher against P on initiation of joint attention → supports the view that the broad v3.1+ definition
  causes the over-rating of this feature.
