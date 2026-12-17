# Analysis plan: expert B on the 30 protocol-set reports (fixed before B's labels were analysed)

Written 2026-12-16, after receiving `by_expertB_30.xlsx` and checking only its shape and the set of values
(0–3, Unknown), before any comparison of B's labels with P, A (E), C or R. The SHA-256 of this file is recorded
in `expertB_protocol_plan.sha256` at the time of writing; the analysis script prints it before computing.

Already known before this plan (so not blind): A's labels of these texts (E), C, C0 and R against P and against A.

## Data
- B: expert B's labels of the 30 protocol-set report texts, same form as A (report text + 15 feature columns,
  0/1/2/3/Unknown), without protocols, guideline or method labels.
- P: protocol codes mapped to text scales as in S11; features 13–15 in Module 1 only; same cells as the E analysis.

## Primary analysis (non-inferiority, margin fixed here)
1. Pooled raw agreement with P (all P cells with a code, Unknown as its own category):
   D1 = agree(C, P) − mean(agree(A, P), agree(B, P)).
   95% CI from a cluster bootstrap over reports (20,000 resamples, seed 20261204).
   C is non-inferior to the experts against P if the lower bound of D1 > −0.10.
2. Symmetric contrast on the protocol-set texts (all cells where the pair has labels):
   S = mean over features of [ (κw(C,A) + κw(C,B))/2 − κw(A,B) ], features with ≥ 10 known pairs and
   κw(A,B) defined; joint cluster bootstrap over reports (20,000 resamples).
   Non-inferiority if the lower bound of S > −0.10.
Secondary margin for both: −0.05. Both margins are reported whatever the result.

## Descriptive (no tests)
- Per feature: κw(B, P), κw(A, P), κw(C, P); κw(A, B) on the protocol texts; direction of B's disagreements with P
  (above/below), especially pretend play, repetitive interests, initiation of JA.
- Pooled raw agreement of B with P and of A with B.

## Interpretation fixed in advance
- If B, like A, departs from P on pretend play and repetitive interests in the same direction, the gap is attributed
  to what the reports contain, not to one expert's practice.
- If B agrees with P clearly better than A on a feature, the A-based conclusion for that feature is weakened.

Only aggregates are reported; no report IDs; no group under 10.
