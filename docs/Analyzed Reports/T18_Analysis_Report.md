# T18 correction pilot — analysis report

Execution verified: 248/248 runs, 144 evaluation, 8 comparisons, 2 matched; archive CRC passed. Runtime 449.5 s. Calibration/development/development validation/evaluation counts: 8/32/64/144. Heart logistic regression, R1, 12 rounds, one evaluation draw and seed 11.

## Attacked comparisons
| Family | DP | Method | Baseline FRR | Candidate FRR | Baseline recall | Candidate recall | Matched |
|---|---|---|---:|---:|---:|---:|---|
| FLTrust | clip | raw | 0 | 0 | 1 | 1 | yes |
| FLTrust | clip | EMA | 0 | 0 | 1 | 1 | yes |
| Zeno | clip | raw | 0 | 0 | 1 | .822917 | no |
| Zeno | clip | EMA | 0 | 0 | 1 | .75 | no |
| FLTrust | eps4 | raw | .027778 | .013889 | .958333 | .916667 | no |
| FLTrust | eps4 | EMA | .027778 | .017361 | .958333 | .958333 | no |
| Zeno | eps4 | raw | .010417 | .010417 | .96875 | .833333 | no |
| Zeno | eps4 | EMA | .010417 | 0 | .96875 | .760417 | no |

FLTrust DP candidates failed development matching; Zeno candidates failed evaluation matching. Neither matched clip comparison improves FRR. No confirmatory efficacy claim. Honest-site attacked DP mean rejection for Hungary: FLTrust baseline .08333, raw 0, EMA .01389; Cleveland .02778, .05556, .05556 respectively. Correction redistributes rejection burden. These are descriptive averages, not independent replicates.

## Privacy
Maximum per-run honest epsilon 3.997460936; zero reported accounting failures. Each site has nominal eps4 sum 384 and delta sum .00096, with clip-only runs present. No joint finite guarantee claimed. Secure RNG disabled for experimentation. Do not claim entire study epsilon 4.

## Tracker recommendation
T18 execution DONE; T19/T20 pending final evidence; T22 descriptive pilot analysis started; T21/T23 await confirmatory protocol/results. Source: uploaded T18 evidence archive, manifest, completion, comparisons, per_site, accounting and verification summary. Original tracker not edited. No training rerun performed.
