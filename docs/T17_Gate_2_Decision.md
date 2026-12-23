# T17 — Gate 2 decision record
Date: 22 December 2026
Status: Evidence assessment complete; team approval pending.
Decision recommendation: Original Gate 2 NOT MET. Continue T18/T19 as exploratory correction research only if the team approves; preserve original hypothesis and criteria.

## Preserved criterion
The tracker requires a positive DP × reference interaction of at least +10 percentage points with a confidence interval above zero. The interaction is (R3 − R1 at epsilon 4) − (R3 − R1 at clip), on honest-site rejection in clean FLTrust runs, with the reference sick count fixed.

## Evidence (T16, main stage only)
Values in percentage points; interval endpoints as reported. Confidence level/method not documented in report.

| Site | Sick count | Interaction | Interval low | Interval high | Reported Holm p | Gate |
|---|---:|---:|---:|---:|---:|---|
| Cleveland | 11 | -1.52 | -3.84 | 0.40 | .4141 | Not met |
| Cleveland | 13 | -4.92 | -9.88 | -0.20 | .2520 | Not met |
| Cleveland | 16 | -1.16 | -3.72 | 1.64 | .8984 | Not met |
| Hungary | 11 | -5.00 | -7.72 | -2.56 | .0234 | Not met |
| Hungary | 13 | -7.08 | -11.56 | -2.40 | .0859 | Not met |
| Hungary | 16 | -2.64 | -5.84 | 0.64 | .5156 | Not met |
| Switzerland | 11 | -8.76 | -22.72 | 1.40 | .4141 | Not met |
| Switzerland | 13 | +4.28 | -0.80 | 9.56 | .2520 | Not met |
| Switzerland | 16 | +3.52 | -0.24 | 7.52 | .5156 | Not met |
| VA | 11 | +7.16 | -0.48 | 15.08 | .3926 | Not met |
| VA | 13 | -4.80 | -8.36 | 0.24 | .2520 | Not met |
| VA | 16 | -0.72 | -2.52 | 1.52 | .8984 | Not met |

Zero of 12 contrasts pass. Maximum positive point estimate is +7.16 pp (VA, 11 sick), with reported low -0.48 pp. All three positive intervals cross zero. Hungary at 11 sick is negative and passes the reported per-sick-count Holm family; all-12 Holm p approximately .0703. Neither equivalence nor absence of a general interaction is established.

## Separate empirical observations
- FLTrust clean main-site FRR: 4.90% clip vs 10.29% eps4 (+5.39 pp).
- Switzerland clean rejection: 4.22% vs 23.75% (+19.53 pp); excluded from main-site FRR.
- FLTrust A1 recall: 99.38% vs 91.92% (-7.46 pp); A2: 98.78% vs 91.25% (-7.53 pp).
- Zeno b=1 forces one rejection each round, so clean all-site FRR is 25% by design.
- Reference label prevalence shifts rejection; the positive DP × reference interaction criterion is distinct.
- Diagnostic smoothing motivates exploration; no held-out real correction result exists. Paired synthetic combined EMA has 5.4% clean FRR, 5.8% attacked FRR and 75.1% recall; Hungary recall 0.4%, so no matched-recall improvement established.

## Research governance and next step
1. Team approve Gate 2 NOT MET and decide whether to continue exploratory E4; retain the original hypothesis and report it as not supported by available evidence, not disproved.
2. Freeze T28 provenance, metric scopes, privacy accounting and corrected run IDs. For any separately specified confirmatory tests, decide the primary endpoints, CI construction and multiplicity family before new data are inspected. Ten reference draws reuse 97 distinct records; distinguish paired draw effects from independent patients. A new analysis is not a retrospective replacement for Gate 2.
3. Preserve baseline policies, correct T18 aggregation edge cases and Zeno scoring; complete attacked T27 controls.
4. Independently calibrate and select thresholds; pilot real E4 at matched malicious recall and privacy, with all-site/main-site FRR and per-attacker recall. Preserve the held-out confirmation seeds.
5. Report findings with limitations; require team approval before closing T17.

## Suggested report wording
Under the original Gate 2 rule, no observed DP × reference interaction reached a positive 10-percentage-point effect with an interval wholly above zero. Thus, the hypothesized amplification of reference-induced honest-site rejection by DP is not supported by these experiments. DP-associated rejection and attack-detection degradation were observed separately and motivate exploratory trust calibration, whose efficacy remains to be established.

Sources: Research task tracker.xlsx, Tasks T16/T17 and Results E2; federated_learning_experiment_report.md, sections 8, 10 and 11. Original T16 point estimates and report intervals used; no new training or inferential analysis performed. Prior ZIP audit established implementation details but contained no historical CSVs.
