# T18, T19 and T20: actual federated-learning experiments

Researcher: run from the existing FINAL YEAR root with the existing .venv.
This patch adds new files only. It requires the already verified T18 correction.py
(from T18_Corrected_Code.zip) and unchanged baseline aggregators.py, attacks.py,
fl_common.py and dp_pilot.py. It never rewrites historical results_v3 files.

## 1. Install and preflight

Extract this ZIP into the FINAL YEAR root. The new modules are:
- baselines/Failure_Correction/research_protocol.py
- baselines/Failure_Correction/run_research.py
- baselines/Failure_Correction/check_research_outputs.py
- tests/test_research_protocol.py

Run:
    python -m tests.test_research_protocol
    python -m tests.test_correction
    python -m tests.test_aggregators
    python -m tests.test_attacks
    python -m baselines.Failure_Correction.run_research --stage t18 --check

Expected protocol test terminator: 34 protocol checks passed (no FL training).
The preflight imports the actual torch/opacus/sklearn environment and checks
the existing heart_ready.csv, scaler_stats.json, hospital labels, feature
schema, and feasibility of exact reference draws. It does not train.

## 2. Actual runs in order

    python -m baselines.Failure_Correction.run_research --stage t18
    python -m baselines.Failure_Correction.check_research_outputs --stage t18 --zip T18_Evidence.zip

The T18 pilot runs 12 rounds with true local DP-SGD, independent clean
calibration, baseline development trajectories, end-to-end development
validation, original FLTrust/Zeno and corrected combined variants (EMA off/on),
FedAvg and median controls, R1, clipping and eps4, A1/A2 across all four sites,
and held-out pilot seed 11. It contains 248 actual training runs, not 248 tests.

Then:
    python -m baselines.Failure_Correction.run_research --stage t19 --profile standard
    python -m baselines.Failure_Correction.check_research_outputs --stage t19 --zip T19_Evidence.zip

T19 E4 standard is an explicitly scoped exploratory design: rounds 50, eval
seeds 11/22/33, one held-out reference draw per R1/R3 (16 sick out of 24), clip
and eps4, clean plus A1/A2 attacking each hospital, FLTrust and Zeno families,
original baselines and original/reference/noise/both threshold variants with
EMA on/off, and FedAvg/median controls. Baseline and candidate pairs share model
initialization, sampling seeds, reference and case; DP noise streams are
distinct. Standard grid is 2,752 runs; user laptop may take many hours. Stop
with Ctrl+C and rerun exactly the same command to resume finished runs.
The larger full profile uses seeds 11/22/33/44/55 and 3 evaluation draws; use
only if the research team predeclares that scope and compute is available.

Then:
    python -m baselines.Failure_Correction.run_research --stage e3 --profile standard
    python -m baselines.Failure_Correction.check_research_outputs --stage e3 --zip T20_E3_Evidence.zip

E3: actual one-hidden-layer MLP (32 ReLU units), frozen heart data, independent
calibration and development selection under the MLP, original FLTrust and
Zeno plus prespecified BOTH+EMA candidate; matched controls. Standard: 792
runs. Original logreg E4 and MLP sensitivity are not the same model family.

## 3. T20 E5 CDC benchmark — use the supplied alpha files

The user confirmed existing files data/processed/cdc_alpha1p0_ready.csv and
data/processed/cdc_alpha0p3_ready.csv. Use the original prepared client and split
assignments; DO NOT generate replacements. The loader checks the expected file
name, 10,000 unique row IDs, 10 clients, four roles, binary target and finite
features. It uses existing R1_balanced / R3_skewed flags to determine reference
mix proportions/sizes and redraw independently within the existing reference
pool with a matched sick count. If the stored reference budgets differ or
draws are infeasible, the preflight aborts rather than changing the design.
Actual role counts, source hash and frozen assignment hash are recorded. The
declared alpha is taken from the prepared filename and should be corroborated
from prepare_cdc.py; the filename alone does not prove the generation method.

CDC_FEATURES.json is the explicit 21-feature list taken from the provided
cdc_kappa100_ready.csv header. The alpha CSVs themselves were not supplied
here. Preflight validates these features, client/row/split/label and reference
flags in the actual alpha files before executing. It never uses these metadata
columns as features. Existing source data are not overwritten. Default scaling
uses the public reference pool only. Add --cdc-already-scaled to every E5 command
only if the original preparation script confirms the existing approved scaling
should be reused.

Preflight both:
    python -m baselines.Failure_Correction.run_research --stage e5 --cdc-source data/processed/cdc_alpha1p0_ready.csv --cdc-alpha 1.0 --cdc-frozen-partition --cdc-feature-json CDC_FEATURES.json --check
    python -m baselines.Failure_Correction.run_research --stage e5 --cdc-source data/processed/cdc_alpha0p3_ready.csv --cdc-alpha 0.3 --cdc-frozen-partition --cdc-feature-json CDC_FEATURES.json --check

Then run the same commands without --check:
    python -m baselines.Failure_Correction.run_research --stage e5 --cdc-source data/processed/cdc_alpha1p0_ready.csv --cdc-alpha 1.0 --cdc-frozen-partition --cdc-feature-json CDC_FEATURES.json
    python -m baselines.Failure_Correction.run_research --stage e5 --cdc-source data/processed/cdc_alpha0p3_ready.csv --cdc-alpha 0.3 --cdc-frozen-partition --cdc-feature-json CDC_FEATURES.json

Standard E5 uses two attack sites (one ordinary client and the client with
the highest R3 representation) and two evaluation seeds (11/22); full covers
all 10 attackers, five seeds and three draws. Report the scope used. Standard
is 320 actual runs per alpha.

    python -m baselines.Failure_Correction.check_research_outputs --stage all --zip T18_T19_T20_Research_Evidence.zip

## 4. Output and completion

Outputs are isolated from prior experiments under data/results_correction/:
t18_heart_pilot, t19_heart_standard, e3_heart_standard,
e5_cdc_alpha_1_standard, e5_cdc_alpha_0.3_standard (or full suffix).
Each contains:
- manifest.json: configuration, source/data hashes, seed split, methods and reference design
- reference_manifest.csv: chosen-row hash, site counts and prevalence per stage/draw
- frozen_selection.json, selection.csv: clean fit, development-only score replay k,
  actual dev recall validation, frozen candidate threshold before evaluation
- runs.csv, per_site.csv, comparisons.csv: true evaluation metrics, FRR, recall,
  site F1/AUC, effective weight attenuation, per-client sigma and epsilon
- privacy_ledger.csv and accounting_summary.json: attempted releases and per-run nominal accounting
- completion.json: planned and observed counts, epsilon checks, comparisons and completion decision

Send the checker-generated evidence ZIP, NOT the entire results directory.
The checker includes only these summary files; it excludes private noise seeds,
per-round score traces, patient data and model parameters. Do not share the
private_noise_seeds folder. Use a new evidence ZIP filename if the existing one
already exists.

T18 completion evidence: t18 completion true and checker verified, alongside
existing local regression tests.
T19 completion evidence: T19 completion true and checker verified, all eight
threshold configurations evaluated, paired comparison and unmatched recall
results explicitly reported, controls and reference conditions recorded.
T20 completion evidence: E3 plus both alpha E5 completion true and checker
verified on actual data; report the standard/full scope and limitations.
Completion marks execution, NOT hypothesis acceptance; unmatched recall or
poor site performance may be negative research findings rather than code defects.

## 5. Methodological and execution limitations

- No original Gate 2 revision. Exploratory runs, not confirmatory seeds 101–105.
- Clean calibration and attacked development trajectories are independent runs
  but use the same protected patient population; reference draws can overlap
  across distinct draw seeds because they use one finite public reference pool.
- Calibration fits validated finite score trajectories with invalid rows explicitly
  omitted after chronological EMA and burn-in. Candidate threshold selection uses
  baseline development score replay against original baseline recall; a proxy does
  not guarantee end-to-end match. Actual development and paired held-out recall
  must each differ by no more than 5 percentage points for matched comparison.
  No tuning after evaluation begins; unmatched cases are retained and labeled.
- Baseline FedAvg and median have no rejection decision, so FRR/recall are N/A.
  Original fixed-b=1 Zeno remains distinct from experimental zero-threshold Zeno.
- AUC only if >=5 per class, per existing fl_common.site_metrics. Main heart
  metrics exclude Switzerland; honest FRR also excludes the attacker.
- Same C=1, LR=.01, batch 8, one epoch/round, RDP, delta=1e-5, Poisson sampling
  as prior heart DP pilot. The runner uses generalized DPClient for MLP support
  and independently seeded experimental noise streams. Strict per-honest-client
  actual epsilon <=4 check. Clip-only offers no DP, repeated releases compose,
  and neither the nonsecure experimental RNG nor prior experiments are certified
  as a public release privacy guarantee. Account for earlier releases separately.
- This workspace lacked torch, opacus and the actual datasets. Pure protocol
  tests (34) and mock orchestration passed; real training, dependency compatibility
  and actual data feasibility must be established by local preflight and runs.
  Do not interpret protocol tests as actual FL results. If a run errors, preserve
  output and send the exact traceback. The runner does not fabricate any metrics.
