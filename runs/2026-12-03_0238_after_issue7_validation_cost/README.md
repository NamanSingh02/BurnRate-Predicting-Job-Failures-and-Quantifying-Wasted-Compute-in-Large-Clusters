# Run 2026-12-03_0238_after_issue7_validation_cost

- Name: `after_issue7_validation_cost`
- Created: 2026-12-03T02:38:27
- Command: `RUN=after_issue7_validation_cost EVENTS="data/raw/real/task_events/*.csv.gz" ./run_all.sh`
- Code: commit `11e115ec` **with uncommitted changes** (see config.json)
- Input: 10 file(s) matching `data/raw/real/task_events/*.csv.gz`

Issue 7: fit on first 85% of the training period, validation = last 15% (isotonic calibration of GBT + threshold choice), test untouched. Nothing refit afterwards. Threshold grid 0.01-0.99. Cost action: non-preemptible capacity, recovery x overhead sensitivity.

## Data

- Events read: 1,827,856, window 13.9 hours
- Counted as bad: EVICT/FAIL
- Tasks: 237,860, label rate 10.23%
- Label counts: {'EVICT': 16397, 'BOTH': 1387, 'FINISH': 213522, 'FAIL': 6554}

## Models (test set)

| model | AUC-ROC | AUC-PR |
|---|---|---|
| baseline_user_rate | 0.784 | 0.480 |
| baseline_priority | 0.799 | 0.255 |
| logistic_regression | 0.791 | 0.351 |
| gbt | 0.754 | 0.410 |
| gbt_calibrated | 0.700 | 0.338 |

Train 141,217 tasks, test 71,547 tasks.

## Cost

- Model gbt_calibrated, threshold 0.04 chosen on validation, net savings 4.6% of test waste
- Precision 0.082, recall 0.999
- Assumptions: {'cores_per_unit': 32.0, 'price_per_core_hour': 0.04, 'recovery': 0.5, 'overhead': 0.05}

## Files

- `calibration.csv`
- `code.diff`
- `config.json`
- `cost_curve.csv`
- `cost_summary.json`
- `data_summary.json`
- `figures`
- `metrics.json`
- `sensitivity.csv`
- Large intermediates (not in git): `data/processed/2026-12-03_0238_after_issue7_validation_cost/`
