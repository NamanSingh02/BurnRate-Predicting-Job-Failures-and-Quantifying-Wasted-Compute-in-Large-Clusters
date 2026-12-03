# Run 2026-12-03_0004_after_issue4b_exclude_crashloop

- Name: `after_issue4b_exclude_crashloop`
- Created: 2026-12-03T00:04:45
- Command: `RUN=after_issue4b_exclude_crashloop EVENTS="data/raw/real/task_events/*.csv.gz" ./run_all.sh`
- Code: commit `08f4c992` **with uncommitted changes** (see config.json)
- Input: 10 file(s) matching `data/raw/real/task_events/*.csv.gz`

Issue 4b: crash-looping jobs removed from BOTH train and test (--exclude_crashloop). Same split time as the run without exclusion.

## Data

- Events read: 1,827,856, window 13.9 hours
- Counted as bad: EVICT/FAIL
- Tasks: 237,860, label rate 10.23%
- Label counts: {'EVICT': 16397, 'BOTH': 1387, 'FINISH': 213522, 'FAIL': 6554}

## Models (test set)

| model | AUC-ROC | AUC-PR |
|---|---|---|
| baseline_user_rate | 0.790 | 0.483 |
| baseline_priority | 0.785 | 0.225 |
| logistic_regression | 0.795 | 0.356 |
| gbt | 0.763 | 0.349 |

Train 162,424 tasks, test 71,504 tasks.

## Cost

- Best threshold 0.38, net savings 33.1% of waste
- Precision 0.307, recall 0.631
- Assumptions: {'cores_per_unit': 32.0, 'price_per_core_hour': 0.04, 'recovery': 0.5, 'false_alarm_overhead': 0.05}

## Files

- `code.diff`
- `config.json`
- `cost_curve.csv`
- `cost_summary.json`
- `data_summary.json`
- `figures`
- `metrics.json`
- Large intermediates (not in git): `data/processed/2026-12-03_0004_after_issue4b_exclude_crashloop/`
