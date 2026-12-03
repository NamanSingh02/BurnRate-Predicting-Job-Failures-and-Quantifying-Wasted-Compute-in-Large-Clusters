# Run 2026-12-02_2021_baseline_10parts_before_fixes

- Name: `baseline_10parts_before_fixes`
- Created: 2026-12-02T20:21:02
- Command: `RUN=baseline_10parts_before_fixes EVENTS="data/raw/real/task_events/*.csv.gz" ./run_all.sh`
- Code: commit `f8ece588`
- Input: 10 file(s) matching `data/raw/real/task_events/*.csv.gz`

Original pipeline logic (last attempt only, KILL dropped, time-0 events dropped). Recorded before issues 1-10 so later runs can be compared to it.

## Data

- Events read: 1,827,856, window 13.9 hours
- Tasks: 233,049, label rate 6.17%
- Label counts: {'EVICT': 13642, 'FINISH': 218665, 'FAIL': 742}

## Models (test set)

| model | AUC-ROC | AUC-PR |
|---|---|---|
| baseline_user_rate | 0.958 | 0.871 |
| logistic_regression | 0.911 | 0.695 |
| gbt | 0.959 | 0.811 |

Train 162,963 tasks, test 70,086 tasks.

## Cost

- Best threshold 0.8, net savings 32.1% of waste
- Precision 0.352, recall 0.866
- Assumptions: {'cores_per_unit': 32.0, 'price_per_core_hour': 0.04, 'recovery': 0.5, 'false_alarm_overhead': 0.05}

## Files

- `config.json`
- `cost_curve.csv`
- `cost_summary.json`
- `data_summary.json`
- `figures`
- `metrics.json`
- Large intermediates (not in git): `data/processed/2026-12-02_2021_baseline_10parts_before_fixes/`
