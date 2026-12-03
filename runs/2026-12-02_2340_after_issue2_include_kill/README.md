# Run 2026-12-02_2340_after_issue2_include_kill

- Name: `after_issue2_include_kill`
- Created: 2026-12-02T23:40:34
- Command: `RUN=after_issue2_include_kill EVENTS="data/raw/real/task_events/*.csv.gz" ./run_all.sh`
- Code: commit `e90b4777` **with uncommitted changes** (see config.json)
- Input: 10 file(s) matching `data/raw/real/task_events/*.csv.gz`

Issue 2: same as after_issue1_retries but KILL counted as bad (--include_kill): label and wasted runtime.

## Data

- Events read: 1,827,856, window 13.9 hours
- Counted as bad: EVICT/FAIL/KILL
- Tasks: 286,161, label rate 27.03%
- Label counts: {'KILL': 53005, 'EVICT': 17784, 'FINISH': 208818, 'FAIL': 6554}

## Models (test set)

| model | AUC-ROC | AUC-PR |
|---|---|---|
| baseline_user_rate | 0.688 | 0.542 |
| logistic_regression | 0.696 | 0.522 |
| gbt | 0.651 | 0.470 |

Train 200,110 tasks, test 86,051 tasks.

## Cost

- Best threshold 0.05, net savings 20.8% of waste
- Precision 0.379, recall 0.757
- Assumptions: {'cores_per_unit': 32.0, 'price_per_core_hour': 0.04, 'recovery': 0.5, 'false_alarm_overhead': 0.05}

## Files

- `code.diff`
- `config.json`
- `cost_curve.csv`
- `cost_summary.json`
- `data_summary.json`
- `figures`
- `metrics.json`
- Large intermediates (not in git): `data/processed/2026-12-02_2340_after_issue2_include_kill/`
