# Run 2026-12-02_2027_after_issue1_retries

- Name: `after_issue1_retries`
- Created: 2026-12-02T20:27:00
- Command: `RUN=after_issue1_retries EVENTS="data/raw/real/task_events/*.csv.gz" ./run_all.sh`
- Code: commit `f8ece588` **with uncommitted changes** (see config.json)
- Input: 10 file(s) matching `data/raw/real/task_events/*.csv.gz`

Issue 1: all attempts counted (SCHEDULE paired with next ending event); label = any EVICT/FAIL; tasks present at trace start (time 0) excluded; cost waste = wasted_runtime_sec over all attempts.

## Data

- Events read: 1,827,856, window 13.9 hours
- Tasks: 237,860, label rate 10.23%
- Label counts: {'EVICT': 17784, 'FINISH': 213522, 'FAIL': 6554}

## Models (test set)

| model | AUC-ROC | AUC-PR |
|---|---|---|
| baseline_user_rate | 0.788 | 0.482 |
| logistic_regression | 0.794 | 0.351 |
| gbt | 0.742 | 0.540 |

Train 166,313 tasks, test 71,547 tasks.

## Cost

- Best threshold 0.16, net savings 31.1% of waste
- Precision 0.425, recall 0.554
- Assumptions: {'cores_per_unit': 32.0, 'price_per_core_hour': 0.04, 'recovery': 0.5, 'false_alarm_overhead': 0.05}

## Files

- `code.diff`
- `config.json`
- `cost_curve.csv`
- `cost_summary.json`
- `data_summary.json`
- `figures`
- `metrics.json`
- Large intermediates (not in git): `data/processed/2026-12-02_2027_after_issue1_retries/`
