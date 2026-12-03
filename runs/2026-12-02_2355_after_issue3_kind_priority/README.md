# Run 2026-12-02_2355_after_issue3_kind_priority

- Name: `after_issue3_kind_priority`
- Created: 2026-12-02T23:55:29
- Command: `RUN=after_issue3_kind_priority EVENTS="data/raw/real/task_events/*.csv.gz" ./run_all.sh`
- Code: commit `47ba37ad` **with uncommitted changes** (see config.json)
- Input: 10 file(s) matching `data/raw/real/task_events/*.csv.gz`

Issue 3: fail_kind EVICT/FAIL/BOTH/FINISH, priority_band, per-kind and per-band AUCs, priority-only baseline. Label EVICT/FAIL (KILL not counted). GBT trained on rows in a fixed order (reproducible).

## Data

- Events read: 1,827,856, window 13.9 hours
- Counted as bad: EVICT/FAIL
- Tasks: 237,860, label rate 10.23%
- Label counts: {'EVICT': 16397, 'BOTH': 1387, 'FINISH': 213522, 'FAIL': 6554}

## Models (test set)

| model | AUC-ROC | AUC-PR |
|---|---|---|
| baseline_user_rate | 0.788 | 0.482 |
| baseline_priority | 0.799 | 0.255 |
| logistic_regression | 0.794 | 0.351 |
| gbt | 0.766 | 0.547 |

Train 166,313 tasks, test 71,547 tasks.

## Cost

- Best threshold 0.23, net savings 31.1% of waste
- Precision 0.454, recall 0.553
- Assumptions: {'cores_per_unit': 32.0, 'price_per_core_hour': 0.04, 'recovery': 0.5, 'false_alarm_overhead': 0.05}

## Files

- `code.diff`
- `config.json`
- `cost_curve.csv`
- `cost_summary.json`
- `data_summary.json`
- `figures`
- `metrics.json`
- Large intermediates (not in git): `data/processed/2026-12-02_2355_after_issue3_kind_priority/`
