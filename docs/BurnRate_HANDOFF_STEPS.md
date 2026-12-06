# BurnRate measured CPU run

Run `2026-12-03_0253_after_issue8_actual_usage` uses the first ten parts of the Google ClusterData 2011 task event and CPU usage tables. The repository includes the [run summary](../runs/2026-12-03_0253_after_issue8_actual_usage/README.md), [evaluation metrics](../runs/2026-12-03_0253_after_issue8_actual_usage/metrics.json), and [figures](../runs/2026-12-03_0253_after_issue8_actual_usage/figures).

To open the dashboard, either restore the team's saved artifacts or rebuild them from the public trace. Both paths start at the repository root.

## How the tasks were split

The pipeline orders tasks by first submission time and reserves the last 30% for testing. It takes the last 15% **of the earlier 70%** for calibration and threshold selection. That leaves 85% of the earlier period for fitting the models.

| Period | Target share of all tasks | Recorded tasks |
| --- | ---: | ---: |
| Model fitting | 59.5% | 141,217 |
| Validation | 10.5% | 25,096 |
| Testing | 30% | 71,547 |
| Total | 100% | 237,860 |

Spark estimates the timestamp cutoffs using approximate quantiles, so the recorded counts vary slightly from the targets. The boosted-tree model used 60 iterations and a maximum depth of 5. See the [training code](../src/train.py) and [recorded configuration](../runs/2026-12-03_0253_after_issue8_actual_usage/config.json).

## Set up the environment

The reference run used Python 3.12, PySpark 4.3.0 and Java 17 on Apple Silicon. The team merged the measured CPU implementation in [PR #3](https://github.com/NamanSingh02/BurnRate-Predicting-Job-Failures-and-Quantifying-Wasted-Compute-in-Large-Clusters/pull/3). The corresponding implementation commit is `e3da231`.

For a fresh checkout on macOS with Homebrew, run these commands in Terminal.

```bash
brew install git openjdk@17 python@3.12
git clone https://github.com/NamanSingh02/BurnRate-Predicting-Job-Failures-and-Quantifying-Wasted-Compute-in-Large-Clusters.git BurnRate
cd BurnRate
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt 'pyspark==4.3.0'
```

For an existing setup, open Terminal in the repository root and run `source .venv/bin/activate`.

## Option A — Restore the saved run

Request the run archive from the project team. Git excludes the raw trace and processed Spark artifacts. For the original archive saved in Downloads, extract the data directories with the following commands. The `-n` flag preserves existing files.

```bash
RUN_ID=2026-12-03_0253_after_issue8_actual_usage
unzip -n "$HOME/Downloads/BurnRate_${RUN_ID}.zip" 'data/*' -d .
ls "data/processed/$RUN_ID"
```

For an already extracted handoff, copy its `data/processed/<run-id>/` and `data/raw/real/` directories into the matching paths under the repository root.

| Files under `data/processed/<run-id>/` | Purpose |
| --- | --- |
| `test_preds/` | Dashboard and row-level test results |
| `val_preds/` | Calibration and threshold analysis |
| `model_gbt/`, `calibrator_isotonic/`, `user_rates/` | Scoring replayed submissions |
| `tasks/`, `attempts/` | Task labels and execution history |
| `usage_per_task/` | Measured CPU aggregates for cost analysis |

The replay also reads the ten compressed files in `data/raw/real/task_events/`. To inspect the 71,547 test predictions before opening the dashboard, run the following from the repository root.

```bash
python - <<'PY'
import pandas as pd

predictions = pd.read_parquet("data/processed/2026-12-03_0253_after_issue8_actual_usage/test_preds")
print(predictions.shape)
print(predictions.head())
PY
```

Continue to **Open the dashboard**.

## Option B — Rebuild from the public trace

The full measured CPU calculation requires both tables. The raw `task_usage` download is approximately 880 MB. The archive includes the processed usage aggregates, so this download is only needed to rebuild them.

From the repository root, download parts 00000–00009 and verify each file against the trace's checksum list. Existing files with matching checksums are reused.

```bash
(
  set -e
  base=https://storage.googleapis.com/clusterdata-2011-2
  mkdir -p data/raw/real
  cd data/raw/real
  curl -fsSL "$base/MD5SUM" -o MD5SUM
  curl -fsSL "$base/schema.csv" -o schema.csv
  for table in task_events task_usage; do
    mkdir -p "$table"
    for i in {0..9}; do
      file="$table/part-0000${i}-of-00500.csv.gz"
      expected=$(awk -v name="*$file" '$2 == name {print $1}' MD5SUM)
      test -n "$expected"
      if [ -f "$file" ] && [ "$(md5 -q "$file")" = "$expected" ]; then
        continue
      fi
      curl -fSL "$base/$file" -o "$file.part"
      test "$(md5 -q "$file.part")" = "$expected"
      mv "$file.part" "$file"
    done
  done
  echo "Verified all 20 trace files."
)
```

After the verification message, run the pipeline. These patterns select only the ten parts in each table, even if the directory contains additional parts.

```bash
RUN=after_issue8_actual_usage \
EVENTS='data/raw/real/task_events/part-0000[0-9]-of-00500.csv.gz' \
USAGE='data/raw/real/task_usage/part-0000[0-9]-of-00500.csv.gz' ./run_all.sh
```

The pipeline prints a new timestamped run ID. Use that ID in the dashboard and both replay commands below when working with the rebuilt run.

## Open the dashboard

```bash
python -m streamlit run src/dashboard.py
```

Open [localhost:8501](http://localhost:8501) and select the run in the sidebar. Keep the terminal open while viewing the dashboard.

**Cost figures:** The dashboard currently prices requested CPU. The [saved cost summary](../runs/2026-12-03_0253_after_issue8_actual_usage/cost_summary.json) uses measured CPU wherever available and falls back to requested CPU. For the reference run, the dashboard shows about $285 in test waste and the measured estimate is $157.94. The scenario assumes 32 cores per CPU unit, $0.04 per core-hour, 50% recovery and a 5% premium on flagged compute.

## Replay historical submissions

Open two additional terminals in the repository root. Start the scorer in the first terminal.

```bash
source .venv/bin/activate
python stream/stream_score.py --run 2026-12-03_0253_after_issue8_actual_usage
```

Start the replay in the second terminal.

```bash
source .venv/bin/activate
python stream/replay.py --run 2026-12-03_0253_after_issue8_actual_usage \
  --events 'data/raw/real/task_events/part-0000[0-9]-of-00500.csv.gz'
```

Watch the batches in the dashboard's **Live stream** tab. Press Control+C in the scorer and dashboard terminals when finished.
