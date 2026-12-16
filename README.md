# BurnRate

**Task failure prediction and compute waste analysis with Apache Spark**

## Problem statement

Imagine a server spends 45 minutes processing a batch of photos. Just before it finishes, the cluster scheduler evicts the task to make room for higher-priority work. The task starts over on another server and succeeds. A report that tracks only the final outcome shows a success and misses the 45 minutes of compute lost on the first attempt.

Across millions of tasks, how much compute do failures and evictions waste? Can we identify risky tasks when they enter the queue, and would moving them to more reliable machines save enough to justify the extra cost?

## How BurnRate answers these questions

BurnRate uses PySpark to reconstruct task histories from [Google ClusterData 2011](https://github.com/google/cluster-data/blob/master/ClusterData2011_2.md), Spark MLlib to predict failure or eviction, and Streamlit to explore the costs and benefits of intervening.

Counting retries revealed **55,101 wasted task-hours**, or **2.68×** the 20,548 hours visible from final attempts alone. In our cloud experiment, user history ranked risky tasks best by average precision. A simpler policy based on task priority produced the highest estimated net savings at **33.34% of test-period waste**.

[Quick start](#quick-start) · [Google trace](#run-on-the-google-trace) · [Results](#results) · [Streaming replay](#streaming-replay) · [Saved runs](runs/index.csv)

## Quick start

To explore existing results without installing anything, open the [December 3 local run](runs/2026-12-03_0253_after_issue8_actual_usage/README.md) or its [charts](runs/2026-12-03_0253_after_issue8_actual_usage/figures). The [results below](#results) describe the December 9 cloud run.

To run the full pipeline locally, use **Python 3.12**, **Java 17 or 21**, Git and Bash. On macOS with Homebrew, install the prerequisites in Terminal.

```bash
brew install git python@3.12 openjdk@17
```

Clone the repository and install the Python dependencies.

```bash
git clone https://github.com/NamanSingh02/BurnRate-Predicting-Job-Failures-and-Quantifying-Wasted-Compute-in-Large-Clusters.git BurnRate
cd BurnRate
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Run the following commands from the repository root. In each new terminal, activate the environment with `source .venv/bin/activate`.

```bash
RUN=quickstart ./run_all.sh
python -m streamlit run src/dashboard.py
```

Without `EVENTS`, the script generates synthetic events, trains the models and saves predictions. This checks the pipeline without downloading the Google trace. Synthetic scores are for testing the software only.

Open [localhost:8501](http://localhost:8501) and select the run ending in `_quickstart`. In **Cost what-if**, move the threshold slider to see how many tasks the model flags, how often it is right and how much waste the intervention might recover. Press **Ctrl+C** in Terminal to stop Streamlit.

> A fresh clone includes run summaries and charts. Trained models and prediction files stay under `data/processed/` and are excluded from Git. Select a run you generated locally to enable the interactive cost analysis.

## Run on the Google trace

The reported experiment used parts `00000` through `00009` of 500 from each of 2 tables. The event files describe task lifecycles. The larger usage files provide CPU measurements for the cost analysis. The sample covers 13.92 hours of a 29-day trace.

<details>
<summary><strong>Download and verify the sample</strong></summary>

Run this block from the repository root in the activated environment. It checks files against Google's [checksum manifest](https://storage.googleapis.com/clusterdata-2011-2/MD5SUM) and skips valid downloads. For a smaller events-only run, use `tables = ["task_events"]`.

```bash
python - <<'PY'
import hashlib
from pathlib import Path
from urllib.request import urlopen

base = "https://storage.googleapis.com/clusterdata-2011-2"
tables = ["task_events", "task_usage"]
with urlopen(f"{base}/MD5SUM", timeout=60) as response:
    # Reading the published checksums for both trace tables.
    checksums = {}
    for line in response.read().decode("ascii").splitlines():
        digest, name = line.split(maxsplit=1)
        checksums[name.lstrip("*")] = digest

def verified(path, expected):
    # Checking a file without loading the entire compressed part into memory.
    if not path.is_file():
        return False
    with path.open("rb") as file:
        return hashlib.file_digest(file, "md5").hexdigest() == expected

for table in tables:
    # Downloading missing parts and verifying each before moving it into place.
    for index in range(10):
        key = f"{table}/part-{index:05d}-of-00500.csv.gz"
        path = Path("data/raw/real") / key
        path.parent.mkdir(parents=True, exist_ok=True)
        if not verified(path, checksums[key]):
            temp = path.with_suffix(".partial")
            with urlopen(f"{base}/{key}", timeout=180) as source, temp.open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    target.write(chunk)
            if not verified(temp, checksums[key]):
                raise SystemExit(f"Checksum mismatch for {key}")
            temp.replace(path)
        print("Verified", key)
PY
```

</details>

### Train and evaluate

With both tables downloaded, run the measured-CPU pipeline. The quoted patterns select exactly the 10 parts used in the report, even if the folders contain additional parts.

```bash
RUN=google_10 \
EVENTS="data/raw/real/task_events/part-0000[0-9]-of-00500.csv.gz" \
USAGE="data/raw/real/task_usage/part-0000[0-9]-of-00500.csv.gz" \
./run_all.sh
```

For an events-only run, omit the `USAGE` line and choose a different run name. The cost calculation then uses requested CPU. Once the pipeline finishes, start Streamlit as above or refresh the running dashboard and select the new run.

### What the pipeline does

| Stage | Implementation | Output |
| --- | --- | --- |
| Reconstruct attempts | [Spark SQL window functions](src/build_tasks.py) group events by job ID and task index and pair each schedule with the next event when it ends an attempt. | Task labels, attempt counts and wasted runtime |
| Measure CPU | [Interval join](src/usage_agg.py) assigns usage windows to attempts by midpoint. | CPU consumption for all attempts and for wasted attempts |
| Train and evaluate | [MLlib training](src/train.py) fits logistic regression and gradient-boosted trees (GBT), compares 2 baselines and fits an isotonic calibrator. | Validation and test predictions, saved GBT, calibrator and user rates |
| Estimate costs | [Policy evaluation](src/cost.py) selects a threshold on validation and applies it to later tasks. | Savings curves and sensitivity to recovery and overhead |
| Publish run outputs | [Chart generation](src/make_figures.py) and [run logging](src/runlog.py) record the experiment. | Figures, summaries and a run index |

Each task receives label **1** if any retained event is `FAIL` or `EVICT`, even if a retry finishes. A task receives **0** if it finishes without either event. Tasks already present at trace start and tasks without a usable outcome are excluded. For example, `SUBMIT → SCHEDULE → EVICT → SCHEDULE → FINISH` gives label **1** and counts only the evicted attempt's runtime as waste.

The classifiers use 8 inputs. Scheduling class, priority and requested CPU, memory and disk come from the earliest submission. The [derived features](src/features.py) include the trace hour modulo 24 and memory per CPU. The remaining feature is the user's smoothed failure or eviction rate. Training rows exclude their own outcome from the user counts. Validation and test rows use the same frozen training lookup, with the overall training rate for unseen users.

## Results

The primary experiment ran on December 9, 2026, using [source revision `ce2c2630`](https://github.com/NamanSingh02/BurnRate-Predicting-Job-Failures-and-Quantifying-Wasted-Compute-in-Large-Clusters/commit/ce2c26300a06fffe88d23183b0a6c27a67fab751). The pipeline processed **1,827,856 scheduler events** and **25,152,365 CPU usage records** in 285.8 seconds on 1 AWS Fargate task with 4 vCPUs and 16 GiB of memory. Timing excludes downloads and archive uploads.

Spark reconstructed 279,407 attempts across 237,860 labeled tasks. Of these tasks, 24,338 (10.23%) failed or were evicted at least once. We ordered tasks by earliest submission time, held out the latest 30% for testing and reserved the last 15% of the remaining tasks for validation.

| Period | Tasks | Positive rate | Purpose |
| --- | ---: | ---: | --- |
| Training | 141,300 | 10.56% | Fit classifiers and compute baseline rates |
| Validation | 25,098 | 14.19% | Fit calibration and select cost thresholds |
| Test | 71,462 | 8.18% | Evaluate on later submissions |

### Which tasks are most at risk?

The test set contains 5,849 positives. Low-priority tasks in the free band had a 28% failure or eviction rate, compared with 2.6% in the middle band. The [metrics implementation](src/metrics.py) groups tied scores and reports average precision as PR-AUC. The random ranking reference is 0.082. Higher is better for ranking metrics. A lower Brier score means smaller probability errors.

| Method | ROC-AUC | PR-AUC | Precision at top 5% | Brier score |
| --- | ---: | ---: | ---: | ---: |
| User history | 0.784 | **0.480** | **66.2%** | **0.064** |
| Priority | **0.799** | 0.255 | 31.3% | 0.069 |
| Logistic regression | 0.791 | 0.351 | 53.3% | 0.075 |
| GBT | 0.754 | 0.413 | 53.3% | 0.157 |
| GBT with isotonic calibration | 0.703 | 0.382 | 53.3% | 0.246 |

User history ranked risky tasks best by average precision. For the 16,002 test tasks from users absent during training, every user received the same fallback rate. Priority was more informative on that subset, with ROC-AUC of 0.795 against 0.423 for GBT.

### Would intervention pay off?

We estimated **$157.94 of wasted compute** out of **$1,455.63** in the test period. The scenario assumes 32 cores per normalized CPU unit and $0.04 per core-hour. Moving flagged tasks to more reliable capacity recovers an assumed 50% of their wasted compute and adds a 5% premium to all flagged compute, including false alarms.

```text
Estimated net savings = 0.50 × flagged waste cost − 0.05 × flagged compute cost
```

Each policy uses the threshold that maximized estimated savings on validation. The dollar amounts below are scenario estimates. The baseline rows come from supplementary calculations on saved predictions.

| Policy | Threshold | Test tasks flagged | Precision | Recall | Net savings | Share of waste saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Calibrated GBT | 0.01 | 100% | 8.18% | 100% | $6.19 | 3.92% |
| User history | 0.10 | 31.28% | 18.25% | 69.72% | $47.23 | 29.91% |
| Priority | 0.04 | 22.57% | 27.42% | 75.59% | **$52.66** | **33.34%** |

The calibrated GBT flagged every task, so it saved exactly as much as intervening on all tasks. Priority yielded the largest estimated savings. Average precision weights positive tasks equally, while the cost calculation gives more weight to tasks that waste more compute.

**Why dashboard values can differ.** The interactive slider uses requested CPU and the current sidebar settings. The batch analysis uses measured CPU where available. At the manually explored cloud threshold of 0.17, the model flagged 29.6% of test tasks, with 15.73% precision and 56.88% recall. Changing the threshold leaves the trained model unchanged.

**Why the checked-in results differ.** The [December 3 metrics](runs/2026-12-03_0253_after_issue8_actual_usage/metrics.json) and [cost summary](runs/2026-12-03_0253_after_issue8_actual_usage/cost_summary.json) are from a local run with 71,547 test tasks and a validation-selected threshold of 0.04. The December 9 cloud run (`2026-12-09_0514_cloud_482324982430001`) used slightly different time cutoffs and fitted models. Its full archive is separate from the Git repository.

## Streaming replay

The [Structured Streaming scorer](stream/stream_score.py) loads the saved GBT, calibrator and user rates. The [replay script](stream/replay.py) sends historical submissions in batches of 500. Both commands default to the newest run. After completing the Google trace run, open 2 terminals in the repository root.

**Terminal 1** starts the scorer.

```bash
source .venv/bin/activate
python stream/stream_score.py
```

**Terminal 2** replays up to 3,000 submissions from the same trace.

```bash
source .venv/bin/activate
python stream/replay.py --events "data/raw/real/task_events/part-0000[0-9]-of-00500.csv.gz"
```

Watch the **Live stream** tab for the selected run. To choose an older run, append `--run` followed by the same timestamped folder name to both commands. For synthetic data, omit `--events` and its argument. Stop the scorer with **Ctrl+C**. For a fresh replay, use a new directory with matching `--input` and `--out` values and a new `--checkpoint` directory on the scorer.

## Run artifacts

| Path | Contents |
| --- | --- |
| [`runs/index.csv`](runs/index.csv) | Comparison of completed local experiments |
| `runs/<run_id>/` | Configuration, JSON summaries, CSV curves, calibration, sensitivity and figures |
| `data/raw/` | Downloaded or generated inputs, excluded from Git |
| `data/processed/<run_id>/` | Parquet tables, predictions, GBT, calibrator and lookup data, excluded from Git |

The runner prefixes each name with a timestamp. A duplicate name in the same minute requires a new name. Optional flags include `BUILD_ARGS="--include_kill"`, `TRAIN_ARGS="--exclude_crashloop"` and `COST_ARGS="--recovery 0.75"`. Each changes the experiment, so keep the run ID with any reported result.

## Limitations

- **Timing and leakage.** A task submitted before a cutoff can finish after it. Some historical outcomes used for fitting or calibration would have been unavailable at prediction time. Leaving the current task out of its user's counts only partially addresses this problem.
- **Evaluation.** We reviewed test metrics across iterations. An independent evaluation would require a later, untouched period. Calibration worsened the cloud Brier score from 0.157 to 0.246.
- **Coverage.** The short observation window favors tasks with known outcomes. The single Fargate timing does not establish multi-node scalability. We tested file-based replay only.
- **Economics.** Prices, recovery and overhead are assumptions. The trace does not measure the effect of moving tasks to more reliable capacity.

## AWS deployment

Local training and replay require no AWS account. The cloud deployment uses a separate Fargate training task, a private S3 archive, an ECS dashboard and a shared replay service. The dashboard loads saved results without retraining.

<details>
<summary>Deployment and maintenance</summary>

The deployment files are available on [GitHub main](https://github.com/NamanSingh02/BurnRate-Predicting-Job-Failures-and-Quantifying-Wasted-Compute-in-Large-Clusters/tree/main/deploy). The CloudFormation templates cover storage and ECR, the dashboard service, GitHub OIDC, training and streaming. The deployment requires the matching roles, network configuration and container images.

| GitHub Actions variable | CloudFormation output |
| --- | --- |
| `BURNRATE_DEPLOY_ROLE_ARN` | `DeployRoleArn` |
| `BURNRATE_ECR_URI` | `RepositoryUri` |
| `BURNRATE_SERVICE_ARN` | `ServiceArn` |
| `BURNRATE_S3_BUCKET` | `Bucket` |
| `BURNRATE_EXECUTION_ROLE_ARN` | `ExecutionRoleArn` |
| `BURNRATE_TRAINING_ROLE_ARN` | `TrainingRoleArn` |

- **Deploy dashboard to AWS** runs on pushes to `main` or manual dispatch. It builds the images and updates the dashboard. Replacing an S3 archive alone does not refresh an existing service.
- **Train model in AWS** runs on manual dispatch. It verifies the trace inputs, runs the pipeline, archives results under `runs/history/` and updates the dashboard archive. Additional run archives under `runs/imports/` need unique run IDs, configuration, metrics and matching predictions.
- **Shared replay** uses a separate service. The class demo used a 0.17 threshold. Closing the browser leaves the task running. Use **Stop replay** and confirm the stopped state. Totals can include repeated historical submissions.
- **Costs and access** depend on the deployment. Restrict replay controls before sharing a public endpoint. Stop active tasks and remove unused services, load balancers, images and storage when the deployment is retired.

</details>

## Team

**Distributed Coders** · NYU CS-GY 6513 Big Data · Fall 2026

Upasana Chakraborty, Naman Singh, Raunak Ahmed, Dheeraj Pakala and Ananya Nigam
