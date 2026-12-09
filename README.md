# BurnRate: predicting failed and evicted tasks in a Google cluster

> **Who this is for:** everyone on the team, including people who don't write code.
> Sections 1–4 explain the project in plain English. Sections 5–9 walk you through running it,
> one copy-paste step at a time. Sections 10 onwards are reference material.

---

## Contents

1. [The project in one minute](#1-the-project-in-one-minute)
2. [Words you will hear (glossary)](#2-words-you-will-hear-glossary)
3. [The data we use](#3-the-data-we-use)
4. [How the pipeline works, step by step](#4-how-the-pipeline-works-step-by-step)
5. [One-time setup on your Mac](#5-one-time-setup-on-your-mac)
6. [Download the data](#6-download-the-data)
7. [Run the pipeline](#7-run-the-pipeline)
8. [Where the results go (run folders)](#8-where-the-results-go-run-folders)
9. [Open the dashboard and the live demo](#9-open-the-dashboard-and-the-live-demo)
10. [What we have found so far](#10-what-we-have-found-so-far)
11. [Project status and to-do list](#11-project-status-and-to-do-list)
12. [Team rules](#12-team-rules)
13. [Troubleshooting](#13-troubleshooting)
14. [Frequently asked questions](#14-frequently-asked-questions)
15. [Reference: files, design choices, known limits](#15-reference-files-design-choices-known-limits)

---

## 1. The project in one minute

Google runs huge clusters: thousands of machines shared by thousands of programs. Every program is split
into **tasks** that are sent to the cluster. Most tasks finish normally, but some:

- **fail**: the task crashes on its own (a bug, bad input, running out of memory), or
- **get evicted**: the cluster kicks the task off its machine, usually to make room for something more
  important.

Either way, the computer time that task used **is wasted**, and the task often has to start again,
wasting more each time.

**BurnRate asks two questions:**

1. **Can we predict, at the moment a task is submitted, whether it will fail or be evicted?**
   We only use what is known at that moment (who submitted it, its priority, how much CPU and memory it
   asks for, the time of day). We never peek at what happens later.
2. **How much money would that prediction save?** We turn wasted compute into dollars, then ask: "if we
   moved the risky tasks to safer machines, how much waste would we avoid, and what would it cost?"

An analogy: an airline predicting which passengers will miss their flight, using only what it knows at
booking time, then working out whether overbooking those seats saves money.

**Tools we use:** Apache **Spark** (processes millions of rows in parallel; it's the "big data" part),
Spark **MLlib** (machine learning inside Spark), Spark **Structured Streaming** (scores tasks as they
arrive, for the live demo), **pandas** (small tables), and **Streamlit** (the dashboard web page).

---

## 2. Words you will hear (glossary)

| Word | Plain-English meaning |
|---|---|
| **Cluster** | A large group of machines that act like one big computer. |
| **Job** | One program someone runs on the cluster. A job is made of one or more tasks. |
| **Task** | One piece of a job that runs on one machine. This is what we predict for. |
| **Event** | A line in the data saying something happened to a task, such as "submitted" or "finished". |
| **SUBMIT** (code 0) | The task was handed to the cluster and is waiting for a machine. |
| **SCHEDULE** (code 1) | The task was given a machine and started running. |
| **EVICT** (code 2) | The cluster removed the task from its machine. **Bad for us.** |
| **FAIL** (code 3) | The task crashed. **Bad for us.** |
| **FINISH** (code 4) | The task completed normally. **Good.** |
| **KILL** (code 5) | A user or the parent job cancelled the task. Usually a human decision, so not counted as bad by default. |
| **LOST** (code 6) | The cluster lost track of the task. Rare; none in our current sample. |
| **Codes 7, 8** | "Update" events (a task's settings changed). They are ignored. |
| **Attempt** | One run of a task, from SCHEDULE to its ending. A task evicted twice and then finished had 3 attempts. |
| **Priority** | How important the task is, 0 (lowest) to 11 (highest). 0–1 = "free", 9–11 = "production". Low-priority tasks get evicted to make room for high-priority ones. |
| **Scheduling class** | How sensitive the task is to delays (0 = batch work, 3 = very latency-sensitive). |
| **Label** | The answer we try to predict: **1** = the task failed or was evicted at least once, **0** = it finished cleanly. |
| **Feature** | An input to the model: priority, CPU request, memory request, hour of day, the user's past failure rate, and so on. |
| **Model** | A formula learned from past data that turns features into a probability of failure. |
| **Baseline** | A deliberately simple "model" to compare against. Ours: "how often has this user's tasks failed before?" If the real model can't beat it, the real model isn't worth it. |
| **Logistic regression (LR)** | A simple, classic model: a weighted sum of the features. |
| **Gradient-boosted trees (GBT)** | A stronger model made of many small decision trees, each fixing the mistakes of the previous ones. |
| **Train / test split** | We learn from the earlier 70% of tasks (train) and grade on the later 30% (test). Splitting by time imitates real life: you only ever predict the future. |
| **Validation set** | The last 15% of the training period, held back from model training. We use it to make choices (the alert threshold, the calibration) so that the test set is never used for any choice. |
| **Leakage** | When information from the future, or from the answer itself, sneaks into the inputs. It makes results look too good. We work hard to avoid it. |
| **Probability / score** | The model's output, from 0 to 1: how likely it thinks the task is to fail. |
| **Threshold** | The cut-off where we "flag" a task. For example, flag if probability ≥ 0.16. |
| **Precision** | Of the tasks we flagged, what share really failed. High precision = few false alarms. |
| **Recall** | Of the tasks that really failed, what share we flagged. High recall = few misses. |
| **AUC-ROC** | One number for how well the model ranks failing tasks above good ones. 0.5 = coin flip, 1.0 = perfect. |
| **AUC-PR** | Similar, but focused on the rare "bad" tasks. A random guess scores the failure rate (about 0.08 here), so judge AUC-PR against that, not against 0.5. |
| **Calibration** | Whether "30% risk" really means about 30 out of 100 such tasks fail. Matters for the cost model. |
| **Isotonic calibration** | A correction step that re-maps the model's scores so they match observed rates, keeping their order. We fit it on the validation set. |
| **Core-hour** | One CPU core used for one hour. We price waste in core-hours, then in dollars. |
| **Parquet** | A compressed table file format that Spark reads fast. Our processed data is stored as parquet. |
| **Run** | One full execution of the pipeline. Every run is saved in its own folder (see section 8). |

---

## 3. The data we use

- **Source:** the public **Google ClusterData 2011** trace: 29 days of one Google cluster with about
  12,500 machines, May 2011. License: CC-BY 4.0.
- **Format:** the `task_events` table is split into **500 compressed files** ("parts"), in time order.
  Each line is one event with 13 columns: time, job ID, task index, event type, user, priority,
  CPU / memory / disk requested, and so on. User names are scrambled (hashed) for privacy.
- **What we use today:** parts **00000 to 00009** (10 of 500), which is **19.3 MB compressed,
  1,827,856 events, covering about 13.9 hours**. More parts are planned (to-do issue 10).
- **Time:** measured in microseconds from the start of the trace. Two special values matter:
  - **time 0** means "this already existed before the trace started recording". We don't know when these
    tasks were really submitted, so we **exclude them** (144,339 tasks in our sample).
  - a huge value (2^63 − 1) means "after the trace ended". None in our current sample.
- **Where it lives on your laptop:** `data/raw/real/task_events/`. Data files are **never** put in git
  (too big), so each teammate downloads them once (section 6).

---

## 4. How the pipeline works, step by step

```
 raw events (.csv.gz)                                     what you get
 ───────────────────                                      ─────────────
        │
        ▼
 1. build_tasks.py   one row per task: attempts, waste,   data/processed/<run>/tasks
        │            label (bad = 1 / good = 0)           runs/<run>/data_summary.json
        ▼
 2. train.py         split by time, compute user          runs/<run>/metrics.json
        │            failure rate, train 2 models,         data/processed/<run>/test_preds
        │            grade them against the baseline       data/processed/<run>/model_gbt
        ▼
 3. cost.py          turn wasted runtime into dollars,     runs/<run>/cost_summary.json
        │            try every threshold, pick the best    runs/<run>/cost_curve.csv
        ▼
 4. make_figures.py  slide-ready charts                    runs/<run>/figures/*.png
        │
        ▼
 5. runlog.py        run README + one row in the index     runs/<run>/README.md, runs/index.csv

 Separately:   dashboard.py (web page)   and   stream/ (live scoring demo)
```

**Step 1, build the task table** ([src/build_tasks.py](src/build_tasks.py)). The raw data has one row per
*event*. We need one row per *task*. For every task, Spark:
- finds its **first SUBMIT**. That's where all the features come from, so nothing from the future leaks in.
- pairs every **SCHEDULE** with the next ending event (EVICT / FAIL / FINISH / KILL / LOST). Each pair is
  one **attempt**, and its length is that attempt's runtime.
- adds up: number of attempts, evictions, failures, kills, total runtime, and **wasted runtime**
  (attempts that ended in EVICT or FAIL).
- sets the **label**: 1 if the task was ever evicted or failed, 0 if it finished without either.
- **drops** tasks whose outcome is unknown: still running or still waiting when the 13.9-hour window
  ends, or cancelled (KILL) with no failure. Every dropped group is counted in `data_summary.json`.

**Step 2, train and grade the models** ([src/train.py](src/train.py)).
- Sorts tasks by submit time into three periods: the first 70% are the **training period**, the last 30%
  are the **test period** (only graded, never used for any choice). The last 15% of the training period
  is held back as the **validation period**, so models are trained on the first 85% (the "fit" period).
- Computes each user's past failure rate from the fit period only. It's "smoothed": a user with 2
  tasks doesn't get 0% or 100%, they get pulled toward the average. On training rows each task's own
  outcome is left out ("leave-one-out"), so the model can't cheat by seeing its own answer.
- Trains **logistic regression** and **gradient-boosted trees** on the fit period.
- Fits an **isotonic calibration** of GBT's probabilities on the validation period ("GBT calibrated").
- Grades every model and both baselines on the test period ([src/metrics.py](src/metrics.py) computes the
  metrics exactly). Nothing is retrained on the full training period afterwards: the test set is scored
  by exactly the model, calibration and threshold that were chosen before it.

**Step 3, put a price on it** ([src/cost.py](src/cost.py)).
- Converts each task's runtime into core-hours (CPU requested × an assumed 32 cores per machine × hours),
  then into dollars (an assumed $0.04 per core-hour).
- The action: when the model flags a task, it runs on **non-preemptible capacity** (machines where it can't
  be evicted). We assume this **recovers 50%** of its waste and costs a **5% premium** on all compute of
  every flagged task, including false alarms.
- Tries every threshold from 0.01 to 0.99 **on the validation period**, keeps the one with the highest net
  savings there, and then reports what that threshold saves on the test period.
- Also writes `sensitivity.csv`: the same procedure for recovery 25 / 50 / 75% × overhead 2 / 5 / 10 / 20%.
- **These dollar figures are scenario numbers based on our assumptions, not facts from the trace.**
  Always say so when presenting.

**Step 4, charts** ([src/make_figures.py](src/make_figures.py)). Seven dark-theme PNGs for the slides.

**Step 5, bookkeeping** ([src/runlog.py](src/runlog.py)). Writes a short README for the run and adds a
row to `runs/index.csv`, so we can compare runs side by side.

---

## 5. One-time setup on your Mac

You'll type commands into **Terminal** (press ⌘ + Space, type "Terminal", press Enter).
Copy each grey block, paste it into Terminal, press Enter, and wait for it to finish before the next one.

**5.1 Install Homebrew** (a Mac app installer). Skip this if `brew --version` already prints a version.
```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

**5.2 Install Java 17 and Python 3.12.** Spark needs Java 17 specifically; newer Java versions (such as 26)
do **not** work with it.
```bash
brew install openjdk@17 python@3.12 git
```
You don't need to set anything else up for Java. `run_all.sh` and the Python scripts automatically use
Homebrew's Java 17 if it's installed.

**5.3 Get the code.** Ask the project owner for the repository link if you don't have it.
```bash
cd ~
git clone <repository-link> Big-Data-Project
cd Big-Data-Project
```

**5.4 Create the project's private Python environment and install the libraries.** This takes a few minutes.
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
After `source .venv/bin/activate`, your Terminal prompt starts with `(.venv)`. **Run that `source` line
every time you open a new Terminal window** to work on the project. (`run_all.sh` does it for you, but
the dashboard and demo commands don't.)

**5.5 Check that everything works:**
```bash
python -c "import pyspark; print('Spark', pyspark.__version__)"
/opt/homebrew/opt/openjdk@17/bin/java -version
```
You should see `Spark 4.3.0` (or similar) and `openjdk version "17..."`.
If you have an Intel Mac, the Java path starts with `/usr/local/` instead of `/opt/homebrew/`.

---

## 6. Download the data

The data is public, so you don't need a Google account. Run this from inside the project folder. It downloads
the 10 parts (about 19 MB) and the schema file, then checks every file against Google's published checksums.

```bash
mkdir -p data/raw/real/task_events
cd data/raw/real
curl -sSf -o schema.csv https://storage.googleapis.com/clusterdata-2011-2/schema.csv
curl -sSf -o MD5SUM     https://storage.googleapis.com/clusterdata-2011-2/MD5SUM
for i in 0 1 2 3 4 5 6 7 8 9; do
  f=part-0000$i-of-00500.csv.gz
  curl -sSf -o task_events/$f https://storage.googleapis.com/clusterdata-2011-2/task_events/$f
done
cd task_events
for f in *.gz; do
  [ "$(grep "task_events/$f" ../MD5SUM | awk '{print $1}')" = "$(md5 -q $f)" ] && echo "OK $f" || echo "BAD $f"
done
cd ../../../..
```
You should see ten lines starting with `OK`. If any says `BAD`, delete that file and run the block again.

> **Don't use `gsutil -m cp`** (as `docs/DATA.md` suggests). On our Macs it hangs forever with 0-byte files.
> The `curl` method above downloads from the same Google bucket.

---

## 7. Run the pipeline

From the project folder:
```bash
RUN=my_first_try EVENTS="data/raw/real/task_events/*.csv.gz" ./run_all.sh
```

- `RUN=` is **a short name you choose** for this run. Use lowercase letters, numbers and underscores, no
  spaces (for example `baseline_10parts` or `test_maria`). The script refuses to start without one.
- `EVENTS=` tells it which data files to read. The `*` means "all matching files".
- It takes about **1–2 minutes** on 10 parts. You'll see a lot of grey Spark text; that's normal.
- When it finishes, the last lines say where the results are, for example
  `Done. Results: runs/2026-12-02_2027_my_first_try/`.

**Optional extras** (you usually don't need these):
```bash
NOTE="why I ran this" RUN=... EVENTS=... ./run_all.sh          # adds a note to the run's README
COST_ARGS="--recovery 0.75" RUN=... EVENTS=... ./run_all.sh   # change a cost assumption
BUILD_ARGS="--include_kill" RUN=... EVENTS=... ./run_all.sh   # also count KILL as "bad"
TRAIN_ARGS="--exclude_crashloop" RUN=... EVENTS=... ./run_all.sh   # leave out crash-looping jobs
```

**Synthetic test mode.** Running `./run_all.sh` with no `EVENTS` generates fake data and runs on it. It
only checks the code runs; **its numbers mean nothing**. It hasn't been re-tested since the
attempt-counting change (issue 1), so prefer the real data.

---

## 8. Where the results go (run folders)

Every run gets its **own new folder**, named with the date, time and your run name. **Nothing is ever
overwritten**, so we can always compare "before" and "after" a change.

```
runs/
├── index.csv                                   ← one row per run: the quickest way to compare
├── 2026-12-02_2021_baseline_10parts_before_fixes/
└── 2026-12-02_2027_after_issue1_retries/
    ├── README.md            ← start here: a short human-readable summary of the run
    ├── config.json          ← exactly how it was run: settings, input files, code version
    ├── code.diff            ← only if the code had uncommitted changes: the exact changes used
    ├── data_summary.json    ← counts: events, tasks, dropped tasks, label rates, attempts, waste
    ├── metrics.json         ← model scores (AUC-ROC, AUC-PR) for each model
    ├── cost_summary.json    ← dollars wasted, best threshold, savings, precision, recall
    ├── cost_curve.csv       ← savings at every threshold (open in Excel / Numbers)
    └── figures/             ← the PNG charts for slides
```

Large files (the full task table, test predictions, the trained model) go to
`data/processed/<run name>/` instead. They're **not** in git, so they only exist on the laptop that
made the run.

**How to read `runs/index.csv`:** open it in Excel, Numbers or Google Sheets. Each row is a run. The
columns hold the number of tasks, failure rate, AUC-ROC and AUC-PR per model (`baseline_user_rate_…`,
`logistic_regression_…`, `gbt_…`), the best threshold, and the savings share.

**What does `git_dirty: True` mean?** The code had changes that weren't saved in git yet when the run was
made. That's fine: `code.diff` in the same folder holds the exact code used.

---

## 9. Open the dashboard and the live demo

### Dashboard (for the presentation)
```bash
source .venv/bin/activate
streamlit run src/dashboard.py
```
A browser tab opens (if not, go to the `http://localhost:8501` address it prints).
- **Sidebar → Run:** choose which run to show (newest first). "All runs" shows `runs/index.csv`.
- **Sidebar → cost assumptions:** move the sliders to see how the dollar results change.
- **Tabs:** Overview, Pipeline, Model, Cost what-if (pick a threshold, see precision / recall / savings), Live stream.
- **Overview:** see the project pipeline, the selected run's data and evaluation, and both its saved
  cost result and the interactive estimate. The interactive estimate uses requested CPU and the
  sidebar assumptions; the saved cost result may use measured CPU and its original assumptions.
  Retry-aware runtime compares all unsuccessful attempts with final attempts only when recorded.
- If test predictions aren't on this machine, the saved overview and model summaries remain available,
  but the interactive cost what-if needs that run's prediction files.
- **Pipeline:** click a stage in the diagram to inspect independent samples and saved results. The processed-task
  stage can search up to 2 million raw events for one matching task; samples may be incomplete.
- **Model:** see the chronological fit, validation and test counts and the user-history limitation.
- **Cost what-if:** compare the selected threshold with flag-all under the sidebar assumptions. The
  separate sensitivity table uses the saved run's CPU source and policy-selection procedure.
- To stop the dashboard, click the Terminal window and press **Ctrl + C**.

### AWS class demo

The AWS deployment uses a saved ZIP in a private S3 bucket; the dashboard itself does not retrain.
`deploy/aws-resources.yaml` creates the bucket, ECR repository and ECS roles;
`deploy/aws-service.yaml` creates a public HTTPS ECS Express Mode service;
`deploy/aws-github.yaml` creates a GitHub OIDC deployment role;
`deploy/aws-training.yaml` creates the training task role and log group;
`deploy/aws-stream.yaml` creates the separate streaming service, role and log group.
Running the service and its load balancer incurs charges until they are deleted.
The dashboard's cost what-if uses requested CPU, not the measured-usage cost from the saved cost step.

To enable deployment on pushes to `main`, a repository administrator must merge
`.github/workflows/deploy-aws.yaml` and the Docker/deployment files, then create these
**Settings > Secrets and variables > Actions > Variables** values:

| Variable | Value |
|---|---|
| `BURNRATE_DEPLOY_ROLE_ARN` | `DeployRoleArn` from the `burnrate-demo-github` stack |
| `BURNRATE_ECR_URI` | `RepositoryUri` from the `burnrate-demo-storage` stack |
| `BURNRATE_SERVICE_ARN` | `ServiceArn` from the `burnrate-demo-service` stack |
| `BURNRATE_S3_BUCKET` | `Bucket` from the `burnrate-demo-storage` stack |
| `BURNRATE_EXECUTION_ROLE_ARN` | `ExecutionRoleArn` from the `burnrate-demo-storage` stack |
| `BURNRATE_TRAINING_ROLE_ARN` | `TrainingRoleArn` from the `burnrate-demo-training` stack |

These are resource identifiers, not AWS keys. The role trusts only this repository's `main` branch;
anyone who can push there can trigger deployments. The ignored local `.env` contains these
non-secret values for this deployment; it is not read by GitHub Actions. Never put access keys in it.
On each push, the workflow builds a new image and updates the service. Check the Actions run for
success. It also builds the streaming image, but does not start a replay;
create the `burnrate-stream` configuration with `deploy/aws-stream.yaml` before running the workflow.
The stream stack requires the image URI, bucket, run ID, execution and control roles, subnets and
security groups. The AWS
templates create the initial service; the workflow updates its image directly, so
subsequent CloudFormation updates must use the current image URI to avoid rolling it back.
Uploading a replacement ZIP to `runs/burnrate.zip` does not itself restart the service; run the
workflow or deploy a new revision to load it.

#### Train in AWS on demand

In GitHub, open **Actions > Train model in AWS > Run workflow**, select `main`, and start it.
This launches a temporary 4-vCPU, 16-GB Fargate task, downloads and verifies the first 10
Google event and usage parts, and runs the full pipeline with measured CPU usage. It does not
run on code pushes. Fargate, data transfer, image storage, logs and S3 incur charges.
Watch the Actions run and the `/burnrate/training` CloudWatch log group for progress or failures.

Each successful run is saved separately under `runs/history/` in S3, then merged with the
existing dashboard archive and shown in the run selector after the dashboard refreshes.
New cloud runs retain their verified raw event parts under
`data/processed/<run>/raw_task_events/` in the archive for the Pipeline tab; raw usage
parts are not retained. Older runs need a separately verified backfill to show raw events.
If training or publishing fails, the existing dashboard results remain available; the Actions
run reports the failure. A run that reached S3 remains in history even if dashboard refresh fails.
The archive update checks that its previous version did not change during the merge.

To add a teammate's results, upload a ZIP with matching `runs/<run>/` and
`data/processed/<run>/test_preds/` to `runs/imports/` in the same private bucket, then run
the workflow. Each imported run must have its own config, metrics and predictions; a conflicting
run ID is rejected rather than overwritten, and incomplete imported runs cause publishing to fail.

After the demo, delete the service stack to stop the service and load-balancer charges:
```powershell
aws cloudformation delete-stack --stack-name burnrate-demo-service --region us-east-1
aws cloudformation wait stack-delete-complete --stack-name burnrate-demo-service --region us-east-1
```
Also disable both GitHub workflows and delete the `burnrate-demo-stream` stack when no replay is running.
Delete the `burnrate-demo-training` stack when no training
tasks are running. The S3 bucket, ECR images, and GitHub role remain and may incur
storage charges; remove them separately when no longer needed. Check whether other projects use
the GitHub OIDC provider before removing its stack.

### Live streaming demo
This **replays real events from the trace** as if they were arriving live. It isn't live Google data.
On AWS, select the configured run in the sidebar and open **Live stream**. **Update replay**
starts a shared Spark task that repeatedly replays 3,000 test-window submissions in batches.
The cloud replay flags tasks at a 0.17 risk threshold; this does not change the saved cost analysis.
It continues until **Stop replay** is clicked, including when the page is closed. The public
dashboard permits anyone with its link to start, stop, or clear it, and only one replay can run at a time.
Compute and data-transfer charges apply for the entire time the task runs; the dashboard, S3 storage and requests
incur their own charges. Totals include repeated events and may include batches scored at older
thresholds; they remain available in S3 across navigation
and task restarts; the chart shows the latest 50 batches. The latest nonempty replay sample is
also saved per run under `live/runs/<run>.json` for the Pipeline tab.
After the replay has stopped, **Clear live stream** resets the shared chart and counters to zero
without deleting the per-run sample. **Update replay** can start it again.

For the local demo:
Open **two** Terminal windows, both in the project folder with `source .venv/bin/activate` done.

Terminal 1, the scorer (keeps running):
```bash
python stream/stream_score.py
```
Terminal 2, the replay (sends batches of submit events every 3 seconds):
```bash
python stream/replay.py --events "data/raw/real/task_events/*.csv.gz"
```
Terminal 1 prints each batch, with how many tasks were flagged and the riskiest ones. The dashboard's
**Live stream** tab shows the same thing as charts. Both scripts use the **newest run** unless you add
`--run <run folder name>`. Stop with **Ctrl + C**.
The scorer uses the run's saved threshold by default; pass `--threshold 0.12` to explore a
different replay threshold without changing the saved cost analysis.

---

## 10. What we have found so far

> These are **work in progress**. The numbers change as the to-do issues are fixed. Every number below
> comes from a saved run folder, named next to it. Quote numbers from run folders, never from memory.

**Data** (`runs/2026-12-02_2027_after_issue1_retries/data_summary.json`)
- 10 parts = 1,827,856 events over 13.9 hours.
- 237,860 tasks have a known outcome. **10.2%** failed or were evicted at least once
  (17,784 evicted, 6,554 failed).
- 26,798 tasks ran more than once. Counting **every** attempt shows **2.7× more wasted runtime**
  (55,101 hours) than counting only the last attempt (20,548 hours).

**An important lesson: the first results were too good to be true.**
The first version scored AUC-ROC **0.96** (`runs/2026-12-02_2021_baseline_10parts_before_fixes`).
Almost all of that came from tasks that **already existed when the trace began**: the old code mistook
their restarts after eviction for brand-new submissions, and 99.9% of them were "bad", which made them
easy to spot. After excluding them, the honest numbers are much lower. This is a good story for the
presentation: it shows why we check our results.

**Models** (`runs/2026-12-02_2355_after_issue3_kind_priority/metrics.json`, test set of 71,547 tasks, 8.2% bad)

| Model | AUC-ROC | AUC-PR | Meaning |
|---|---|---|---|
| User-rate baseline | 0.788 | 0.482 | "This user's tasks failed a lot before" is already a strong hint |
| Priority-only baseline | 0.799 | 0.255 | Separates low-priority from the rest, but can't pick out *which* tasks |
| Logistic regression | 0.794 | 0.351 | |
| Gradient-boosted trees | 0.766 | **0.547** | Best at picking out the riskiest tasks |

A random guess would get AUC-PR ≈ 0.08. On AUC-PR (the metric that matters when bad tasks are rare), GBT
beats both baselines. On AUC-ROC it doesn't.

**Since issue 7, models are trained on only the first 85% of the training period** (the rest is validation).
With that less data, GBT drops to AUC-ROC 0.754 / AUC-PR **0.410**, below the user-rate baseline (0.784 / 0.480,
which barely changes), and the calibrated GBT gets 0.700 / 0.338 (`runs/2026-12-03_0238_after_issue7_validation_cost`).
This is another sign that GBT's lead in the table above is fragile.

**What we can and can't predict** (same run, `by_fail_kind` and `by_priority_band` in `metrics.json`)
- **Evictions are predictable** (GBT AUC-PR 0.600 vs 6.5% by chance). **Crashes (FAIL) are not**:
  every model is close to random (AUC-ROC 0.44–0.56). In practice this is an *eviction* predictor.
- **Low-priority ("free") tasks:** 28% are bad and the models do well (GBT AUC-PR 0.738).
  **Middle-priority tasks:** only 2.6% are bad and every model is near random. Production: only 529 test
  tasks, too few to judge.
- **GBT's lead is fragile.** Removing about 3,900 bad tasks from training (the crash-looping jobs,
  `runs/2026-12-03_0004_after_issue4b_exclude_crashloop`) drops GBT's AUC-PR from 0.548 to 0.349, below the
  user-rate baseline (0.483). The baseline and logistic regression barely move. A quick check that removed
  3,900 *random* bad tasks instead gave the same drop, so the cause is GBT's instability, not the crash-loop
  jobs themselves. Don't claim "GBT beats the baseline" without the stability check planned for the analysis.
- **No job leakage.** 92% of test tasks come from jobs with no task in training, and every model scores
  slightly *better* on them (GBT 0.795 / 0.576; `subsets.new_jobs_only` in
  `runs/2026-12-03_0018_after_issue5_new_jobs/metrics.json`). The model isn't just recognising jobs it has seen.
- **GBT's probabilities can't be taken at face value** (`runs/2026-12-03_0128_after_issue6_metrics`,
  `calibration.csv` and `figures/07_calibration.png`). GBT predicts a 15% average risk where 8% actually go bad.
  2,528 test tasks it scored at about 90% were only 14% bad. Its Brier score (0.086) is worse than always
  guessing the average rate (0.075). It's still the best at the very top: 72% of its top 5% are bad
  (user-rate baseline 66%).
- **Users never seen in training** (21% of test tasks, 25 users): the user-rate baseline is blind there, GBT
  is *worse than random* (AUC-ROC 0.401), and priority-only is best (0.817), because for these users the
  priority band is the main clue. *Possible follow-up (not built):* a fallback that uses the priority-only
  score for users with no history.
- **Suspected cause of GBT's inflated probabilities:** during training each task's user rate leaves out its
  own outcome (leave-one-out), but at test time the full rate is used, so the model sees slightly different
  values than it learned from. Training also has more failures (11%) than the test period (8%).
  We haven't changed this; it's listed for the analysis.
- GBT results used to shift by about 0.02 between runs just because of row order. Since issue 3, training
  rows are put in a fixed order, so the same data always gives the same model.

**Cost** (`runs/2026-12-03_0238_after_issue7_validation_cost/cost_summary.json` and `sensitivity.csv`, with our assumptions)
- In the test window, about **11%** of all compute was wasted on tasks that failed or were evicted.
- **The earlier "31% of waste saved" was optimistic.** It picked the threshold on the test set itself. Picked
  honestly on the validation period, the threshold is 0.04, which flags 99.7% of tasks and saves only
  **4.6%** of test waste. The best possible threshold on test would save 30.6%, but we couldn't have known
  it in advance.
- **Why:** the validation period (about 1.5 hours) is unusual. Three jobs hold 92% of its bad tasks and 43% of
  its compute is wasted (test: 11%), so on validation "flag almost everything" is the best policy. On the
  calmer test period it barely pays. More data (issue 10) should give a more representative validation period.
- **Sensitivity:** with the threshold chosen on validation, test savings range from **−96% to +57%** of waste
  depending on recovery and overhead. Savings are positive only when overhead is low (2%) or recovery is
  high (75%) with 5% overhead.
- **Calibration** makes GBT's probabilities honest (Brier 0.070, better than guessing the average: 0.075), but
  costs ranking quality (AUC-PR 0.410 → 0.338), because the calibration learned on validation squeezes
  GBT's scores into 7 distinct values.
- Net savings **as a share of waste** don't depend on the price or the cores-per-machine assumption (every
  dollar figure scales by the same constant). Checked: 64 cores at $0.11 gives the same threshold and share.

---

## 11. Project status and to-do list

| # | Item | Status |
|---|---|---|
| 0 | Real data downloaded and checked; first real run | ✅ done |
| 4 | Every run saved in its own folder, with a run index and dashboard picker | ✅ done |
| 1 | Count waste across all attempts (retries), exclude tasks that existed before the trace began | ✅ done |
| 2 | Option to count KILL as "bad" (`--include_kill`), to report results both ways | ✅ done |
| 3 | Split results by fail kind (EVICT / FAIL / BOTH) and priority band; "priority only" baseline | ✅ done |
| 4b | Flag "crash-looping" jobs and report results with and without them | ✅ done |
| 5 | Report results on brand-new jobs only (jobs never seen in training) | ✅ done |
| 6 | More metrics: precision at top 5% / 10%, Brier score, calibration table and chart; new-users-only results | ✅ done |
| 7 | Validation period for threshold and calibration; isotonic calibration; sensitivity table | ✅ done, waiting for review |
| 8 | Use *actual* CPU usage (task_usage table) instead of *requested* CPU | ⏳ next |
| 9 | Drop tasks submitted in the last hours of the window (they haven't had time to fail) | ⏳ |
| 10 | Scaling test on 10 / 25 / 50 / 100 parts | ⏳ |
| – | Update charts and dashboard; label the stream as a replay; Kafka test | ⏳ |
| – | `docs/CODE_WALKTHROUGH.md`: one file per teammate, with likely grader questions | ⏳ |
| – | `analysis/ANALYSIS.md`: full written analysis with Findings and Threats to validity | ⏳ |

(Item numbers follow the project plan, where the crash-loop item is also called issue 4. It's listed as
4b here to avoid confusion with the run-folders item.)

---

## 12. Team rules

1. **Never edit or delete anything inside `runs/`.** Those folders are our evidence. If a run is wrong,
   make a new run with a clear name.
2. **Every number on a slide or in the report must come from a run folder.** Write the folder name next
   to the table or chart.
3. **Give every run a meaningful name**, for example `after_issue2_kill` or `scaling_50parts`, not `test2`.
4. **Never put data or large files into git.** `.gitignore` already blocks `data/`, `.venv/` and similar
   folders, so don't force-add them.
5. **Synthetic results never go in the report.** `results_synthetic_example/` and `figures_example/` are
   examples only, made from fake data.
6. **Say the assumptions out loud** when showing dollars: 32 cores per machine, $0.04 per core-hour,
   50% recovery, 5% overhead.
7. **Before you change code, pull the latest version:** `git pull`. To see what you've changed:
   `git status`.

---

## 13. Troubleshooting

| You see | What it means | Fix |
|---|---|---|
| `Set a run name, e.g. RUN=...` | You forgot `RUN=` | Add `RUN=some_name` before `./run_all.sh` |
| `... already exists. Runs are never overwritten` | Same name in the same minute | Wait a minute or pick another name |
| `UnsupportedClassVersionError` or other Java errors | Spark is using the wrong Java | `brew install openjdk@17`, then try again |
| `permission denied: ./run_all.sh` | The script isn't marked as runnable | `chmod +x run_all.sh` |
| `command not found: python` or `No module named pyspark` | Project environment not active | `source .venv/bin/activate` |
| `FutureWarning: PySpark does not yet fully support pandas >= 3.0.0` | Harmless warning | Ignore it |
| Lots of `WARN` lines from Spark | Normal Spark chatter | Ignore them |
| Dashboard: "No finished runs yet" | No run on this laptop | Run the pipeline first (section 7) |
| Dashboard: "Large files for this run are not on this machine" | The run was made on another laptop | Make your own run and pick it |
| Download stuck with 0-byte files | You used `gsutil -m` | Use the `curl` block in section 6 |
| `BAD part-....csv.gz` after download | Corrupted download | Delete that file and download again |
| Streaming: nothing happens in terminal 1 | Replay not started, or it started before the scorer | Start terminal 1 first, then terminal 2 |
| Computer gets slow or runs out of memory on many parts | Spark uses 4 GB by default | Close other apps; ask before running 100+ parts |

---

## 14. Frequently asked questions

**Why not just use a random train/test split?** In real life you predict the *future* from the *past*.
A random split lets the model learn from tasks submitted after the ones it's tested on, which flatters it.

**Why is the user's failure rate so powerful?** Some users (or their programs) fail or get evicted again
and again. Knowing "who" is a big hint. The risk is that the model just memorises users. The
"new jobs only" test (issue 5) checks whether it still works on work it has never seen.

**Why don't we count KILL as a failure?** A KILL is usually a person or a parent job deciding to stop,
not the cluster misbehaving. `BUILD_ARGS="--include_kill"` counts it, so we can show both versions.
With KILL counted, 27% of tasks become "bad" and KILL alone is about two-thirds of the waste
(`runs/2026-12-02_2340_after_issue2_include_kill`), so the definition matters a lot.

**Are the dollar amounts real?** No. The trace has no prices, and CPU is given as a fraction of the
biggest machine. The dollars depend on our stated assumptions. The share of waste saved is the more
robust number: it doesn't depend on price or cores per machine at all, only on recovery and overhead.

**Why only 10 of 500 parts?** It runs in about a minute on a laptop, which is good for development. Issue 10
measures how the run time grows with more parts, and we'll use more data for the final numbers.

**What's the difference between AUC-ROC and AUC-PR again?** AUC-ROC asks "does the model rank bad tasks
above good ones in general?" AUC-PR asks "when the model says a task is risky, is it usually right?"
With rare bad tasks (about 8–10%), AUC-PR is the more honest one.

**Why did the AUC-PR number change from 0.733 to 0.811 at one point?** Spark's built-in AUC-PR
calculator gave different answers for the exact same predictions (0.733 one time, 0.671 the next),
because many tasks share the same score. We replaced it with an exact calculation
([src/metrics.py](src/metrics.py)) that matches the standard Python library to 6 decimals.

---

## 15. Reference: files, design choices, known limits

### Files
```
run_all.sh                 runs the whole pipeline: RUN=<name> EVENTS="<files>" ./run_all.sh
src/common.py              shared settings: data columns, event names, run-folder paths, Java 17 setup
src/build_tasks.py         events -> one row per task: attempts, waste, label              (Spark)
src/features.py            submit-time features (hour of day, memory per CPU)              (Spark)
src/train.py               time split, user failure rate, baseline vs LR vs GBT            (Spark ML)
src/metrics.py             exact AUC-ROC / AUC-PR (average precision) in Spark, tie-safe
src/cost.py                wasted $ and net savings at every alert threshold
src/make_figures.py        dark-theme charts for slides
src/runlog.py              run folders: config.json, code.diff, run README, runs/index.csv
src/dashboard.py           Streamlit dashboard (run picker, overview, model, cost what-if, live stream)
src/generate_synthetic.py  fake events in the same format (code test only, never for results)
stream/replay.py           replays real submit events from the test window (files or Kafka)
stream/stream_score.py     Structured Streaming job that scores and flags each submit
docs/                      PLAN.md, PRESENTATION.md, DATA.md
runs/<date_time>_<name>/   one folder per run (in git)
runs/index.csv             one row per run (in git)
data/raw/real/             downloaded trace files (not in git)
data/processed/<run>/      large per-run files: tasks, test predictions, model (not in git)
results_synthetic_example/, figures_example/   examples from fake data, kept for reference only
```

### Design choices (say these in the talk)
- Features use only what is known at submit time, from the task's **first** submit. Nothing from what happens after.
- Split by time (train on the earlier 70%, test on the later 30%), not randomly. The last 15% of the training
  period is a validation set for the threshold and the calibration; the test set is never used for a choice.
- Models are trained once, on the first 85% of the training period, and not retrained on the full training
  period. Retraining would mean the threshold and calibration were fit on a different model than the one tested.
- The user failure rate is smoothed and computed leave-one-out on train rows, so the model never sees its own label.
- No class weights. GBT's probabilities still come out inflated, so they're recalibrated with isotonic
  regression fit on validation; both versions are reported side by side.
- Every attempt counts: each SCHEDULE is paired with the next ending event, and waste is summed over all
  attempts ending in EVICT or FAIL. An independent pandas check matched Spark on all 237,860 tasks.
- Tasks that already existed at trace start (time 0) are excluded: their real submit time is unknown.
- Tasks with no known outcome (still running or pending at the end of the window, or KILL/LOST without
  any EVICT/FAIL) are dropped and counted in `data_summary.json`.
- AUC-PR is average precision computed exactly in Spark ([src/metrics.py](src/metrics.py)). Spark's
  built-in evaluator bins scores, and with heavily tied GBT scores it gave 0.733 and 0.671 for the same
  predictions.
- Dollar figures depend on stated assumptions (cores per CPU unit, price, recovery rate, overhead). They are
  scenario numbers. Savings as a share of waste don't depend on price or cores per unit.

### Running on a real cluster
`spark-submit --master yarn src/build_tasks.py --run <run> --events "hdfs:///..."`, and the same for
`train.py`. The scripts don't hard-code a Spark master, so local mode and YARN both work.

### Known limits
- Only 10 of 500 parts (about 13.9 hours) so far, so results may not hold for the full 29 days.
- Cost uses *requested* CPU, not *actual* usage (issue 8 will fix this).
- Tasks submitted near the end of the window have had less time to fail (issue 9 will handle this).
- Synthetic data has no real structure. Its metrics mean nothing for the report.
- The Kafka streaming path is written, but only the file-based path has been tested.
