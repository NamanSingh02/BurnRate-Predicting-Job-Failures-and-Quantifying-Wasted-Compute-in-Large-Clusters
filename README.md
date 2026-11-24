# BurnRate: predicting task failures and eviction waste in cluster traces

Predict at submit time whether a cluster task will end in FAIL or EVICT, then price the wasted compute and
the savings from acting on the prediction.

## Layout
```
src/generate_synthetic.py  fake events in the Google 2011 task_events format (pipeline test only)
src/build_tasks.py         events -> one row per task, with label and runtime       (Spark)
src/features.py            submit-time features                                      (Spark)
src/train.py               time split, baseline vs logistic regression vs GBT       (Spark ML)
src/cost.py                wasted $ and net savings by alert threshold
src/make_figures.py        dark-theme figures for slides
src/dashboard.py           Streamlit dashboard for the presentation (overview, model, cost what-if, live stream)
stream/replay.py           replays submit events as a live feed (files or Kafka)
stream/stream_score.py     Structured Streaming job that scores and flags each submit
docs/                      PLAN.md (7 days), PRESENTATION.md, DATA.md
```

## Run
```
pip install -r requirements.txt
./run_all.sh                                  # synthetic smoke test, about 2 minutes
EVENTS="data/raw/real/*.csv.gz" ./run_all.sh  # real trace (see docs/DATA.md)
streamlit run src/dashboard.py                # dashboard in the browser
python stream/stream_score.py &               # terminal 1
python stream/replay.py                       # terminal 2
```
On a cluster: `spark-submit --master yarn src/build_tasks.py --events "hdfs:///..."` (and the same for train.py).

## Design choices (say these in the talk)
- Features use only what is known at submit time. Nothing from what happens after.
- Split by time (train earlier 70 percent, test later 30 percent), not randomly.
- User failure rate is smoothed and computed leave-one-out on train rows, so the model never sees its own label.
- No class weights, so probabilities stay calibrated and the cost model can choose the threshold.
- KILL and LOST events are dropped from labels: they are mostly user decisions, not infrastructure failure.
- Dollar figures depend on stated assumptions (cores per CPU unit, price, recovery rate). They are scenario numbers.
- Wasted compute only counts the final attempt of each task, so it understates waste from repeated evictions.

## Known limits
- Synthetic data has no real structure. Its metrics mean nothing for the report.
- The Kafka path is written but only the file-source path was tested.
