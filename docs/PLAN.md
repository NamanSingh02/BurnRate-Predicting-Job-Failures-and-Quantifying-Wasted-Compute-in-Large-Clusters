# 7-day plan (team of 5)

Rule: by end of Day 2 the whole pipeline must run on REAL data, even if small. Everything after that is improvement.
Confirm the exact due date, deliverables (code, report, slides, demo) and presentation length with the course page today.

| Day | Goal | Owner A (data) | Owner B (model) | Owner C (cost) | Owner D (stream/demo) | Owner E (report/slides) |
|---|---|---|---|---|---|---|
| Mon 11/23 | Repo up, real data in hand | Download 5-10 trace parts, push repo | Read train.py, run synthetic | Read cost.py, list assumptions | Check Spark and Kafka on the cluster | Fix deliverables and dates, outline report |
| Tue 11/24 | Real data through build_tasks | Run build_tasks on real parts, check label rates and schema | Run train.py on real tasks | Sanity check cost numbers | Run replay + stream_score on real model | Draft intro and problem sections |
| Wed 11/25 | First real results | EDA figures (failure by priority, class, hour) | Tune GBT (depth, iters), add features | Pick assumption values with a source for each | Dry run with real data | Draft method + data sections |
| Thu 11/26 (holiday) | Light day, scale up data | Add more parts, rerun | Compare models on bigger data | Sensitivity table (recovery 0.25/0.5/0.75, price) | Optional Kafka | Draft results skeleton |
| Fri 11/27 | Freeze results | Freeze dataset, record row counts | Freeze model, final metrics | Freeze cost numbers | Record 60-90 s demo video as backup | Insert real numbers and figures |
| Sat 11/28 | Slides and report complete | Data section review | Method review | Cost section review | Demo script | Full draft of report and slides |
| Sun 11/29 | Rehearse twice, fix, submit early | All: rehearse, cross-question each other, final check that code runs from a fresh clone |

Cut list if time runs short (cut in this order): Kafka, 2019 data, extra features, hyperparameter search. Never cut: real-data results, the cost slide, the limits slide.

Open item from the proposal: team of 5 vs the cap of 4. Get this in writing from the instructor before submission.
