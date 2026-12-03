"""Time-based split, leakage-safe user feature, two baselines vs logistic regression vs GBT.

Baselines (no model, one number per task, learned from the training period only):
  baseline_user_rate : the user's smoothed failure rate
  baseline_priority  : the smoothed failure rate of the task's priority level ("just read priority")
Every model is scored on the whole test set, per fail kind (that kind vs FINISH), per priority band,
and on test subsets (e.g. without crash-looping jobs). --exclude_crashloop drops crash-looping jobs
from both train and test.
"""
import argparse, json
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from common import FEATURES, get_spark, record_step, run_paths, write_json
from features import add_submit_features
import pandas as pd
from metrics import SCORE_DECIMALS, binary_metrics, calibration_table


def main(a):
    P = run_paths(a.run)
    record_step(a.run, "train", a)
    spark = get_spark("burnrate-train", a.mem)
    t = spark.read.parquet(P["tasks"]).cache()

    # Time split: train on the earlier 70 percent, test on the later 30 percent. The split time is
    # computed on ALL tasks, before any exclusion, so runs with and without exclusions share one
    # test window (otherwise removing train tasks moves the cut and shuffles tasks between sets).
    cut = t.approxQuantile("submit_time", [a.train_frac], 0.001)[0]
    if a.exclude_crashloop:
        t = t.filter(F.col("crashloop_job") == 0)
    train = t.filter(F.col("submit_time") <= cut)
    test = t.filter(F.col("submit_time") > cut)
    glob = train.agg(F.avg("label")).first()[0]
    m = a.smooth

    # User failure rate (smoothed). On train rows we remove the row's own label
    # (leave one out) so the model cannot learn from its own answer.
    stats = (train.groupBy("user").agg(F.count("*").alias("n"), F.sum("label").alias("f")))
    rates = stats.withColumn("user_fail_rate",
                             (F.col("f") + m * glob) / (F.col("n") + m)).select("user", "user_fail_rate")
    tr = (train.join(stats, "user", "left")
          .withColumn("user_fail_rate",
                      (F.col("f") - F.col("label") + m * glob) / (F.col("n") - 1 + m)))
    te = test.join(F.broadcast(rates), "user", "left").fillna({"user_fail_rate": glob})
    # Priority-only baseline: failure rate of each priority level in train (smoothed like the user rate).
    prio_rates = (train.groupBy("priority").agg(F.count("*").alias("n"), F.sum("label").alias("f"))
                  .select("priority", ((F.col("f") + m * glob) / (F.col("n") + m)).alias("prio_fail_rate")))
    te = te.join(F.broadcast(prio_rates), "priority", "left").fillna({"prio_fail_rate": glob})
    # Job leakage check: tasks of the same job are very alike, and a job can span the split time.
    # job_in_train = 1 if any task of this job is in the training set; 0 = a job the model never saw.
    train_jobs = train.select("job_id").distinct().withColumn("job_in_train", F.lit(1))
    te = te.join(train_jobs, "job_id", "left").fillna({"job_in_train": 0})
    # Same for users: user_in_train = 0 means the user-rate feature is just the global default.
    train_users = train.select("user").distinct().withColumn("user_in_train", F.lit(1))
    te = te.join(F.broadcast(train_users), "user", "left").fillna({"user_in_train": 0})
    tr, te = add_submit_features(tr), add_submit_features(te)
    # Fixed row order for training. GBT picks split points from a sample of rows, so its result depends
    # on how rows are ordered and partitioned. Without this, the same data gave GBT AUC-ROC 0.742 in one
    # run and 0.763 in another, just because Spark planned upstream steps differently.
    tr = tr.repartition(a.partitions, "task_id").sortWithinPartitions("task_id").cache()

    pos = tr.agg(F.avg("label")).first()[0]
    # No class weights on purpose: keeps probabilities calibrated so cost.py can pick the threshold.

    asm = VectorAssembler(inputCols=FEATURES, outputCol="raw_features", handleInvalid="keep")
    gbt = GBTClassifier(featuresCol="raw_features", labelCol="label",
                        maxIter=a.iters, maxDepth=a.depth, seed=42)
    lr_pipe = Pipeline(stages=[asm, StandardScaler(inputCol="raw_features", outputCol="features"),
                               LogisticRegression(featuresCol="features", labelCol="label")])
    gbt_pipe = Pipeline(stages=[asm, gbt])

    metrics = {"n_train": tr.count(), "n_test": te.count(), "train_pos_rate": pos,
               "test_pos_rate": te.agg(F.avg("label")).first()[0], "split_time_us": cut}

    prob1 = F.round(vector_to_array("probability")[1], SCORE_DECIMALS)
    lr_model = lr_pipe.fit(tr)
    lr_p = lr_model.transform(te).select("task_id", prob1.alias("lr_prob"))

    gbt_model = gbt_pipe.fit(tr)
    p = gbt_model.transform(te).withColumn("prob", prob1).join(lr_p, "task_id")

    imp = gbt_model.stages[-1].featureImportances.toArray()
    fi = sorted(zip(FEATURES, imp), key=lambda x: -x[1])
    metrics["gbt_feature_importance"] = {k: float(v) for k, v in fi}

    p.select("task_id", "job_id", "user", "submit_time", "label", "fail_kind", "priority", "priority_band",
             "sched_class", "cpu_req", "ram_req", "runtime_sec", "wasted_runtime_sec", "n_attempts",
             "n_evicts", "n_fails", "n_kills", "crashloop_job", "job_in_train", "user_in_train",
             "user_fail_rate", "prio_fail_rate", "lr_prob", "prob"
             ).write.mode("overwrite").parquet(P["preds"])
    # All metrics are computed from the saved predictions, so later analysis reads the same numbers.
    preds = spark.read.parquet(P["preds"]).cache()
    metrics["excluded_crashloop"] = a.exclude_crashloop
    metrics.update(evaluate(preds))
    cal = [{"model": m, **row} for m, c in MODELS.items() for row in calibration_table(preds, c)]
    pd.DataFrame(cal).to_csv(P["calibration"], index=False)
    gbt_model.write().overwrite().save(P["model"])
    rates.write.mode("overwrite").parquet(P["rates"])
    metrics["global_rate_train"] = glob

    write_json(metrics, P["metrics"])
    print(f"train {metrics['n_train']:,} (pos {metrics['train_pos_rate']:.3f})   "
          f"test {metrics['n_test']:,} (pos {metrics['test_pos_rate']:.3f})")
    print_table("all test tasks", {"all": {k: metrics[k] for k in MODELS}})
    print(f"\n  model                 P@5%    P@10%   Brier   (base rate {metrics['test_pos_rate']:.3f})")
    for k in MODELS:
        r = metrics[k]
        print(f"  {k:20s}  {fmt(r['precision_at_5pct'])}   {fmt(r['precision_at_10pct'])}   {fmt(r['brier'])}")
    print_table("by fail kind (that kind vs FINISH)", metrics["by_fail_kind"])
    print_table("by priority band", metrics["by_priority_band"])
    print_table("test subsets", metrics["subsets"])
    print("feature importance:", [(k, round(v, 3)) for k, v in fi])


# model name -> score column in the saved predictions
MODELS = {"baseline_user_rate": "user_fail_rate", "baseline_priority": "prio_fail_rate",
          "logistic_regression": "lr_prob", "gbt": "prob"}


def evaluate(preds):
    out = {k: binary_metrics(preds, c) for k, c in MODELS.items()}
    kinds = [r.fail_kind for r in preds.select("fail_kind").distinct().collect() if r.fail_kind != "FINISH"]
    out["by_fail_kind"] = {
        k: {m: binary_metrics(preds.filter(F.col("fail_kind").isin(k, "FINISH")), c) for m, c in MODELS.items()}
        for k in sorted(kinds)}
    bands = [r.priority_band for r in preds.select("priority_band").distinct().collect()]
    out["by_priority_band"] = {
        b: {m: binary_metrics(preds.filter(F.col("priority_band") == b), c) for m, c in MODELS.items()}
        for b in sorted(bands)}
    # Test subsets: same models, fewer tasks.
    subsets = {"no_crashloop": F.col("crashloop_job") == 0,
               "new_jobs_only": F.col("job_in_train") == 0,
               "new_users_only": F.col("user_in_train") == 0}
    out["subsets"] = {name: {m: binary_metrics(preds.filter(cond), c) for m, c in MODELS.items()}
                      for name, cond in subsets.items()}
    return out


def print_table(title, groups):
    print(f"\n{title}")
    print(f"  {'group':12s} {'n':>8s} {'pos':>7s}  " + "  ".join(f"{m[:18]:>18s}" for m in MODELS))
    for g, res in groups.items():
        r0 = next(iter(res.values()))
        cells = "  ".join(f"{fmt(r['auc_roc'])}/{fmt(r['auc_pr'])}".rjust(18) for r in res.values())
        print(f"  {g:12s} {r0['n']:>8,} {r0['positives']:>7,}  {cells}")
    print("  (each cell: AUC-ROC/AUC-PR)")


def fmt(x):
    return " n/a" if x is None else f"{x:.3f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--train_frac", type=float, default=0.7)
    ap.add_argument("--smooth", type=float, default=20.0)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--exclude_crashloop", action="store_true",
                    help="drop crash-looping jobs (crashloop_job = 1) from train and test")
    ap.add_argument("--partitions", type=int, default=8, help="fixed partition count for training rows")
    ap.add_argument("--mem", default="4g")
    main(ap.parse_args())
