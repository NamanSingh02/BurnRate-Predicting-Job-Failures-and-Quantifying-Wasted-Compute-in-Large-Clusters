"""Time-based splits, leakage-safe user feature, two baselines vs logistic regression vs GBT.

Three time periods, never shuffled:
  fit        first 85% (--val_frac) of the training period: models, user rates, priority rates
  validation last 15% of the training period: isotonic calibration of GBT, and cost.py's threshold
  test       last 30% (1 - --train_frac) of all tasks: only scored, never used for any choice
Nothing is refit on fit + validation afterwards: the test set is scored by exactly the model,
lookup tables, calibrator and threshold that were chosen before it.

Baselines (no model, one number per task, learned from the fit period only):
  baseline_user_rate : the user's smoothed failure rate
  baseline_priority  : the smoothed failure rate of the task's priority level ("just read priority")
gbt_calibrated is GBT's probability passed through an isotonic regression fit on validation.
Every model is scored on the whole test set, per fail kind (that kind vs FINISH), per priority band,
and on test subsets. --exclude_crashloop drops crash-looping jobs from all three periods.
"""
import argparse, json
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.ml.regression import IsotonicRegression
from pyspark.sql import functions as F
from common import FEATURES, get_spark, record_step, run_paths, write_json
from features import add_submit_features
import pandas as pd
from metrics import SCORE_DECIMALS, binary_metrics, calibration_table

PRED_COLS = ["task_id", "job_id", "user", "submit_time", "label", "fail_kind", "priority", "priority_band",
             "sched_class", "cpu_req", "ram_req", "runtime_sec", "wasted_runtime_sec", "n_attempts",
             "n_evicts", "n_fails", "n_kills", "crashloop_job", "job_in_train", "user_in_train",
             "user_fail_rate", "prio_fail_rate", "lr_prob", "prob", "prob_cal"]


def main(a):
    P = run_paths(a.run)
    record_step(a.run, "train", a)
    spark = get_spark("burnrate-train", a.mem)
    t = spark.read.parquet(P["tasks"]).cache()

    # Test split: the last 30 percent of tasks by submit time. Computed on ALL tasks, before any
    # exclusion, so runs with and without exclusions share one test window.
    cut = t.approxQuantile("submit_time", [a.train_frac], 0.001)[0]
    if a.exclude_crashloop:
        t = t.filter(F.col("crashloop_job") == 0)
    train_all = t.filter(F.col("submit_time") <= cut)
    test = t.filter(F.col("submit_time") > cut)
    # Validation split: the last 15 percent of the training period, by time.
    val_cut = train_all.approxQuantile("submit_time", [1 - a.val_frac], 0.001)[0]
    fit = train_all.filter(F.col("submit_time") <= val_cut)
    val = train_all.filter(F.col("submit_time") > val_cut)
    glob = fit.agg(F.avg("label")).first()[0]
    m = a.smooth

    # User failure rate (smoothed), from the fit period. On fit rows we remove the row's own label
    # (leave one out) so the model cannot learn from its own answer. Validation and test rows get the
    # full fit-period rate. (Suspected cause of inflated GBT probabilities; left unchanged on purpose.)
    stats = (fit.groupBy("user").agg(F.count("*").alias("n"), F.sum("label").alias("f")))
    rates = stats.withColumn("user_fail_rate",
                             (F.col("f") + m * glob) / (F.col("n") + m)).select("user", "user_fail_rate")
    tr = (fit.join(stats, "user", "left")
          .withColumn("user_fail_rate",
                      (F.col("f") - F.col("label") + m * glob) / (F.col("n") - 1 + m)))
    # Priority-only baseline: failure rate of each priority level in the fit period (smoothed).
    prio_rates = (fit.groupBy("priority").agg(F.count("*").alias("n"), F.sum("label").alias("f"))
                  .select("priority", ((F.col("f") + m * glob) / (F.col("n") + m)).alias("prio_fail_rate")))
    # job_in_train / user_in_train = 1 if the job / user has any task in the fit period.
    fit_jobs = fit.select("job_id").distinct().withColumn("job_in_train", F.lit(1))
    fit_users = fit.select("user").distinct().withColumn("user_in_train", F.lit(1))

    def scoring_rows(df):
        """Validation and test rows: everything looked up from the fit period only."""
        df = (df.join(F.broadcast(rates), "user", "left").fillna({"user_fail_rate": glob})
              .join(F.broadcast(prio_rates), "priority", "left").fillna({"prio_fail_rate": glob})
              .join(fit_jobs, "job_id", "left").fillna({"job_in_train": 0})
              .join(F.broadcast(fit_users), "user", "left").fillna({"user_in_train": 0}))
        return add_submit_features(df)

    va, te = scoring_rows(val), scoring_rows(test)
    tr = add_submit_features(tr)
    # Fixed row order for training. GBT picks split points from a sample of rows, so its result depends
    # on how rows are ordered and partitioned. Without this, the same data gave GBT AUC-ROC 0.742 in one
    # run and 0.763 in another, just because Spark planned upstream steps differently.
    tr = tr.repartition(a.partitions, "task_id").sortWithinPartitions("task_id").cache()

    # No class weights on purpose: keeps probabilities closer to real rates for the cost model.
    asm = VectorAssembler(inputCols=FEATURES, outputCol="raw_features", handleInvalid="keep")
    gbt = GBTClassifier(featuresCol="raw_features", labelCol="label",
                        maxIter=a.iters, maxDepth=a.depth, seed=42)
    lr_pipe = Pipeline(stages=[asm, StandardScaler(inputCol="raw_features", outputCol="features"),
                               LogisticRegression(featuresCol="features", labelCol="label")])
    gbt_pipe = Pipeline(stages=[asm, gbt])

    metrics = {"n_train": tr.count(), "n_val": va.count(), "n_test": te.count(),
               "train_pos_rate": tr.agg(F.avg("label")).first()[0],
               "val_pos_rate": va.agg(F.avg("label")).first()[0],
               "test_pos_rate": te.agg(F.avg("label")).first()[0],
               "split_time_us": cut, "val_split_time_us": val_cut,
               "note": "n_train = fit period only (first 85% of the training period); models are not refit."}

    prob1 = F.round(vector_to_array("probability")[1], SCORE_DECIMALS)
    lr_model = lr_pipe.fit(tr)
    gbt_model = gbt_pipe.fit(tr)

    def predict(df):
        lr_p = lr_model.transform(df).select("task_id", prob1.alias("lr_prob"))
        return gbt_model.transform(df).withColumn("prob", prob1).join(lr_p, "task_id")

    # Isotonic calibration of GBT, fit on validation only.
    pv = predict(va).cache()
    iso = IsotonicRegression(featuresCol="prob", labelCol="label", predictionCol="prob_cal",
                             isotonic=True).fit(pv)
    calibrate = lambda df: iso.transform(df).withColumn("prob_cal", F.round("prob_cal", SCORE_DECIMALS))
    calibrate(pv).select(*PRED_COLS).write.mode("overwrite").parquet(P["val_preds"])
    calibrate(predict(te)).select(*PRED_COLS).write.mode("overwrite").parquet(P["preds"])

    imp = gbt_model.stages[-1].featureImportances.toArray()
    fi = sorted(zip(FEATURES, imp), key=lambda x: -x[1])
    metrics["gbt_feature_importance"] = {k: float(v) for k, v in fi}

    # All metrics are computed from the saved predictions, so later analysis reads the same numbers.
    preds = spark.read.parquet(P["preds"]).cache()
    vpreds = spark.read.parquet(P["val_preds"]).cache()
    metrics["excluded_crashloop"] = a.exclude_crashloop
    metrics.update(evaluate(preds))
    metrics["validation"] = {k: binary_metrics(vpreds, c) for k, c in MODELS.items()}
    cal = [{"model": m, **row} for m, c in MODELS.items() for row in calibration_table(preds, c)]
    pd.DataFrame(cal).to_csv(P["calibration"], index=False)
    gbt_model.write().overwrite().save(P["model"])
    iso.write().overwrite().save(P["calibrator"])
    rates.write.mode("overwrite").parquet(P["rates"])
    metrics["global_rate_train"] = glob

    write_json(metrics, P["metrics"])
    print(f"fit {metrics['n_train']:,} (pos {metrics['train_pos_rate']:.3f})   "
          f"validation {metrics['n_val']:,} (pos {metrics['val_pos_rate']:.3f})   "
          f"test {metrics['n_test']:,} (pos {metrics['test_pos_rate']:.3f})")
    print_table("all test tasks", {"all": {k: metrics[k] for k in MODELS}})
    print(f"\n  model                 P@5%    P@10%   Brier   (base rate {metrics['test_pos_rate']:.3f})")
    for k in MODELS:
        r = metrics[k]
        print(f"  {k:20s}  {fmt(r['precision_at_5pct'])}   {fmt(r['precision_at_10pct'])}   {fmt(r['brier'])}")
    print_table("by fail kind (that kind vs FINISH)", metrics["by_fail_kind"])
    print_table("by priority band", metrics["by_priority_band"])
    print_table("test subsets", metrics["subsets"])
    print_table("validation (used for calibration and threshold, not a result)", {"validation": metrics["validation"]})
    print("feature importance:", [(k, round(v, 3)) for k, v in fi])


# model name -> score column in the saved predictions
MODELS = {"baseline_user_rate": "user_fail_rate", "baseline_priority": "prio_fail_rate",
          "logistic_regression": "lr_prob", "gbt": "prob", "gbt_calibrated": "prob_cal"}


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
    ap.add_argument("--val_frac", type=float, default=0.15,
                    help="last share of the training period held out for calibration and threshold choice")
    ap.add_argument("--smooth", type=float, default=20.0)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--exclude_crashloop", action="store_true",
                    help="drop crash-looping jobs (crashloop_job = 1) from train and test")
    ap.add_argument("--partitions", type=int, default=8, help="fixed partition count for training rows")
    ap.add_argument("--mem", default="4g")
    main(ap.parse_args())
