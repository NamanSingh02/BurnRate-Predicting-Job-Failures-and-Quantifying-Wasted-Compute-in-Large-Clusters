"""Time-based split, leakage-safe user feature, baseline vs logistic regression vs GBT."""
import argparse, json
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from common import FEATURES, get_spark, record_step, run_paths, write_json
from features import add_submit_features
from metrics import SCORE_DECIMALS, ranking_metrics


def main(a):
    P = run_paths(a.run)
    record_step(a.run, "train", a)
    spark = get_spark("burnrate-train", a.mem)
    t = spark.read.parquet(P["tasks"]).cache()

    # Time split: train on the earlier 70 percent, test on the later 30 percent.
    cut = t.approxQuantile("submit_time", [a.train_frac], 0.001)[0]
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
    tr, te = add_submit_features(tr), add_submit_features(te)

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
    metrics["baseline_user_rate"] = ranking_metrics(te, "user_fail_rate")

    prob1 = F.round(vector_to_array("probability")[1], SCORE_DECIMALS)
    lr_model = lr_pipe.fit(tr)
    lr_p = lr_model.transform(te).select("task_id", prob1.alias("lr_prob"))
    metrics["logistic_regression"] = ranking_metrics(lr_p.join(te.select("task_id", "label"), "task_id"), "lr_prob")

    gbt_model = gbt_pipe.fit(tr)
    p = gbt_model.transform(te).withColumn("prob", prob1).join(lr_p, "task_id")
    metrics["gbt"] = ranking_metrics(p, "prob")

    imp = gbt_model.stages[-1].featureImportances.toArray()
    fi = sorted(zip(FEATURES, imp), key=lambda x: -x[1])
    metrics["gbt_feature_importance"] = {k: float(v) for k, v in fi}

    preds = p.select("task_id", "job_id", "label", "fail_kind", "cpu_req", "runtime_sec",
                     "wasted_runtime_sec", "n_attempts", "n_evicts", "n_fails", "priority",
                     "sched_class", "user_fail_rate", "prob", "lr_prob")
    preds.write.mode("overwrite").parquet(P["preds"])
    gbt_model.write().overwrite().save(P["model"])
    rates.write.mode("overwrite").parquet(P["rates"])
    metrics["global_rate_train"] = glob

    write_json(metrics, P["metrics"])
    print(json.dumps({k: v for k, v in metrics.items() if k != "gbt_feature_importance"}, indent=2))
    print("feature importance:", [(k, round(v, 3)) for k, v in fi])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--train_frac", type=float, default=0.7)
    ap.add_argument("--smooth", type=float, default=20.0)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--mem", default="4g")
    main(ap.parse_args())
