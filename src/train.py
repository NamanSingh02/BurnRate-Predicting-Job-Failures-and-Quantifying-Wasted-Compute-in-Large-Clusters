"""Time-based split, leakage-safe user feature, baseline vs logistic regression vs GBT."""
import argparse, json
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import StandardScaler, VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from common import FEATURES, get_spark
from features import add_submit_features


def main(a):
    spark = get_spark("burnrate-train", a.mem)
    t = spark.read.parquet(a.tasks).cache()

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

    def ev(metric, raw):
        return BinaryClassificationEvaluator(labelCol="label", rawPredictionCol=raw, metricName=metric)

    metrics = {"n_train": tr.count(), "n_test": te.count(), "train_pos_rate": pos,
               "test_pos_rate": te.agg(F.avg("label")).first()[0], "split_time_us": cut}
    metrics["baseline_user_rate"] = {"auc_roc": ev("areaUnderROC", "user_fail_rate").evaluate(te),
                                     "auc_pr": ev("areaUnderPR", "user_fail_rate").evaluate(te)}

    lr_model = lr_pipe.fit(tr)
    p = lr_model.transform(te)
    metrics["logistic_regression"] = {"auc_roc": ev("areaUnderROC", "rawPrediction").evaluate(p),
                                      "auc_pr": ev("areaUnderPR", "rawPrediction").evaluate(p)}

    gbt_model = gbt_pipe.fit(tr)
    p = gbt_model.transform(te)
    metrics["gbt"] = {"auc_roc": ev("areaUnderROC", "rawPrediction").evaluate(p),
                      "auc_pr": ev("areaUnderPR", "rawPrediction").evaluate(p)}

    imp = gbt_model.stages[-1].featureImportances.toArray()
    fi = sorted(zip(FEATURES, imp), key=lambda x: -x[1])
    metrics["gbt_feature_importance"] = {k: float(v) for k, v in fi}

    preds = p.select("task_id", "label", "fail_kind", "cpu_req", "runtime_sec", "priority",
                     "sched_class", "user_fail_rate",
                     vector_to_array("probability")[1].alias("prob"))
    preds.write.mode("overwrite").parquet(a.preds)
    gbt_model.write().overwrite().save(a.model)
    rates.write.mode("overwrite").parquet(a.rates)
    metrics["global_rate_train"] = glob

    with open(a.metrics, "w") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps({k: v for k, v in metrics.items() if k != "gbt_feature_importance"}, indent=2))
    print("feature importance:", [(k, round(v, 3)) for k, v in fi])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="data/processed/tasks")
    ap.add_argument("--preds", default="data/processed/test_preds")
    ap.add_argument("--model", default="models/gbt")
    ap.add_argument("--rates", default="models/user_rates")
    ap.add_argument("--metrics", default="results/metrics.json")
    ap.add_argument("--train_frac", type=float, default=0.7)
    ap.add_argument("--smooth", type=float, default=20.0)
    ap.add_argument("--iters", type=int, default=60)
    ap.add_argument("--depth", type=int, default=5)
    ap.add_argument("--mem", default="4g")
    main(ap.parse_args())
