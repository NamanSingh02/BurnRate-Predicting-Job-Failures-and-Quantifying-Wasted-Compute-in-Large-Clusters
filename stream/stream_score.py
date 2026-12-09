"""Spark Structured Streaming: score every task at submit time and flag risky ones.

  python stream/stream_score.py                       # newest run, watches stream_in/ (file source)
  python stream/stream_score.py --run <run>           # a specific run from runs/
  python stream/stream_score.py --kafka localhost:9092
  (Kafka needs: --packages org.apache.spark:spark-sql-kafka-0-10_2.12:<your spark version>)
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.ml.regression import IsotonicRegressionModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from common import EVENT_DDL, EVENT_SCHEMA, get_spark, latest_run, run_paths
from features import add_submit_features


def threshold_value(value):
    try:
        threshold = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("threshold must be a number between 0 and 1") from error
    if not 0 <= threshold <= 1:
        raise argparse.ArgumentTypeError("threshold must be a number between 0 and 1")
    return threshold


def stream_threshold(cost_summary, override):
    if override is not None:
        return override
    if not os.path.exists(cost_summary):
        return 0.5
    with open(cost_summary, encoding="utf-8") as file:
        return json.load(file)["best_threshold"]


def main(a):
    run = a.run or latest_run()
    P = run_paths(run)
    print(f"scoring with run {run}")
    spark = get_spark("burnrate-stream", "2g", 4)
    model = PipelineModel.load(P["model"])
    # Runs from issue 7 on have an isotonic calibrator, and their threshold is on the calibrated scale.
    calibrator = IsotonicRegressionModel.load(P["calibrator"]) if os.path.exists(P["calibrator"]) else None
    rates = spark.read.parquet(P["rates"])
    thr = stream_threshold(P["cost_summary"], a.threshold)
    glob = rates.agg(F.avg("user_fail_rate")).first()[0]

    if a.kafka:
        raw = (spark.readStream.format("kafka").option("kafka.bootstrap.servers", a.kafka)
               .option("subscribe", a.topic).load()
               .select(F.from_csv(F.col("value").cast("string"), EVENT_DDL).alias("e")).select("e.*"))
    else:
        os.makedirs(a.input, exist_ok=True)
        raw = (spark.readStream.schema(EVENT_SCHEMA).option("maxFilesPerTrigger", 1).csv(a.input))

    subs = raw.filter(F.col("event_type") == 0).withColumnRenamed("time", "submit_time")
    subs = subs.join(F.broadcast(rates), "user", "left").fillna({"user_fail_rate": glob})
    scored = (model.transform(add_submit_features(subs))
              .withColumn("prob", vector_to_array("probability")[1]))
    if calibrator is not None:
        scored = calibrator.setFeaturesCol("prob").setPredictionCol("risk").transform(scored)
    else:
        scored = scored.withColumn("risk", F.col("prob"))
    scored = scored.withColumn("flag", F.col("risk") >= thr)

    log = os.path.join(P["dir"], "stream_log.csv")
    top_csv = os.path.join(P["dir"], "stream_top.csv")
    if os.path.exists(log):
        os.remove(log)

    def handle(df, bid):
        pdf = df.select("job_id", "task_index", "user", "priority", "ram_req", "risk", "flag").toPandas()
        if pdf.empty:
            return
        row = {"batch": bid, "tasks": len(pdf), "flagged": int(pdf.flag.sum()),
               "flag_pct": round(100 * pdf.flag.mean(), 1), "max_risk": round(pdf.risk.max(), 3),
               "threshold": thr}
        pd.DataFrame([row]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
        print(f"\n=== batch {bid}: {row['tasks']} tasks, {row['flagged']} flagged ({row['flag_pct']}%) at threshold {thr:.2f}")
        top = pdf.sort_values("risk", ascending=False).head(10)
        tmp_top = top_csv + ".tmp"
        top.round(3).to_csv(tmp_top, index=False)
        os.replace(tmp_top, top_csv)
        print(top.head(5).to_string(index=False))

    q = (scored.writeStream.foreachBatch(handle)
         .option("checkpointLocation", os.path.join(a.checkpoint, run))
         .trigger(processingTime="2 seconds").start())
    if a.seconds > 0:
        q.awaitTermination(a.seconds); q.stop()
    else:
        q.awaitTermination()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="stream_in")
    ap.add_argument("--run", default=None, help="run folder name in runs/ (default: newest)")
    ap.add_argument("--checkpoint", default="checkpoints")
    ap.add_argument("--kafka", default=None)
    ap.add_argument("--topic", default="task_submits")
    ap.add_argument("--threshold", type=threshold_value, default=None,
                    help="override the saved run's flagging threshold (0 to 1)")
    ap.add_argument("--seconds", type=int, default=0, help="stop after N seconds (0 = run until Ctrl-C)")
    main(ap.parse_args())
