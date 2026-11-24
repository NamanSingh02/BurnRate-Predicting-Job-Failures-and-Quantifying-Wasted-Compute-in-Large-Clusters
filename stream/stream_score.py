"""Spark Structured Streaming: score every task at submit time and flag risky ones.

  python stream/stream_score.py                       # watches stream_in/ (file source)
  python stream/stream_score.py --kafka localhost:9092
  (Kafka needs: --packages org.apache.spark:spark-sql-kafka-0-10_2.12:<your spark version>)
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F
from common import EVENT_DDL, EVENT_SCHEMA, get_spark
from features import add_submit_features


def main(a):
    spark = get_spark("burnrate-stream", "2g", 4)
    model = PipelineModel.load(a.model)
    rates = spark.read.parquet(a.rates)
    thr = json.load(open(a.threshold))["threshold"] if os.path.exists(a.threshold) else 0.5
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
              .withColumn("risk", vector_to_array("probability")[1])
              .withColumn("flag", F.col("risk") >= thr))

    os.makedirs("results", exist_ok=True)
    log = "results/stream_log.csv"
    if os.path.exists(log):
        os.remove(log)

    def handle(df, bid):
        pdf = df.select("job_id", "task_index", "user", "priority", "ram_req", "risk", "flag").toPandas()
        if pdf.empty:
            return
        row = {"batch": bid, "tasks": len(pdf), "flagged": int(pdf.flag.sum()),
               "flag_pct": round(100 * pdf.flag.mean(), 1), "max_risk": round(pdf.risk.max(), 3)}
        pd.DataFrame([row]).to_csv(log, mode="a", header=not os.path.exists(log), index=False)
        print(f"\n=== batch {bid}: {row['tasks']} tasks, {row['flagged']} flagged ({row['flag_pct']}%) at threshold {thr:.2f}")
        top = pdf.sort_values("risk", ascending=False).head(10)
        top.round(3).to_csv("results/stream_top.csv", index=False)
        print(top.head(5).to_string(index=False))

    q = (scored.writeStream.foreachBatch(handle).option("checkpointLocation", a.checkpoint)
         .trigger(processingTime="2 seconds").start())
    if a.seconds > 0:
        q.awaitTermination(a.seconds); q.stop()
    else:
        q.awaitTermination()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="stream_in")
    ap.add_argument("--model", default="models/gbt")
    ap.add_argument("--rates", default="models/user_rates")
    ap.add_argument("--threshold", default="results/best_threshold.json")
    ap.add_argument("--checkpoint", default="checkpoints/stream")
    ap.add_argument("--kafka", default=None)
    ap.add_argument("--topic", default="task_submits")
    ap.add_argument("--seconds", type=int, default=0, help="stop after N seconds (0 = run until Ctrl-C)")
    main(ap.parse_args())
