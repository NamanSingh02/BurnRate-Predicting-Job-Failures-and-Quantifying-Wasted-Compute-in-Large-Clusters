"""Exact, deterministic ranking metrics computed in Spark.

Why not BinaryClassificationEvaluator: it bins scores, and when many test tasks share the same
score (our GBT gives only a few hundred distinct values, because user_fail_rate dominates) the
binned area under the PR curve changes with data partitioning. The same predictions gave
AUC-PR 0.733 in one run and 0.671 in the next. These versions group tasks by score, then use
cumulative sums over the sorted distinct scores, so ties are handled exactly and the result is
the same on every run. They match sklearn's roc_auc_score and average_precision_score.
"""
from pyspark.sql import Window, functions as F

# GBT scores that should tie can differ by ~1e-16 depending on how they were computed, which
# moved average precision by 0.0002 between two evaluations of the same model. Rounding to
# 12 decimals removes that noise and changes nothing meaningful. train.py saves rounded scores too.
SCORE_DECIMALS = 12


def score_table(df, score, label="label"):
    """One row per distinct score, highest first, with cumulative positives and counts."""
    g = (df.groupBy(F.round(F.col(score), SCORE_DECIMALS).alias("s"))
         .agg(F.sum(F.col(label)).alias("pos"), F.count("*").alias("n"))
         .withColumn("neg", F.col("n") - F.col("pos")))
    # A global window is fine here: it runs over distinct scores only, not over all tasks.
    w = Window.orderBy(F.desc("s")).rowsBetween(Window.unboundedPreceding, 0)
    return (g.withColumn("cum_pos", F.sum("pos").over(w))
             .withColumn("cum_n", F.sum("n").over(w)))


def ranking_metrics(df, score, label="label"):
    """AUC-ROC (ties count half) and AUC-PR as average precision (step-wise, no interpolation)."""
    t = score_table(df, score, label)
    r = t.agg(F.sum("pos").alias("P"), F.sum("neg").alias("N"),
              # each negative beats nothing above it; count positives ranked above it (+ half the ties)
              F.sum(F.col("neg") * (F.col("cum_pos") - F.col("pos") + F.col("pos") / 2)).alias("roc_num"),
              F.sum(F.col("pos") * F.col("cum_pos") / F.col("cum_n")).alias("ap_num")).first()
    P, N = r.P or 0, r.N or 0
    return {"auc_roc": r.roc_num / (P * N) if P and N else None,
            "auc_pr": r.ap_num / P if P else None,
            "n": int(P + N), "positives": int(P)}
