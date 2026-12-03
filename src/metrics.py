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


def precision_at_top(table, frac, total):
    """Share of positives among the top `frac` of tasks by score. A tie group that straddles the cut
    is counted in proportion, so the result does not depend on row order."""
    k = frac * total
    g = table.filter(F.col("cum_n") >= k).orderBy(F.desc("s")).first()
    if g is None or k == 0:
        return None
    before_n, before_pos = g.cum_n - g.n, g.cum_pos - g.pos
    return (before_pos + g.pos * (k - before_n) / g.n) / k


def binary_metrics(df, score, label="label"):
    """Ranking metrics plus precision at the top 5% / 10% and the Brier score."""
    out = ranking_metrics(df, score, label)
    if not out["n"]:
        return {**out, "precision_at_5pct": None, "precision_at_10pct": None, "brier": None}
    t = score_table(df, score, label).cache()
    out["precision_at_5pct"] = precision_at_top(t, 0.05, out["n"])
    out["precision_at_10pct"] = precision_at_top(t, 0.10, out["n"])
    t.unpersist()
    out["brier"] = df.agg(F.avg((F.col(score) - F.col(label)) ** 2)).first()[0]
    return out


def calibration_table(df, score, bins=10, label="label"):
    """Equal-width probability bins: tasks, mean predicted probability, observed bad rate."""
    b = F.least(F.floor(F.col(score) * bins), F.lit(bins - 1)).cast("int")
    rows = (df.groupBy(b.alias("bin"))
            .agg(F.count("*").alias("n"), F.avg(score).alias("mean_pred"), F.avg(label).alias("observed_rate"))
            .orderBy("bin").collect())
    return [{"bin": r.bin, "lower": r.bin / bins, "upper": (r.bin + 1) / bins, "n": r.n,
             "mean_pred": r.mean_pred, "observed_rate": r.observed_rate} for r in rows]
