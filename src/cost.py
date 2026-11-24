"""Turns model scores into dollars: wasted compute, and net savings at each alert threshold.

ASSUMPTIONS (state them on the slide, they are not facts from the trace):
  cores_per_unit : trace CPU is normalized, 1.0 = largest machine. We assume that is 32 cores.
  price          : $ per core-hour (cloud on-demand ballpark, default 0.04)
  recovery       : fraction of a doomed task's compute we save if we flag it at submit
  fa_cost        : intervention overhead on every flagged task, as a fraction of its compute
"""
import argparse, json
import numpy as np
import pandas as pd


def main(a):
    d = pd.read_parquet(a.preds)
    d["core_hours"] = d.cpu_req * a.cores_per_unit * d.runtime_sec / 3600.0
    d["usd"] = d.core_hours * a.price
    bad = d.label == 1
    total_waste = d.loc[bad, "usd"].sum()
    total_usd = d.usd.sum()
    by_kind = d[bad].groupby("fail_kind").usd.sum().to_dict()

    rows = []
    for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
        f = d.prob >= t
        tp, fp = int((f & bad).sum()), int((f & ~bad).sum())
        fn = int((~f & bad).sum())
        avoided = a.recovery * d.loc[f & bad, "usd"].sum()
        overhead = a.fa_cost * d.loc[f, "usd"].sum()
        rows.append({"threshold": t, "flagged": int(f.sum()), "precision": tp / max(tp + fp, 1),
                     "recall": tp / max(tp + fn, 1), "avoided_usd": avoided,
                     "overhead_usd": overhead, "net_usd": avoided - overhead})
    c = pd.DataFrame(rows)
    best = c.loc[c.net_usd.idxmax()]
    c.to_csv(a.curve, index=False)

    summary = {
        "assumptions": {"cores_per_unit": a.cores_per_unit, "price_per_core_hour": a.price,
                        "recovery": a.recovery, "false_alarm_overhead": a.fa_cost},
        "test_window_total_compute_usd": total_usd,
        "test_window_wasted_usd": total_waste,
        "wasted_share_of_compute": total_waste / total_usd,
        "wasted_usd_by_kind": by_kind,
        "best_threshold": float(best.threshold),
        "net_savings_usd_at_best": float(best.net_usd),
        "net_savings_share_of_waste": float(best.net_usd / total_waste),
        "precision_at_best": float(best.precision), "recall_at_best": float(best.recall),
        "flagged_share_at_best": float(best.flagged / len(d)),
    }
    json.dump(summary, open(a.summary, "w"), indent=2)
    json.dump({"threshold": float(best.threshold)}, open(a.threshold, "w"))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default="data/processed/test_preds")
    ap.add_argument("--curve", default="results/cost_curve.csv")
    ap.add_argument("--summary", default="results/cost_summary.json")
    ap.add_argument("--threshold", default="results/best_threshold.json")
    ap.add_argument("--cores_per_unit", type=float, default=32.0)
    ap.add_argument("--price", type=float, default=0.04)
    ap.add_argument("--recovery", type=float, default=0.5)
    ap.add_argument("--fa_cost", type=float, default=0.05)
    main(ap.parse_args())
