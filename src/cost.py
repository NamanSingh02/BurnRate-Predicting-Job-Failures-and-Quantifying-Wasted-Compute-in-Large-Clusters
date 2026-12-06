"""Turns model scores into dollars: wasted compute, and net savings from acting on the predictions.

THE ACTION. When the model flags a task at submit time, it is placed on non-preemptible capacity
instead of the shared pool. We assume that recovers `recovery` of the compute the task would have
wasted (evictions avoided; failures are only partly avoidable), and costs an `overhead` premium on
ALL compute of every flagged task, including false alarms (non-preemptible capacity is dearer).
    net savings = recovery * waste of flagged tasks  -  overhead * compute of flagged tasks

THE THRESHOLD is chosen on the VALIDATION period (last 15% of the training period) and then applied
unchanged to the test period. The test set is never used to choose anything. The best threshold *on
test* is also reported ("test_tuned"), only to show how optimistic choosing on test would be.

CPU. If usage_agg.py ran (USAGE=... in run_all.sh), each task's MEASURED mean CPU rate replaces its
requested CPU: measured CPU-seconds / measured seconds, separately for its wasted attempts. Tasks with
no measurements keep the requested CPU. cost_summary.json reports how much of the waste is measured.

ASSUMPTIONS (state them on the slide, they are not facts from the trace):
  cores_per_unit : trace CPU is normalized, 1.0 = largest machine. We assume that is 32 cores.
  price          : $ per core-hour (cloud on-demand ballpark, default 0.04)
  recovery       : share of a flagged task's waste that the action saves
  overhead       : premium on the compute of every flagged task
Net savings AS A SHARE OF WASTE, and the chosen threshold, do not depend on price or cores_per_unit:
every dollar amount is (cpu_req * runtime) times the same constant price * cores_per_unit / 3600.
"""
import argparse, os
import numpy as np
import pandas as pd
from common import record_step, run_paths, write_json

THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)          # 0.01 ... 0.99
SCORES = {"gbt_calibrated": "prob_cal", "gbt": "prob"}           # main model first
SENS_RECOVERY = [0.25, 0.5, 0.75]
SENS_OVERHEAD = [0.02, 0.05, 0.10, 0.20]


def add_dollars(d, a, usage=None):
    """usd = CPU rate x runtime x cores x price. CPU rate = measured mean usage when available, else requested."""
    d = d.copy()
    cpu_total = cpu_waste = d.cpu_req.fillna(0.0)
    d["cpu_source"] = "requested"
    if usage is not None:
        d = d.merge(usage, on="task_id", how="left")
        measured = d.usage_seconds.fillna(0) > 0
        rate = (d.usage_cpu_sec / d.usage_seconds).where(measured)
        w_measured = d.usage_wasted_seconds.fillna(0) > 0
        w_rate = (d.usage_wasted_cpu_sec / d.usage_wasted_seconds).where(w_measured, rate)
        cpu_total = rate.fillna(d.cpu_req.fillna(0.0))
        cpu_waste = w_rate.fillna(d.cpu_req.fillna(0.0))
        d["cpu_source"] = np.where(measured, "measured", "requested")
        d["waste_cpu_measured"] = w_measured
    k = a.cores_per_unit / 3600.0 * a.price
    d["usd"] = k * cpu_total * d.runtime_sec                # compute of all attempts
    d["waste_usd"] = k * cpu_waste * d.wasted_runtime_sec   # attempts that ended in EVICT/FAIL
    return d


def curve(d, score, recovery, overhead):
    """Net savings, precision, recall and share flagged at every threshold."""
    s, bad = d[score].to_numpy(), (d.label == 1).to_numpy()
    usd, waste = d.usd.to_numpy(), d.waste_usd.to_numpy()
    total_waste, n_bad = waste.sum(), bad.sum()
    rows = []
    for t in THRESHOLDS:
        f = s >= t
        tp = int((f & bad).sum())
        avoided, cost = recovery * waste[f].sum(), overhead * usd[f].sum()
        rows.append({"threshold": t, "flagged": int(f.sum()), "flagged_share": f.mean(),
                     "precision": tp / max(int(f.sum()), 1), "recall": tp / max(int(n_bad), 1),
                     "avoided_usd": avoided, "overhead_usd": cost, "net_usd": avoided - cost,
                     "net_share_of_waste": (avoided - cost) / total_waste if total_waste else None})
    return pd.DataFrame(rows)


def best_row(c):
    """Highest net savings; on a tie, the lowest threshold."""
    return c.loc[c.net_usd.idxmax()]


def at(c, t):
    return c.loc[np.isclose(c.threshold, t)].iloc[0]


def evaluate(val, test, score, recovery, overhead):
    cv, ct = curve(val, score, recovery, overhead), curve(test, score, recovery, overhead)
    chosen = float(best_row(cv).threshold)
    r, o = at(ct, chosen), best_row(ct)
    edge = lambda t: bool(np.isclose(t, THRESHOLDS[0]) or np.isclose(t, THRESHOLDS[-1]))
    return cv, ct, {
        "threshold": chosen, "threshold_at_edge": edge(chosen),
        "validation_net_share_of_waste": float(at(cv, chosen).net_share_of_waste),
        "net_savings_usd": float(r.net_usd), "net_savings_share_of_waste": float(r.net_share_of_waste),
        "precision": float(r.precision), "recall": float(r.recall), "flagged_share": float(r.flagged_share),
        "test_tuned": {"note": "best threshold chosen ON THE TEST SET: optimistic, for comparison only",
                       "threshold": float(o.threshold), "threshold_at_edge": edge(o.threshold),
                       "net_savings_share_of_waste": float(o.net_share_of_waste),
                       "precision": float(o.precision), "recall": float(o.recall),
                       "flagged_share": float(o.flagged_share)}}


def main(a):
    P = run_paths(a.run)
    record_step(a.run, "cost", a)
    usage = None
    if os.path.exists(P["usage"]) and not a.requested_cpu:
        usage = pd.read_parquet(P["usage"], columns=["task_id", "usage_cpu_sec", "usage_seconds",
                                                     "usage_wasted_cpu_sec", "usage_wasted_seconds"])
    test = add_dollars(pd.read_parquet(P["preds"]), a, usage)
    val = add_dollars(pd.read_parquet(P["val_preds"]), a, usage)

    by_model, curves = {}, []
    for name, col in SCORES.items():
        cv, ct, res = evaluate(val, test, col, a.recovery, a.overhead)
        by_model[name] = res
        curves += [cv.assign(model=name, split="validation"), ct.assign(model=name, split="test")]
    pd.concat(curves)[["model", "split", *curves[0].columns.drop(["model", "split"])]].to_csv(P["cost_curve"], index=False)

    sens = []
    for rec in SENS_RECOVERY:
        for ov in SENS_OVERHEAD:
            _, _, r = evaluate(val, test, SCORES["gbt_calibrated"], rec, ov)
            sens.append({"recovery": rec, "overhead": ov, "threshold": r["threshold"],
                         "threshold_at_edge": r["threshold_at_edge"],
                         "net_savings_share_of_waste": r["net_savings_share_of_waste"],
                         "validation_net_share_of_waste": r["validation_net_share_of_waste"],
                         "precision": r["precision"], "recall": r["recall"], "flagged_share": r["flagged_share"],
                         "test_tuned_share_of_waste": r["test_tuned"]["net_savings_share_of_waste"]})
    pd.DataFrame(sens).to_csv(P["sensitivity"], index=False)

    main_res = by_model["gbt_calibrated"]
    total_waste, total_usd = test.waste_usd.sum(), test.usd.sum()
    summary = {
        "action": "flagged tasks run on non-preemptible capacity: recover `recovery` of their waste, "
                  "pay `overhead` on all their compute",
        "assumptions": {"cores_per_unit": a.cores_per_unit, "price_per_core_hour": a.price,
                        "recovery": a.recovery, "overhead": a.overhead},
        "model": "gbt_calibrated", "threshold_chosen_on": "validation",
        "cpu_source": "measured usage where available, else requested" if usage is not None else "requested",
        "test_share_of_waste_usd_measured": (float(test.loc[test.waste_cpu_measured, "waste_usd"].sum() / test.waste_usd.sum())
                                             if usage is not None and test.waste_usd.sum() else None),
        "test_share_of_compute_usd_measured": (float(test.loc[test.cpu_source == "measured", "usd"].sum() / test.usd.sum())
                                               if usage is not None else None),
        "test_window_total_compute_usd": total_usd,
        "test_window_wasted_usd": total_waste,
        "wasted_share_of_compute": total_waste / total_usd,
        "wasted_usd_by_kind": test[test.label == 1].groupby("fail_kind").waste_usd.sum().to_dict(),
        # headline numbers: calibrated GBT, threshold chosen on validation, measured on test
        "best_threshold": main_res["threshold"], "threshold_at_edge": main_res["threshold_at_edge"],
        "net_savings_usd_at_best": main_res["net_savings_usd"],
        "net_savings_share_of_waste": main_res["net_savings_share_of_waste"],
        "precision_at_best": main_res["precision"], "recall_at_best": main_res["recall"],
        "flagged_share_at_best": main_res["flagged_share"],
        "by_model": by_model,
    }
    write_json(summary, P["cost_summary"])

    print(f"CPU source: {summary['cpu_source']}")
    if usage is not None:
        print(f"  measured share of test waste $: {summary['test_share_of_waste_usd_measured']:.1%}, "
              f"of test compute $: {summary['test_share_of_compute_usd_measured']:.1%}")
    print(f"test waste ${total_waste:,.0f} of ${total_usd:,.0f} ({total_waste / total_usd:.1%})")
    print(f"{'model':16s} {'chosen on':10s} {'thr':>5s} {'edge':>5s} {'savings':>8s} {'prec':>5s} {'recall':>6s} {'flagged':>7s}")
    for name, r in by_model.items():
        for label, x in (("validation", r), ("TEST(opt.)", r["test_tuned"])):
            print(f"{name:16s} {label:10s} {x['threshold']:5.2f} {str(x['threshold_at_edge']):>5s} "
                  f"{x['net_savings_share_of_waste']:8.1%} {x['precision']:5.2f} {x['recall']:6.2f} {x['flagged_share']:7.1%}")
    print("\nsensitivity (gbt_calibrated, threshold chosen on validation, savings on test):")
    print(pd.DataFrame(sens).pivot(index="recovery", columns="overhead", values="net_savings_share_of_waste")
          .map(lambda v: f"{v:6.1%}").to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--cores_per_unit", type=float, default=32.0)
    ap.add_argument("--price", type=float, default=0.04)
    ap.add_argument("--recovery", type=float, default=0.5)
    ap.add_argument("--requested_cpu", action="store_true",
                    help="ignore measured usage even if usage_agg.py ran (for before/after comparisons)")
    ap.add_argument("--overhead", "--fa_cost", dest="overhead", type=float, default=0.05,
                    help="premium on the compute of every flagged task (--fa_cost is the old name)")
    main(ap.parse_args())
