"""Slide-ready figures (dark theme) for one run. Run after cost.py:  python src/make_figures.py --run <run>"""
import argparse, json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
from common import record_step, run_paths

BG, FG, GRID = "#0f172a", "#e2e8f0", "#334155"
C = {"blue": "#38bdf8", "red": "#f87171", "green": "#4ade80", "amber": "#fbbf24", "violet": "#a78bfa"}
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "text.color": FG, "axes.labelcolor": FG, "xtick.color": FG, "ytick.color": FG,
                     "axes.edgecolor": GRID, "axes.grid": True, "grid.color": GRID, "font.size": 12})
ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True)
A = ap.parse_args()
P = run_paths(A.run)
record_step(A.run, "make_figures", A)
os.makedirs(P["figures"], exist_ok=True)


def save(name):
    plt.tight_layout(); plt.savefig(os.path.join(P["figures"], f"{name}.png"), dpi=170); plt.close()


tasks = pd.read_parquet(P["tasks"])
preds = pd.read_parquet(P["preds"])
metrics = json.load(open(P["metrics"]))
curve = pd.read_csv(P["cost_curve"])
summ = json.load(open(P["cost_summary"]))

# 1. failure rate by priority and by scheduling class
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
by_p = tasks.groupby("priority").label.agg(["mean", "size"]).reset_index()
ax[0].bar(by_p.priority.astype(str), by_p["mean"] * 100, color=C["blue"])
ax[0].set_title("Failure or eviction rate by priority"); ax[0].set_xlabel("priority"); ax[0].set_ylabel("% of tasks")
by_s = tasks.groupby("sched_class").label.mean().reset_index()
ax[1].bar(by_s.sched_class.astype(str), by_s.label * 100, color=C["violet"])
ax[1].set_title("Failure or eviction rate by scheduling class"); ax[1].set_xlabel("scheduling class")
save("01_failure_by_priority_class")

# 2. PR and ROC curves, test window
y, p = preds.label, preds.prob
pr, rc, _ = precision_recall_curve(y, p)
fpr, tpr, _ = roc_curve(y, p)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
ax[0].plot(rc, pr, color=C["green"], lw=2)
ax[0].axhline(y.mean(), color=C["red"], ls="--", label=f"base rate {y.mean():.0%}")
ax[0].set_title(f"Precision-recall (AUC-PR {metrics['gbt']['auc_pr']:.2f})")
ax[0].set_xlabel("recall"); ax[0].set_ylabel("precision"); ax[0].legend()
ax[1].plot(fpr, tpr, color=C["blue"], lw=2); ax[1].plot([0, 1], [0, 1], color=C["red"], ls="--")
ax[1].set_title(f"ROC (AUC {metrics['gbt']['auc_roc']:.2f})"); ax[1].set_xlabel("false positive rate"); ax[1].set_ylabel("true positive rate")
save("02_pr_roc")

# 3. model comparison
names = ["User-rate\nbaseline", "Priority-only\nbaseline", "Logistic\nregression", "GBT", "GBT\ncalibrated"]
keys = ["baseline_user_rate", "baseline_priority", "logistic_regression", "gbt", "gbt_calibrated"]
names = [n for n, k in zip(names, keys) if k in metrics]
keys = [k for k in keys if k in metrics]
fig, ax = plt.subplots(figsize=(9, 4.4))
w = 0.38
x = range(len(keys))
ax.bar([i - w / 2 for i in x], [metrics[k]["auc_pr"] for k in keys], w, color=C["amber"], label="AUC-PR")
ax.bar([i + w / 2 for i in x], [metrics[k]["auc_roc"] for k in keys], w, color=C["blue"], label="AUC-ROC")
ax.axhline(metrics["test_pos_rate"], color=C["red"], ls="--", lw=1, label="random (AUC-PR)")
ax.set_xticks(list(x)); ax.set_xticklabels(names, fontsize=10); ax.set_ylim(0, 1); ax.legend()
ax.set_title("Time-split test set: model comparison")
save("03_model_comparison")

# 4. feature importance
fi = pd.Series(metrics["gbt_feature_importance"]).sort_values()
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh(fi.index, fi.values, color=C["violet"]); ax.set_title("GBT feature importance"); ax.set_xlabel("importance")
save("04_feature_importance")

# 5. cost curve: calibrated GBT on the test window; threshold chosen on validation
cm = summ.get("model", "gbt")
ct = curve[(curve.model == cm) & (curve.split == "test")] if "split" in curve else curve
cv = curve[(curve.model == cm) & (curve.split == "validation")] if "split" in curve else None
fig, ax = plt.subplots(figsize=(9, 4.4))
ax.plot(ct.threshold, ct.avoided_usd, color=C["green"], lw=2, label="avoided waste (test)")
ax.plot(ct.threshold, ct.overhead_usd, color=C["red"], lw=2, label="overhead (test)")
ax.plot(ct.threshold, ct.net_usd, color=C["amber"], lw=3, label="net savings (test)")
bt = summ["best_threshold"]
ax.axvline(bt, color=FG, ls=":", lw=1, label=f"threshold chosen on validation ({bt:.2f})")
if cv is not None:
    ax2 = ax.twinx()
    ax2.plot(cv.threshold, cv.net_share_of_waste * 100, color=C["violet"], lw=1.5, ls="--", label="net savings, validation (% of waste)")
    ax2.set_ylabel("validation: % of waste saved"); ax2.grid(False)
    ax2.legend(loc="lower left", fontsize=9)
ax.set_title(f"Net savings vs alert threshold ({summ['net_savings_share_of_waste']:.0%} of test waste saved)")
ax.set_xlabel("flag a task when calibrated P(bad) >="); ax.set_ylabel("USD in test window")
ax.legend(loc="upper right", fontsize=9)
save("05_cost_curve")

# 6. where the waste comes from
k = pd.Series(summ["wasted_usd_by_kind"])
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.bar(k.index, k.values, color=[C["red"], C["amber"]][:len(k)])
ax.set_title(f"Wasted compute by cause ({summ['wasted_share_of_compute']:.0%} of all compute)"); ax.set_ylabel("USD in test window")
save("06_waste_by_cause")
print("wrote", sorted(os.listdir(P["figures"])))

# 7. calibration: does "30% risk" mean about 30% of such tasks go bad?
MIN_BIN = 30
if os.path.exists(P["calibration"]):
    cal = pd.read_csv(P["calibration"])
    names = {"baseline_user_rate": ("User-rate baseline", C["amber"]), "baseline_priority": ("Priority-only", C["violet"]),
             "logistic_regression": ("Logistic regression", C["blue"]), "gbt": ("GBT (uncalibrated)", C["green"]),
             "gbt_calibrated": ("GBT calibrated (isotonic, fit on validation)", C["red"])}
    fig, ax = plt.subplots(2, 1, figsize=(8, 7), gridspec_kw={"height_ratios": [3, 1.2]}, sharex=True)
    ax[0].plot([0, 1], [0, 1], color=FG, ls=":", lw=1, label="perfectly calibrated")
    for m, (label, col) in names.items():
        if m not in set(cal.model):
            continue
        g = cal[(cal.model == m) & (cal.n >= MIN_BIN)]      # tiny bins only add noise; the csv keeps them all
        ax[0].plot(g.mean_pred, g.observed_rate, marker="o", color=col, lw=2, label=label)
    ax[0].set_ylabel("observed bad rate")
    ax[0].set_title(f"Calibration on the test set (10 equal-width bins, bins with < {MIN_BIN} tasks hidden)", fontsize=11)
    ax[0].legend(fontsize=9)
    g = cal[cal.model == "gbt"]
    ax[1].bar(g.lower + 0.05, g.n, width=0.09, color=C["green"])
    ax[1].set_yscale("log"); ax[1].set_ylabel("GBT tasks\nper bin (log)"); ax[1].set_xlabel("predicted probability")
    ax[1].set_xlim(0, 1)
    save("07_calibration")
    print("wrote", sorted(os.listdir(P["figures"])))
