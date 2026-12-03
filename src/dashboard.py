"""BurnRate dashboard. Run from the repo root after run_all.sh:   streamlit run src/dashboard.py

Reads only files the pipeline already wrote: runs/<run>/ (small, in git) and
data/processed/<run>/ (large, local only). No Spark needed. Pick the run in the sidebar.
"""
import json, os, sys
import numpy as np
import pandas as pd
import streamlit as st
sys.path.insert(0, os.path.dirname(__file__))
from common import RUNS_DIR, list_runs, run_paths

st.set_page_config(page_title="BurnRate", layout="wide")


@st.cache_data
def load(run):
    P = run_paths(run)
    m = json.load(open(P["metrics"]))
    ds = json.load(open(P["data_summary"])) if os.path.exists(P["data_summary"]) else {}
    cfg = json.load(open(P["config"]))
    preds = pd.read_parquet(P["preds"]) if os.path.exists(P["preds"]) else None
    return m, ds, cfg, preds


runs = [r for r in list_runs() if os.path.exists(run_paths(r)["metrics"])]
if not runs:
    st.error("No finished runs yet. Run ./run_all.sh first, then reload this page.")
    st.stop()
with st.sidebar:
    run = st.selectbox("Run", runs, help="Each pipeline run is saved in runs/<run>/. Newest first.")
P = run_paths(run)
R, F = P["dir"], P["figures"]
m, ds, cfg, preds = load(run)

st.title("BurnRate")
st.caption("Predicting failed and evicted cluster tasks at submit time, and pricing the wasted compute")

with st.sidebar:
    st.header("Cost assumptions")
    cores = st.number_input("Cores per CPU unit", 1.0, 256.0, 32.0, 1.0)
    price = st.number_input("$ per core-hour", 0.001, 1.0, 0.04, 0.005, format="%.3f")
    recovery = st.slider("Share of doomed compute saved when flagged", 0.0, 1.0, 0.5, 0.05)
    overhead = st.slider("Overhead per flagged task (share of its compute)", 0.0, 0.5, 0.05, 0.01)
    st.caption("These are scenario assumptions, not measurements. State them when presenting.")
    idx = os.path.join(RUNS_DIR, "index.csv")
    if os.path.exists(idx):
        with st.expander("All runs (runs/index.csv)"):
            st.dataframe(pd.read_csv(idx), hide_index=True)

st.caption(f"Run `{run}` · {cfg.get('n_files')} input file(s) · commit {(cfg.get('git_commit') or '?')[:8]}"
           + (" (uncommitted changes)" if cfg.get("git_dirty") else ""))
if preds is None:
    st.warning(f"Large files for this run are not on this machine ({P['proc']}). "
               "Showing saved summaries only; the cost what-if needs them.")
    st.stop()
d = preds.copy()
# The threshold is on the calibrated scale when the run has it (issue 7 onwards).
d["score"] = d["prob_cal"] if "prob_cal" in d else d["prob"]
usd_per_sec = d.cpu_req * cores / 3600 * price
d["usd"] = usd_per_sec * d.runtime_sec                    # all attempts
d["waste_usd"] = usd_per_sec * d.get("wasted_runtime_sec", d.runtime_sec.where(d.label == 1, 0.0))
bad = d.label == 1

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Model", "Cost what-if", "Live stream"])

with tab1:
    c = st.columns(4)
    c[0].metric("Tasks analysed", f"{ds.get('tasks', 0):,}")
    c[1].metric("Failure or eviction rate", f"{ds.get('label_rate', 0):.1%}")
    c[2].metric("Compute wasted (test window)", f"${d.waste_usd.sum():,.0f}")
    c[3].metric("Share of compute wasted", f"{d.waste_usd.sum() / d.usd.sum():.1%}")
    a, b = st.columns(2)
    for col, img in ((a, "01_failure_by_priority_class.png"), (b, "06_waste_by_cause.png")):
        if os.path.exists(f"{F}/{img}"):
            col.image(f"{F}/{img}", width="stretch")

with tab2:
    rows = [("User-rate baseline", "baseline_user_rate"), ("Priority-only baseline", "baseline_priority"),
            ("Logistic regression", "logistic_regression"), ("Gradient-boosted trees", "gbt"),
            ("GBT, calibrated", "gbt_calibrated")]
    tbl = pd.DataFrame([{"Model": n, "AUC-ROC": m[k]["auc_roc"], "AUC-PR": m[k]["auc_pr"]} for n, k in rows if k in m])
    st.dataframe(tbl.style.format({"AUC-ROC": "{:.3f}", "AUC-PR": "{:.3f}"}), hide_index=True, width="stretch")
    st.caption(f"Time-based split: train {m['n_train']:,} tasks, test {m['n_test']:,} later tasks. "
               f"Random-guess AUC-PR = base rate {m['test_pos_rate']:.1%}.")
    a, b = st.columns(2)
    for col, img in ((a, "02_pr_roc.png"), (b, "04_feature_importance.png")):
        if os.path.exists(f"{F}/{img}"):
            col.image(f"{F}/{img}", width="stretch")

with tab3:
    cs_path = os.path.join(R, "cost_summary.json")
    run_thr = json.load(open(cs_path)).get("best_threshold", 0.2) if os.path.exists(cs_path) else 0.2
    thr = st.slider("Flag a task when predicted failure probability is at least", 0.01, 0.99,
                    float(run_thr), 0.01, key=f"thr_{run}",
                    help="Starts at this run's threshold, which was chosen on the validation period.")
    f = d.score >= thr
    tp, fp, fn = (f & bad).sum(), (f & ~bad).sum(), (~f & bad).sum()
    avoided = recovery * d.loc[f, "waste_usd"].sum()
    cost = overhead * d.loc[f, "usd"].sum()
    c = st.columns(5)
    c[0].metric("Tasks flagged", f"{f.mean():.0%}")
    c[1].metric("Precision", f"{tp / max(tp + fp, 1):.0%}")
    c[2].metric("Recall", f"{tp / max(tp + fn, 1):.0%}")
    c[3].metric("Waste avoided", f"${avoided:,.0f}")
    c[4].metric("Net savings", f"${avoided - cost:,.0f}")

    ts = np.round(np.arange(0.01, 1.0, 0.01), 2)
    curve = []
    for t in ts:
        g = d.score >= t
        av = recovery * d.loc[g, "waste_usd"].sum()
        oc = overhead * d.loc[g, "usd"].sum()
        curve.append({"threshold": t, "avoided waste": av, "overhead": oc, "net savings": av - oc})
    curve = pd.DataFrame(curve).set_index("threshold")
    best = curve["net savings"].idxmax()
    st.line_chart(curve, color=["#4ade80", "#f87171", "#fbbf24"])
    st.caption(f"The run's own threshold ({run_thr:.2f}) was chosen on the validation period. "
               f"The best threshold on this test window would be {best:.2f}; picking it here is optimistic "
               f"because it uses the answers. "
               f"(net savings ${curve.loc[best, 'net savings']:,.0f}). Change the sidebar to see how sensitive this is.")

with tab4:
    st.write("Start the stream in two terminals, then watch batches arrive here:")
    st.code(f"python stream/stream_score.py --run {run}   # terminal 1\n"
            f"python stream/replay.py --run {run} --events \"{cfg.get('events')}\"   # terminal 2",
            language="bash")

    @st.fragment(run_every=2)
    def live():
        log = f"{R}/stream_log.csv"
        if not os.path.exists(log):
            st.info("Waiting for the first batch...")
            return
        s = pd.read_csv(log)
        c = st.columns(3)
        c[0].metric("Batches scored", len(s))
        c[1].metric("Tasks scored", f"{s.tasks.sum():,}")
        c[2].metric("Tasks flagged", f"{s.flagged.sum():,}", f"{s.flagged.sum() / s.tasks.sum():.0%} of tasks")
        st.bar_chart(s.set_index("batch")[["flagged"]], color="#f87171")
        if os.path.exists(f"{R}/stream_top.csv"):
            st.write("Riskiest tasks in the latest batch")
            st.dataframe(pd.read_csv(f"{R}/stream_top.csv"), hide_index=True, width="stretch")
    live()
