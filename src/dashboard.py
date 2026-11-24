"""BurnRate dashboard. Run from the repo root after run_all.sh:   streamlit run src/dashboard.py

Reads only files the pipeline already wrote (results/, figures/, data/processed/). No Spark needed.
"""
import json, os
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="BurnRate", layout="wide")
R, F, P = "results", "figures", "data/processed"


@st.cache_data
def load():
    m = json.load(open(f"{R}/metrics.json"))
    preds = pd.read_parquet(f"{P}/test_preds")
    tasks = pd.read_parquet(f"{P}/tasks", columns=["label", "fail_kind", "priority", "sched_class"])
    return m, preds, tasks


if not os.path.exists(f"{R}/metrics.json"):
    st.error("No results yet. Run ./run_all.sh first, then reload this page.")
    st.stop()
m, preds, tasks = load()

st.title("BurnRate")
st.caption("Predicting failed and evicted cluster tasks at submit time, and pricing the wasted compute")

with st.sidebar:
    st.header("Cost assumptions")
    cores = st.number_input("Cores per CPU unit", 1.0, 256.0, 32.0, 1.0)
    price = st.number_input("$ per core-hour", 0.001, 1.0, 0.04, 0.005, format="%.3f")
    recovery = st.slider("Share of doomed compute saved when flagged", 0.0, 1.0, 0.5, 0.05)
    overhead = st.slider("Overhead per flagged task (share of its compute)", 0.0, 0.5, 0.05, 0.01)
    st.caption("These are scenario assumptions, not measurements. State them when presenting.")

d = preds.copy()
d["usd"] = d.cpu_req * cores * d.runtime_sec / 3600 * price
bad = d.label == 1

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Model", "Cost what-if", "Live stream"])

with tab1:
    c = st.columns(4)
    c[0].metric("Tasks analysed", f"{len(tasks):,}")
    c[1].metric("Failure or eviction rate", f"{tasks.label.mean():.1%}")
    c[2].metric("Compute wasted (test window)", f"${d.loc[bad, 'usd'].sum():,.0f}")
    c[3].metric("Share of compute wasted", f"{d.loc[bad, 'usd'].sum() / d.usd.sum():.1%}")
    a, b = st.columns(2)
    for col, img in ((a, "01_failure_by_priority_class.png"), (b, "06_waste_by_cause.png")):
        if os.path.exists(f"{F}/{img}"):
            col.image(f"{F}/{img}", width="stretch")

with tab2:
    rows = [("User-rate baseline", "baseline_user_rate"), ("Logistic regression", "logistic_regression"),
            ("Gradient-boosted trees", "gbt")]
    tbl = pd.DataFrame([{"Model": n, "AUC-ROC": m[k]["auc_roc"], "AUC-PR": m[k]["auc_pr"]} for n, k in rows])
    st.dataframe(tbl.style.format({"AUC-ROC": "{:.3f}", "AUC-PR": "{:.3f}"}), hide_index=True, width="stretch")
    st.caption(f"Time-based split: train {m['n_train']:,} tasks, test {m['n_test']:,} later tasks. "
               f"Random-guess AUC-PR = base rate {m['test_pos_rate']:.1%}.")
    a, b = st.columns(2)
    for col, img in ((a, "02_pr_roc.png"), (b, "04_feature_importance.png")):
        if os.path.exists(f"{F}/{img}"):
            col.image(f"{F}/{img}", width="stretch")

with tab3:
    thr = st.slider("Flag a task when predicted failure probability is at least", 0.05, 0.95, 0.20, 0.01, key="thr")
    f = d.prob >= thr
    tp, fp, fn = (f & bad).sum(), (f & ~bad).sum(), (~f & bad).sum()
    avoided = recovery * d.loc[f & bad, "usd"].sum()
    cost = overhead * d.loc[f, "usd"].sum()
    c = st.columns(5)
    c[0].metric("Tasks flagged", f"{f.mean():.0%}")
    c[1].metric("Precision", f"{tp / max(tp + fp, 1):.0%}")
    c[2].metric("Recall", f"{tp / max(tp + fn, 1):.0%}")
    c[3].metric("Waste avoided", f"${avoided:,.0f}")
    c[4].metric("Net savings", f"${avoided - cost:,.0f}")

    ts = np.round(np.arange(0.05, 0.96, 0.01), 2)
    curve = []
    for t in ts:
        g = d.prob >= t
        av = recovery * d.loc[g & bad, "usd"].sum()
        oc = overhead * d.loc[g, "usd"].sum()
        curve.append({"threshold": t, "avoided waste": av, "overhead": oc, "net savings": av - oc})
    curve = pd.DataFrame(curve).set_index("threshold")
    best = curve["net savings"].idxmax()
    st.line_chart(curve, color=["#4ade80", "#f87171", "#fbbf24"])
    st.caption(f"Best threshold under these assumptions: {best:.2f} "
               f"(net savings ${curve.loc[best, 'net savings']:,.0f}). Change the sidebar to see how sensitive this is.")

with tab4:
    st.write("Start the stream in two terminals, then watch batches arrive here:")
    st.code("python stream/stream_score.py          # terminal 1\npython stream/replay.py                # terminal 2",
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
