"""BurnRate dashboard. Run from the repo root after run_all.sh:   streamlit run src/dashboard.py

Reads only files the pipeline already wrote: runs/<run>/ (small, in git) and
data/processed/<run>/ (large, local only). No Spark needed. Pick the run in the sidebar.
"""
import json, os, sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import streamlit as st
sys.path.insert(0, os.path.dirname(__file__))
from common import RUNS_DIR, list_runs, run_paths

st.set_page_config(page_title="BurnRate", page_icon="📊", layout="wide")

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(145deg, transparent, color-mix(in srgb, currentColor 4%, transparent));
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] {
        border-right: 1px solid color-mix(in srgb, currentColor 12%, transparent);
    }
    .block-container { max-width: 1500px; padding: 2rem 2.5rem 4rem; }
    [data-testid="stMain"] h1 { font-size: clamp(2rem, 3.8vw, 3rem); }
    [data-testid="stMain"] h2 { font-size: clamp(1.45rem, 2.4vw, 2rem); }
    .br-kicker {
        color: color-mix(in srgb, currentColor 55%, #00a6a6); font-size: 0.72rem; font-weight: 800;
        letter-spacing: 0.14em; text-transform: uppercase; margin-bottom: 0.25rem;
    }
    [data-testid="stMetric"] {
        background: color-mix(in srgb, currentColor 4%, transparent);
        border: 1px solid color-mix(in srgb, currentColor 12%, transparent); border-radius: 14px;
        padding: 1rem 1.1rem; box-shadow: 0 4px 18px rgba(20, 45, 80, 0.04);
    }
    [data-testid="stMetricValue"] { font-size: clamp(1.2rem, 2.3vw, 2rem); }
    [data-testid="stMetricLabel"] p { white-space: normal; }
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        background: color-mix(in srgb, currentColor 4%, transparent);
        border-color: color-mix(in srgb, currentColor 12%, transparent); border-radius: 14px;
    }
    [data-testid="stTabs"] [role="tablist"] {
        gap: 0.3rem; border-bottom: 1px solid color-mix(in srgb, currentColor 14%, transparent);
    }
    [data-testid="stTabs"] [role="tab"] { padding: 0.7rem 1rem; }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        color: color-mix(in srgb, currentColor 55%, #00a6a6);
    }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load(run):
    P = run_paths(run)
    m = read_json(P["metrics"])
    ds = read_json(P["data_summary"]) if os.path.exists(P["data_summary"]) else {}
    cfg = read_json(P["config"])
    preds = pd.read_parquet(P["preds"]) if os.path.exists(P["preds"]) else None
    return m, ds, cfg, preds


def read_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


runs = [r for r in list_runs() if os.path.exists(run_paths(r)["metrics"])]
if not runs:
    st.error("No finished runs yet. Run ./run_all.sh first, then reload this page.")
    st.stop()
with st.sidebar:
    st.markdown('<div class="br-kicker">BurnRate · Big Data Project</div>', unsafe_allow_html=True)
    st.subheader("Explore a run")
    run = st.selectbox("Run", runs, help="Each pipeline run is saved in runs/<run>/. Newest first.")
P = run_paths(run)
R, F = P["dir"], P["figures"]
m, ds, cfg, preds = load(run)
saved_cost = read_json(P["cost_summary"]) if os.path.exists(P["cost_summary"]) else None

st.markdown('<div class="br-kicker">Big data systems · Project dashboard</div>', unsafe_allow_html=True)
st.title("Turn cluster failures into insight")
st.markdown(
    "BurnRate predicts failed or evicted tasks at submission time and estimates the compute "
    "that could be saved. Explore the data, models and trade-offs behind the selected run."
)

with st.sidebar:
    st.divider()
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

st.caption(f"Run {run} · {cfg.get('n_files')} input file(s) · commit {(cfg.get('git_commit') or '?')[:8]}"
           + (" (uncommitted changes)" if cfg.get("git_dirty") else ""))
d = None
if preds is not None:
    d = preds.copy()
    # The threshold is on the calibrated scale when the run has it (issue 7 onwards).
    d["score"] = d["prob_cal"] if "prob_cal" in d else d["prob"]
    usd_per_sec = d.cpu_req * cores / 3600 * price
    d["usd"] = usd_per_sec * d.runtime_sec
    d["waste_usd"] = usd_per_sec * d.get("wasted_runtime_sec", d.runtime_sec.where(d.label == 1, 0.0))

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Model", "Cost what-if", "Live stream"])

with tab1:
    st.markdown('<div class="br-kicker">01 / Project overview</div>', unsafe_allow_html=True)
    st.header("A big-data pipeline, from events to decisions")
    st.write(
        "Cluster traces contain millions of events, but decisions happen at task submission. "
        "This project reconstructs task lifecycles with Apache Spark, trains failure-risk models "
        "and translates wasted compute into an illustrative cost."
    )
    st.caption("The project supports Google ClusterData 2011 traces and synthetic data. "
               "See Run details for the selected inputs.")

    c = st.columns(4)
    c[0].metric("Events read", f"{ds['events_total']:,}" if ds.get("events_total") is not None else "n/a")
    c[1].metric("Labeled tasks", f"{ds['tasks']:,}" if ds.get("tasks") is not None else "n/a")
    c[2].metric("Failure / eviction rate", f"{ds['label_rate']:.1%}" if ds.get("label_rate") is not None else "n/a")
    c[3].metric("Test tasks", f"{m['n_test']:,}" if m.get("n_test") is not None else "n/a")
    st.caption("Event and task totals cover the selected run; model results use the held-out test period.")

    st.subheader("How the project works")
    stages = [
        ("01 · INGEST", "Cluster events", "Read time-ordered task events and, when available, CPU usage."),
        ("02 · TRANSFORM", "Build task lifecycles", "Use Spark to reconstruct attempts, labels and wasted runtime."),
        ("03 · PREDICT", "Train and evaluate", "Compare baselines, logistic regression and boosted trees over time."),
        ("04 · ESTIMATE", "Quantify the impact", "Price wasted compute and explore the cost of flagging risky tasks."),
    ]
    for column, (label, title, description) in zip(st.columns(4), stages):
        with column:
            with st.container(border=True):
                st.caption(label)
                st.markdown(f"**{title}**")
                st.write(description)

    st.subheader("What the selected run tells us")
    left, right = st.columns(2)
    with left:
        with st.container(border=True):
            st.markdown("**Evaluation**")
            model = m.get("gbt_calibrated") or m.get("gbt")
            if model and model.get("auc_pr") is not None and model.get("auc_roc") is not None:
                name = "Calibrated GBT" if m.get("gbt_calibrated") else "GBT"
                st.write(f"{name} on the test set: **{model['auc_pr']:.3f} AUC-PR** "
                         f"and **{model['auc_roc']:.3f} AUC-ROC**.")
            else:
                st.write("Model scores are not available for this run.")
            st.caption("AUC-PR is useful when failures are relatively rare. Compare all models in the Model tab.")
    with right:
        with st.container(border=True):
            st.markdown("**Scope and methodology**")
            window = ds.get("window_hours")
            st.write(f"Trace window: **{window:.1f} hours**." if window is not None
                     else "Trace-window duration is not available for this run.")
            st.caption("Features come from submission time; validation and test periods follow training in time.")

    st.subheader("Compute waste: two views")
    st.caption("Dollar values are estimates under stated assumptions, not actual cloud bills.")
    requested, saved = st.columns(2)
    with requested:
        with st.container(border=True):
            st.markdown("**Interactive estimate · requested CPU**")
            if d is None:
                st.write("Test predictions are not available for the interactive estimate.")
            else:
                total = d.usd.sum()
                st.metric("Test-window waste", f"${d.waste_usd.sum():,.0f}")
                st.caption(f"{d.waste_usd.sum() / total:.1%} of estimated test compute."
                           if total else "The estimated test compute is zero.")
            st.caption("Responds to the sidebar's cores and price settings.")
    with saved:
        with st.container(border=True):
            st.markdown("**Saved run result**")
            if saved_cost and saved_cost.get("test_window_wasted_usd") is not None:
                st.metric("Test-window waste", f"${saved_cost['test_window_wasted_usd']:,.0f}")
                st.caption(f"CPU source: {saved_cost.get('cpu_source', 'not recorded')}.")
                st.caption("Uses the assumptions saved with the run; it does not change with the sidebar.")
            else:
                st.write("A saved cost summary is not available for this run.")

    st.subheader("Explore the evidence")
    a, b = st.columns(2)
    for col, img, caption in (
        (a, "01_failure_by_priority_class.png", "Failure and eviction rates by task characteristics."),
        (b, "06_waste_by_cause.png", "Saved cost analysis by cause; uses the run's saved assumptions."),
    ):
        if os.path.exists(f"{F}/{img}"):
            col.image(f"{F}/{img}", width="stretch")
            col.caption(caption)

    with st.expander("Run details"):
        st.write(f"Input files: {cfg.get('n_files', 'not recorded')} · "
                 f"Python: {cfg.get('python') or 'not recorded'} · "
                 f"PySpark: {cfg.get('pyspark') or 'not recorded'}")
        st.write(f"Label definition: {ds.get('label_definition', 'not recorded')} · "
                 f"Created: {cfg.get('created', 'not recorded')}")
        st.write(f"Input pattern: {cfg.get('events') or 'not recorded'}")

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
    st.subheader("Explore a cost scenario")
    st.caption("This interactive view uses requested CPU and the sidebar assumptions, "
               "which may differ from the run's saved measured-usage analysis.")
    if d is None:
        st.warning(f"Test predictions are not available ({P['proc']}). "
                   "The interactive cost scenario requires this run's saved predictions.")
    else:
        run_thr = saved_cost.get("best_threshold", 0.2) if saved_cost is not None else 0.2
        thr = st.slider("Flag a task when predicted failure probability is at least", 0.01, 0.99,
                        float(run_thr), 0.01, key=f"thr_{run}",
                        help="Starts at this run's threshold, which was chosen on the validation period.")
        bad = d.label == 1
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
    st.subheader("Live scoring replay")
    st.caption("Historical Google ClusterData events are replayed; this is not live Google data.")
    cloud_bucket = os.environ.get("BURNRATE_S3_BUCKET")
    if not cloud_bucket:
        st.write("Start the stream in two terminals, then watch batches arrive here:")
        st.code(f"python stream/stream_score.py --run {run}   # terminal 1\n"
                f"python stream/replay.py --run {run} --events \"{cfg.get('events')}\"   # terminal 2",
                language="bash")

    @st.fragment(run_every=5)
    def live():
        if cloud_bucket:
            import boto3
            from botocore.exceptions import BotoCoreError, ClientError
            from cloud_stream_control import start_replay
            try:
                obj = boto3.client("s3").get_object(Bucket=cloud_bucket, Key="live/status.json")
            except ClientError as error:
                if error.response["Error"]["Code"] in ("NoSuchKey", "404"):
                    snapshot = None
                else:
                    st.error(f"Cannot read cloud replay status: {error}")
                    return
            else:
                snapshot = json.load(obj["Body"])
            if snapshot and snapshot["run"] != run:
                st.info(f"The cloud replay uses run {snapshot['run']}. Select it in the sidebar.")
                return
            st.caption("The last results stay here. Updating starts a temporary AWS task.")
            if st.button("Update replay", key="update_cloud_replay"):
                try:
                    started = start_replay(cloud_bucket)
                except (BotoCoreError, ClientError, RuntimeError) as error:
                    st.error(f"Could not start the cloud replay: {error}")
                else:
                    if started:
                        st.success("Replay requested. Results will update as batches are scored.")
                    else:
                        st.info("A replay is already running or a request is awaiting verification.")
            if snapshot is None:
                st.info("The cloud replay has not published a status yet.")
                return
            updated = datetime.fromisoformat(snapshot["updated_at"])
            age = (datetime.now(timezone.utc) - updated).total_seconds()
            if snapshot["state"] == "failed":
                st.error(f"Cloud replay failed: {snapshot.get('error', 'unknown error')}")
            elif snapshot["state"] in ("running", "starting") and age > 90:
                st.warning(f"Cloud replay status is stale (last updated {int(age)} seconds ago).")
            elif snapshot["state"] == "starting":
                st.info("Cloud replay is starting; previous results remain visible.")
            elif snapshot["state"] == "completed":
                st.caption("Replay completed. Results remain available until the next update.")
            else:
                st.caption("Cloud replay is scoring the test-window events.")
            s = pd.DataFrame(snapshot.get("batches", []))
            top = pd.DataFrame(snapshot.get("top", []))
        else:
            log = f"{R}/stream_log.csv"
            if not os.path.exists(log):
                st.info("Waiting for the first batch...")
                return
            s = pd.read_csv(log)
            top_path = f"{R}/stream_top.csv"
            top = pd.read_csv(top_path) if os.path.exists(top_path) else pd.DataFrame()
        if s.empty:
            st.info("Waiting for the first scored batch...")
            return
        s["tasks"] = pd.to_numeric(s["tasks"])
        s["flagged"] = pd.to_numeric(s["flagged"])
        totals = snapshot.get("totals", {}) if cloud_bucket else {}
        batch_count = totals.get("batches", len(s))
        task_count = totals.get("tasks", s.tasks.sum())
        flagged_count = totals.get("flagged", s.flagged.sum())
        if cloud_bucket and totals:
            s["batch"] = range(int(batch_count) - len(s) + 1, int(batch_count) + 1)
        else:
            s["batch"] = pd.to_numeric(s["batch"])
        c = st.columns(3)
        c[0].metric("Batches scored", batch_count)
        c[1].metric("Tasks scored", f"{task_count:,}")
        c[2].metric("Tasks flagged", f"{flagged_count:,}", f"{flagged_count / task_count:.0%} of tasks")
        if cloud_bucket and totals:
            st.caption("Totals include repeated replayed events; the chart shows the latest 50 batches.")
        else:
            st.caption("Counts cover the available replay batches.")
        st.bar_chart(s.set_index("batch")[["flagged"]], color="#f87171")
        if not top.empty:
            st.write("Riskiest tasks in the latest batch")
            st.dataframe(top, hide_index=True, width="stretch")
    live()
