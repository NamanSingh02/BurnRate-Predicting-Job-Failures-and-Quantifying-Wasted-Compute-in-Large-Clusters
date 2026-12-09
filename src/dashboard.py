"""BurnRate dashboard. Run from the repo root after run_all.sh:   streamlit run src/dashboard.py

Reads only files the pipeline already wrote: runs/<run>/ (small, in git) and
data/processed/<run>/ (large, local only). No Spark needed. Pick the run in the sidebar.
"""
import glob, json, os, sys
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import streamlit as st
sys.path.insert(0, os.path.dirname(__file__))
from common import EVENT_COLS, EVENT_NAMES, RUNS_DIR, list_runs, run_paths

st.set_page_config(page_title="BurnRate", page_icon="📊", layout="wide")
if not os.environ.get("BURNRATE_S3_BUCKET"):
    st.markdown('<style>[data-testid="stAppDeployButton"] { display: none; }</style>',
                unsafe_allow_html=True)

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
        color: color-mix(in srgb, currentColor 45%, #8900e1); font-size: 0.72rem; font-weight: 800;
        letter-spacing: 0.14em; text-transform: uppercase; margin-bottom: 0.25rem;
    }
    [data-testid="stMetric"] {
        background: color-mix(in srgb, #8900e1 5%, transparent);
        border: 1px solid color-mix(in srgb, currentColor 12%, transparent); border-radius: 10px;
        padding: 1rem 1.1rem; box-shadow: 0 4px 18px rgba(20, 45, 80, 0.04);
    }
    [data-testid="stMetricValue"] { font-size: clamp(1.2rem, 2.3vw, 2rem); }
    [data-testid="stMetricLabel"] p { white-space: normal; }
    [data-testid="stFullScreenFrame"]:has(> [data-testid="stDataFrame"]) {
        max-width: 100%; overflow-x: auto;
    }
    [data-testid="stVerticalBlockBorderWrapper"] > div {
        background: color-mix(in srgb, currentColor 4%, transparent);
        border-color: color-mix(in srgb, currentColor 12%, transparent); border-radius: 14px;
    }
    [data-testid="stTabs"] [role="tablist"] {
        gap: 0.3rem; border-bottom: 1px solid color-mix(in srgb, currentColor 14%, transparent);
    }
    [data-testid="stTabs"] [role="tab"] { padding: 0.7rem 1rem; }
    [data-testid="stTabs"] [role="tab"][aria-selected="true"] {
        color: color-mix(in srgb, currentColor 35%, #8900e1);
    }
    .br-flow { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: .75rem; }
    .br-node, .br-branch, .br-output {
        padding: .8rem; border: 1px solid color-mix(in srgb, currentColor 15%, transparent);
        border-radius: 10px; background: color-mix(in srgb, #8900e1 5%, transparent);
    }
    .br-node strong, .br-branch strong { display: block; }
    .br-node span, .br-branch span { font-size: .85rem; }
    .br-branches { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .75rem; }
    .br-arrow { color: #8900e1; text-align: center; padding: .3rem; font-weight: bold; }
    .br-output { text-align: center; }
    @media (max-width: 640px) {
        .block-container { padding: 1rem 1rem 3rem; }
        .br-flow, .br-branches { grid-template-columns: 1fr; }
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


def classification_counts(predictions, threshold):
    bad = predictions.label == 1
    flagged = predictions.score >= threshold
    return flagged, (
        int((flagged & bad).sum()), int((flagged & ~bad).sum()),
        int((~flagged & bad).sum()), int((~flagged & ~bad).sum()),
    )


def rate(numerator, denominator):
    if not denominator:
        return "n/a"
    value = numerator / denominator
    formatted = f"{value:.1%}"
    if value < 1 and formatted == "100.0%":
        return "<100%"
    if value > 0 and formatted == "0.0%":
        return ">0%"
    return formatted


def sample_raw_events(pattern, limit=8):
    if not pattern or "://" in pattern:
        return None, None
    files = sorted(path for path in glob.glob(pattern) if os.path.isfile(path))
    if not files:
        return None, None
    columns = ["time", "job_id", "task_index", "event_type", "priority", "cpu_req", "ram_req"]
    sample = pd.read_csv(files[0], header=None, names=EVENT_COLS, usecols=columns, nrows=limit)
    sample.insert(sample.columns.get_loc("event_type") + 1, "event_name",
                  sample["event_type"].map(EVENT_NAMES).fillna("Unknown"))
    return files[0], sample


def sample_parquet(path, columns, limit=8):
    files = sorted(glob.glob(os.path.join(path, "*.parquet")))
    if not files:
        return None
    parquet = pq.ParquetFile(files[0])
    available = [column for column in columns if column in parquet.schema_arrow.names]
    if not available:
        return pd.DataFrame()
    batch = next(parquet.iter_batches(batch_size=limit, columns=available), None)
    return batch.to_pandas() if batch is not None else pd.DataFrame(columns=available)


def matching_events(pattern, job_id, task_index, scan_limit=2_000_000, result_limit=200):
    files = sorted(path for path in glob.glob(pattern) if os.path.isfile(path)) if pattern and "://" not in pattern else []
    columns = ["time", "job_id", "task_index", "event_type"]
    found, scanned, matched = [], 0, 0
    for path in files:
        remaining = scan_limit - scanned
        if remaining <= 0:
            break
        for chunk in pd.read_csv(path, header=None, names=EVENT_COLS, usecols=columns,
                                 dtype={"job_id": "Int64", "task_index": "Int64"},
                                 nrows=remaining, chunksize=50000):
            scanned += len(chunk)
            rows = chunk[(chunk.job_id == job_id) & (chunk.task_index == task_index)]
            matched += len(rows)
            if sum(len(part) for part in found) < result_limit:
                found.append(rows.head(result_limit - sum(len(part) for part in found)))
    events = pd.concat(found, ignore_index=True) if found else pd.DataFrame(columns=columns)
    if not events.empty:
        events = events.sort_values("time").reset_index(drop=True)
        events["event_name"] = events.event_type.map(EVENT_NAMES).fillna("Unknown")
    return events, scanned, matched, bool(files)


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
    recovery = st.slider("Share of flagged waste assumed recoverable", 0.0, 1.0, 0.5, 0.05)
    overhead = st.slider("Overhead per flagged task (share of its compute)", 0.0, 0.5, 0.05, 0.01)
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

run_thr = saved_cost.get("best_threshold") if saved_cost is not None else None
threshold_source = saved_cost.get("threshold_chosen_on") if saved_cost else None
tab1, pipeline, tab2, tab3, tab4 = st.tabs(
    ["Overview", "Pipeline", "Model", "Cost what-if", "Historical replay"]
)

with tab1:
    st.markdown('<div class="br-kicker">01 / Project overview</div>', unsafe_allow_html=True)
    st.header("What happened in this run?")
    st.caption("A task is labeled positive if it was ever evicted or failed. "
               "Results describe the selected trace, not all cluster workloads.")

    c = st.columns(5)
    c[0].metric("Events read", f"{ds['events_total']:,}" if ds.get("events_total") is not None else "n/a")
    c[1].metric("Labeled tasks", f"{ds['tasks']:,}" if ds.get("tasks") is not None else "n/a")
    c[2].metric("Failure / eviction rate", f"{ds['label_rate']:.1%}" if ds.get("label_rate") is not None else "n/a")
    waste_hours = ds.get("wasted_runtime_hours_all_attempts")
    saved_waste = saved_cost.get("test_window_wasted_usd") if saved_cost else None
    c[3].metric("Wasted runtime", f"{waste_hours:,.0f} h" if waste_hours is not None else "n/a")
    c[4].metric("Saved test waste estimate", f"${saved_waste:,.0f}" if saved_waste is not None else "n/a")
    st.caption("Runtime sums failed or evicted attempts across the run; it is not CPU core-hours. "
               "The saved cost is a test-window estimate, not a bill.")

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
            st.caption("Validation and test periods follow training in time. "
                       "The fit-period user history is not strictly point-in-time.")

    st.subheader("Compute waste: two views")
    st.caption("Both estimates cover the test window. They use different CPU inputs and assumptions; "
               "neither is an actual cloud bill.")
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
            st.markdown("**Saved run result · run's CPU source**")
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
            col.image(f"{F}/{img}", width="stretch", alt=caption)
            col.caption(caption)

    st.subheader("How the project works")
    stages = [
        ("01 · INGEST", "Cluster events", "Read task events and, when available, CPU usage."),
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

    with st.expander("Run details"):
        st.caption("The project supports Google ClusterData 2011 traces and synthetic data.")
        st.write(f"Input files: {cfg.get('n_files', 'not recorded')} · "
                 f"Python: {cfg.get('python') or 'not recorded'} · "
                 f"PySpark: {cfg.get('pyspark') or 'not recorded'}")
        st.write(f"Label definition: {ds.get('label_definition', 'not recorded')} · "
                 f"Created: {cfg.get('created', 'not recorded')}")
        st.write(f"Input pattern: {cfg.get('events') or 'not recorded'}")

with pipeline:
    st.markdown('<div class="br-kicker">Pipeline / From data to decisions</div>', unsafe_allow_html=True)
    st.header("Follow the data through BurnRate")
    st.write("Explore the inputs and outputs of each stage for the selected run. "
             "The small samples below are independent examples, not the same tasks tracked end to end.")
    st.markdown("""
    <div class="br-flow" aria-label="Raw events flow through Spark SQL into Parquet and Spark MLlib">
        <div class="br-node"><strong>01 · Raw events →</strong><span>Trace CSV</span></div>
        <div class="br-node"><strong>02 · Spark SQL →</strong><span>Attempts and task lifecycles</span></div>
        <div class="br-node"><strong>03 · Parquet →</strong><span>Tasks, features and labels</span></div>
        <div class="br-node"><strong>04 · Spark MLlib</strong><span>Train, validate and score</span></div>
    </div>
    <div class="br-arrow">↓ Batch analysis and historical streaming ↓</div>
    <div class="br-branches">
        <div class="br-branch"><strong>Cost analysis</strong><span>Waste, thresholds and sensitivity</span></div>
        <div class="br-branch"><strong>Historical replay</strong><span>Incremental scoring and risk flags</span></div>
    </div>
    <div class="br-arrow">↓</div>
    <div class="br-output"><strong>Streamlit dashboard</strong> · Explore results and trade-offs</div>
    """, unsafe_allow_html=True)
    st.caption("This is the implemented workflow, not a claim that HDFS or Kafka was used for this run.")

    with st.expander("1 · Raw events: what goes in", expanded=True):
        st.write("Each input row is an event such as SUBMIT, SCHEDULE, EVICT, FAIL or FINISH. "
                 "A task can have multiple events.")
        event_file, events = sample_raw_events(cfg.get("events"))
        if events is None:
            st.info("The raw input files recorded for this run are not available here. "
                    "The saved run results can still be explored.")
        elif events.empty:
            st.info(f"The first available input file is empty: {event_file}")
        else:
            st.caption(f"First {len(events)} rows from {event_file}; not a representative sample. "
                       "Time is microseconds since the trace start; requested CPU and RAM are normalized.")
            st.dataframe(events, hide_index=True, width="stretch",
                         alt="Example raw task events from the selected input file.")

    with st.expander("2 · Processed tasks: what Spark produces"):
        st.write("Spark groups events into task lifecycles, pairs attempts, and records the outcome "
                 "and wasted runtime. Outcomes and wasted runtime are known after execution.")
        tasks = sample_parquet(P["tasks"], [
            "task_id", "job_id", "task_index", "n_submits", "n_attempts", "n_evicts", "n_fails",
            "fail_kind", "label", "runtime_sec", "wasted_runtime_sec",
        ])
        if tasks is None:
            st.info("The processed task table is not available for this run.")
        elif tasks.empty:
            st.info("The first processed Parquet file contains no sample rows or matching columns.")
        else:
            st.caption(f"First {len(tasks)} rows from one processed Parquet file; not a representative sample. "
                       f"Run label definition: {ds.get('label_definition', 'not recorded')}.")
            st.dataframe(tasks, hide_index=True, width="stretch",
                         alt="Example processed task lifecycles and outcomes.")
            if {"task_id", "job_id", "task_index"}.issubset(tasks.columns):
                eligible = tasks.dropna(subset=["job_id", "task_index"])
                if not eligible.empty:
                    example = eligible.sort_values("n_attempts", ascending=False).iloc[0] if "n_attempts" in eligible else eligible.iloc[0]
                    job_id, task_index = int(example["job_id"]), int(example["task_index"])
                    trace_key = f"task_trace_{run}"
                    st.caption(f"Find raw events for example task {example['task_id']}. "
                               "This searches up to 2 million input rows and may take a few seconds.")
                    if st.button("Find matching raw events", key=f"find_trace_{run}"):
                        with st.spinner("Searching the recorded event files..."):
                            st.session_state[trace_key] = (job_id, task_index,
                                                           matching_events(cfg.get("events"), job_id, task_index))
                    trace = st.session_state.get(trace_key)
                    if trace and trace[:2] == (job_id, task_index):
                        matched_events, scanned, matched, available = trace[2]
                        if not available:
                            st.info("The raw input files recorded for this run are not available here.")
                        elif matched_events.empty:
                            st.info(f"No matching events found in {scanned:,} scanned rows.")
                        else:
                            st.caption(f"Showing {len(matched_events):,} of {matched:,} matching events "
                                       f"in {scanned:,} scanned rows, alongside the same processed task below. "
                                       "The search is limited to the first 2 million input rows.")
                            st.dataframe(matched_events, hide_index=True, width="stretch",
                                         alt="Raw events matching the processed task example.")
                            st.dataframe(example.to_frame().T, hide_index=True, width="stretch",
                                         alt="Processed task corresponding to the raw events above.")

    with st.expander("3 · Predictions: features and model output"):
        st.write("The model uses submission-time features and a failure-rate lookup built from the fit period. "
                 "The later test outcomes below are for evaluation, not model inputs.")
        if d is None:
            st.info("The saved test predictions are not available for this run.")
        elif d.empty:
            st.info("The saved test predictions contain no rows.")
        else:
            columns = [name for name in [
                "task_id", "priority", "sched_class", "cpu_req", "ram_req", "user_fail_rate", "score", "label"
            ] if name in d.columns]
            sample = d.loc[:, columns].head(8).rename(
                columns={"score": "predicted_risk", "label": "observed_label"}
            )
            st.caption("First saved test-prediction rows, not a representative sample. "
                       + ("Risk uses calibrated probabilities." if "prob_cal" in d.columns
                          else "Risk uses uncalibrated model probabilities."))
            st.dataframe(sample, hide_index=True, width="stretch",
                         alt="Example test predictions with submission-time inputs and observed labels.")

    with st.expander("4 · Cost analysis: estimated impact"):
        st.write("The saved cost step prices test-window CPU waste and evaluates an illustrative intervention. "
                 "Its assumptions are not measured bills or confirmed savings.")
        if saved_cost is None:
            st.info("The saved cost summary is not available for this run.")
        else:
            waste = saved_cost.get("test_window_wasted_usd")
            savings = saved_cost.get("net_savings_usd_at_best")
            a, b = st.columns(2)
            a.metric("Saved test-window waste", f"${waste:,.2f}" if waste is not None else "n/a")
            b.metric("Saved estimated net savings", f"${savings:,.2f}" if savings is not None else "n/a")
            st.caption(f"CPU source: {saved_cost.get('cpu_source', 'not recorded')}. "
                       "Uses the saved run assumptions and threshold, not sidebar changes. "
                       "See Cost what-if for an interactive requested-CPU scenario.")

    with st.expander("5 · Historical replay: streaming output"):
        st.write("Recorded submission events are replayed and scored in batches. "
                 "Open Historical replay to see available batch counts and high-risk examples; "
                 "the replay is not live Google data.")

with tab2:
    st.markdown('<div class="br-kicker">02 / Model evaluation</div>', unsafe_allow_html=True)
    st.header("How well does the model identify risk?")
    st.write("The model ranks tasks by predicted risk at submission. A flag is a prediction, "
             "not evidence that a task actually failed.")
    rows = [("User-rate baseline", "baseline_user_rate"), ("Priority-only baseline", "baseline_priority"),
            ("Logistic regression", "logistic_regression"), ("Gradient-boosted trees", "gbt"),
            ("GBT, calibrated", "gbt_calibrated")]
    tbl = pd.DataFrame([{"Model": n, "AUC-ROC": m[k]["auc_roc"], "AUC-PR": m[k]["auc_pr"]} for n, k in rows if k in m])
    ranked = [(n, m[k].get("auc_pr")) for n, k in rows
              if k in m and m[k].get("auc_pr") is not None and np.isfinite(m[k]["auc_pr"])]
    if ranked:
        best_name, best_pr = max(ranked, key=lambda item: item[1])
        st.info(f"Highest test AUC-PR among these models: {best_name} ({best_pr:.3f}). "
                "Ranking performance alone does not establish a useful intervention policy.")
    st.dataframe(tbl.style.format({"AUC-ROC": "{:.3f}", "AUC-PR": "{:.3f}"}), hide_index=True, width="stretch")
    st.caption(f"Time-based split: train {m['n_train']:,} tasks, test {m['n_test']:,} later tasks. "
               f"Random-guess AUC-PR = base rate {m['test_pos_rate']:.1%}.")
    st.caption("AUC-PR summarizes precision and recall across thresholds; compare it with the test base rate. "
               "AUC-ROC summarizes ranking across thresholds.")

    st.subheader("Chronological evaluation")
    timeline = [
        ("n_train", "Fit" if m.get("n_val") is not None else "Training", "Train models and learn historical rates"),
        ("n_val", "Validation", "Calibrate scores and select the threshold" if m.get("n_val") is not None
         else "Validation details not recorded"),
        ("n_test", "Test", "Evaluate on later, held-out tasks"),
    ]
    for column, (key, label, description) in zip(st.columns(3), timeline):
        with column:
            with st.container(border=True):
                st.markdown(f"**{label}**")
                st.write(f"{m[key]:,} tasks" if m.get(key) is not None else "Count not recorded")
                st.caption(description)
    st.caption("Earlier submissions → later submissions. Counts and available split details depend on the run.")
    with st.expander("Features, cold starts and limitations"):
        st.write("**Available at submission:** priority, scheduling class, requested resources, "
                 "submission hour and a smoothed user failure rate. "
                 "**Not model inputs:** later outcomes, runtime and retry counts.")
        st.write("User rates are learned from the fit period and fall back to the fit-period average for unseen "
                 "users. Fit-period history is not strictly point-in-time for every training task, "
                 "so the results need a stricter as-of evaluation before production use.")

    st.subheader("What happens at the saved threshold?")
    if d is None:
        st.info("Test predictions are needed to calculate the confusion matrix.")
    elif run_thr is None:
        st.info("This run has no saved threshold for the confusion matrix.")
    else:
        flagged, (tp, fp, fn, tn) = classification_counts(d, float(run_thr))
        source = f"selected on {threshold_source}" if threshold_source else "selection period not recorded"
        st.caption(f"Saved threshold {run_thr:.2f} ({source}), applied to the test period.")
        a, b, c = st.columns(3)
        a.metric("Tasks flagged", rate(int(flagged.sum()), len(d)))
        b.metric("Precision", rate(tp, tp + fp))
        c.metric("Recall", rate(tp, tp + fn))
        st.write("**Precision:** of flagged tasks, how many were eventually evicted or failed? "
                 "**Recall:** of tasks eventually evicted or failed, how many were flagged?")
        if len(d) and flagged.all():
            st.warning("At this threshold every test task is flagged. A flag does not mean every task failed.")
        st.table(pd.DataFrame(
            {"Actually failed or evicted": [tp, fn], "Actually not labeled as failed or evicted": [fp, tn]},
            index=["Flagged", "Not flagged"],
        ))
        st.caption("Counts are test tasks with known outcomes. Change the threshold in Cost what-if "
                   "to explore a scenario; this table stays at the saved threshold.")

    st.subheader("Model evidence")
    a, b = st.columns(2)
    for col, img, description in (
        (a, "02_pr_roc.png", "Precision-recall and ROC curves for the evaluated models."),
        (b, "04_feature_importance.png", "Feature importance for the boosted-tree model."),
    ):
        if os.path.exists(f"{F}/{img}"):
            col.image(f"{F}/{img}", width="stretch", alt=description)
            col.caption(description)

with tab3:
    st.markdown('<div class="br-kicker">03 / Decision scenario</div>', unsafe_allow_html=True)
    st.header("What could an intervention save?")
    st.caption("Illustrative test-window scenario using requested CPU, not actual bills or proven savings. "
               "The run's saved result may use measured CPU where available.")
    st.write(f"**Assumptions:** {cores:g} cores per CPU unit · ${price:.3f} per core-hour · "
             f"{recovery:.0%} recovery of flagged waste · {overhead:.0%} overhead on flagged compute. "
             "Change these in the sidebar.")
    if d is None:
        st.warning(f"Test predictions are not available ({P['proc']}). "
                   "The interactive cost scenario requires this run's saved predictions.")
    else:
        initial_thr = float(run_thr) if run_thr is not None else 0.2
        thr = st.slider("Flag a task when predicted failure probability is at least", 0.01, 0.99,
                        initial_thr, 0.01, key=f"thr_{run}",
                        help="Starts at the saved run threshold when available; otherwise 0.20.")
        f, (tp, fp, fn, tn) = classification_counts(d, thr)
        avoided = recovery * d.loc[f, "waste_usd"].sum()
        cost = overhead * d.loc[f, "usd"].sum()
        a, b, c = st.columns(3)
        a.metric("Tasks flagged", rate(int(f.sum()), len(d)))
        b.metric("Precision", rate(tp, tp + fp))
        c.metric("Recall", rate(tp, tp + fn))
        if len(d) and f.all():
            st.warning("This threshold flags every test task; flagged does not mean failed.")
        st.subheader("Estimated savings calculation")
        a, b, c = st.columns(3)
        a.metric("Waste avoided", f"${avoided:,.0f}")
        b.metric("Intervention overhead", f"${cost:,.0f}")
        c.metric("Net savings", f"${avoided - cost:,.0f}")
        st.caption("Waste avoided − intervention overhead = net savings. "
                   "Overhead applies to all flagged tasks, including false alarms.")

        st.subheader("Compare intervention policies")
        all_avoided = recovery * d.waste_usd.sum()
        all_overhead = overhead * d.usd.sum()
        policies = pd.DataFrame([
            {"Policy": "Selected threshold", "Tasks flagged": rate(int(f.sum()), len(d)),
             "Waste avoided": avoided, "Overhead": cost, "Net savings": avoided - cost},
            {"Policy": "Flag all", "Tasks flagged": rate(len(d), len(d)),
             "Waste avoided": all_avoided, "Overhead": all_overhead, "Net savings": all_avoided - all_overhead},
            {"Policy": "Flag none", "Tasks flagged": rate(0, len(d)),
             "Waste avoided": 0.0, "Overhead": 0.0, "Net savings": 0.0},
        ])
        st.table(policies.set_index("Policy").style.format(
            {key: "${:,.2f}" for key in ("Waste avoided", "Overhead", "Net savings")}
        ))
        st.caption("All three are retrospective requested-CPU scenarios using the current sidebar assumptions, "
                   "not measured savings or policies tested in a live cluster.")

        ts = np.round(np.arange(0.01, 1.0, 0.01), 2)
        curve = []
        for t in ts:
            g = d.score >= t
            av = recovery * d.loc[g, "waste_usd"].sum()
            oc = overhead * d.loc[g, "usd"].sum()
            curve.append({"threshold": t, "avoided waste": av, "overhead": oc, "net savings": av - oc})
        curve = pd.DataFrame(curve).set_index("threshold")
        best = curve["net savings"].idxmax()
        st.subheader("How the threshold changes the scenario")
        st.line_chart(curve, color=["#4ade80", "#f87171", "#fbbf24"],
                      alt="Estimated avoided waste, intervention overhead and net savings across thresholds.")
        with st.expander("View chart data"):
            st.dataframe(curve, width="stretch")
        if run_thr is not None:
            source = f"selected on {threshold_source}" if threshold_source else "selection period not recorded"
            st.caption(f"The saved threshold ({run_thr:.2f}, {source}) uses the run's original cost assumptions; "
                       "changing the sidebar does not reselect it.")
        else:
            st.caption("No validation threshold is saved for this run; the slider starts at 0.20.")
        with st.expander("Why not choose the best threshold on the test set?"):
            st.write(f"The best threshold on this test window is {best:.2f} "
                     f"(net savings ${curve.loc[best, 'net savings']:,.0f}). It uses known test outcomes "
                     "and is optimistic, so it is not a recommended deployment threshold.")

    st.subheader("Saved sensitivity analysis")
    if os.path.exists(P["sensitivity"]):
        sensitivity = pd.read_csv(P["sensitivity"])
        needed = {"recovery", "overhead", "net_savings_share_of_waste"}
        if needed.issubset(sensitivity.columns):
            grid = sensitivity.pivot(index="recovery", columns="overhead", values="net_savings_share_of_waste")
            grid.index = [f"{value:.0%}" for value in grid.index]
            grid.columns = [f"{value:.0%}" for value in grid.columns]
            grid.index.name = "Recovery"
            grid.columns.name = "Overhead"
            st.table(grid.style.format("{:.1%}", na_rep="n/a"))
            selection = ("Each scenario's threshold was selected on validation. "
                         if threshold_source == "validation"
                         else "Threshold selection details depend on the saved run. ")
            st.caption("Test net savings as a share of waste. " + selection
                       + "This saved analysis uses the run's CPU source and assumptions, "
                       "not the interactive sidebar settings.")
        else:
            st.warning("The saved sensitivity file does not contain the expected columns.")
    else:
        st.info("A sensitivity analysis is not available for this run.")

with tab4:
    st.markdown('<div class="br-kicker">04 / Streaming demonstration</div>', unsafe_allow_html=True)
    st.header("Historical scoring replay")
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
            st.caption(f"Last status update: {updated.astimezone(timezone.utc):%Y-%m-%d %H:%M:%S UTC}")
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
            updated = datetime.fromtimestamp(os.path.getmtime(log), timezone.utc)
            st.caption(f"Last batch file update: {updated:%Y-%m-%d %H:%M:%S UTC}. "
                       "This timestamp does not indicate whether the scorer is running.")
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
        c[2].metric("Tasks flagged", f"{flagged_count:,}")
        st.caption(f"Flagged share: {rate(flagged_count, task_count)}. A flag is a prediction, not a confirmed failure.")
        if cloud_bucket and totals:
            st.caption("Totals include repeated replayed events; the chart shows the latest 50 batches.")
        else:
            st.caption("Counts cover the available replay batches and may include repeated events.")
        st.bar_chart(s.set_index("batch")[["flagged"]], color="#f87171",
                     alt="Number of replayed task submissions flagged in each batch.")
        if not top.empty:
            st.write("Riskiest tasks in the latest batch")
            st.dataframe(top, hide_index=True, width="stretch")
    live()
