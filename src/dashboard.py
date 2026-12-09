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
    .br-flow-arrow { display: block; text-align: center; font-weight: bold; }
    .br-flow-arrow::after { content: "→"; }
    .br-arrow { text-align: center; padding: .3rem; font-weight: bold; }
    @media (max-width: 640px) {
        .br-flow-arrow::after { content: "↓"; }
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


def load_cloud_replay(bucket, run=None):
    """Read a saved run snapshot, falling back to the shared replay status."""
    import boto3
    from botocore.exceptions import ClientError

    keys = [f"live/runs/{run}.json", "live/status.json"] if run else ["live/status.json"]
    s3 = boto3.client("s3")
    for key in keys:
        try:
            obj = s3.get_object(Bucket=bucket, Key=key)
        except ClientError as error:
            if error.response["Error"]["Code"] in ("NoSuchKey", "404"):
                continue
            raise
        return json.load(obj["Body"])
    return None


def rate(numerator, denominator):
    """Format a share without rounding partial shares to zero or one."""
    if not denominator:
        return "n/a"
    value = numerator / denominator
    formatted = f"{value:.1%}"
    if value < 1 and formatted == "100.0%":
        return "<100%"
    if value > 0 and formatted == "0.0%":
        return ">0%"
    return formatted


def select_pipeline_stage(key, stage):
    """Keep the selected pipeline stage for the current run."""
    st.session_state[key] = stage


def sample_raw_events(pattern, limit=8):
    """Read a small sample from the first available local event file."""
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
    """Read a bounded sample of available columns from one Parquet file."""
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
    """Find a bounded set of raw events for one processed task."""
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
cloud_bucket = os.environ.get("BURNRATE_S3_BUCKET")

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

tab1, pipeline, tab2, tab3, tab4 = st.tabs(["Overview", "Pipeline", "Model", "Cost what-if", "Live stream"])

with tab1:
    st.markdown('<div class="br-kicker">Project overview</div>', unsafe_allow_html=True)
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

    st.subheader("Retry-aware wasted runtime")
    all_attempts = ds.get("wasted_runtime_hours_all_attempts")
    final_attempt = ds.get("wasted_runtime_hours_final_attempt_only")
    if all_attempts is not None and final_attempt is not None:
        a, b = st.columns(2)
        a.metric("All attempts", f"{all_attempts:,.0f} h")
        b.metric("Final attempt only", f"{final_attempt:,.0f} h")
        ratio = f" ({all_attempts / final_attempt:.2f}× as much)" if final_attempt > 0 else ""
        st.caption("Across the full run, including failed or evicted attempts before a later retry"
                   f"{ratio}. These are execution hours, not CPU core-hours.")
    else:
        st.info("Comparable retry-aware and final-attempt runtime totals are not available for this run.")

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

with pipeline:
    st.badge(f"Run: {run}", color="primary")
    st.markdown('<div class="br-kicker">Data pipeline</div>', unsafe_allow_html=True)
    st.header("Follow the data through BurnRate")
    st.write("Select a stage in the diagram. Independent examples, not the same tasks tracked end to end.")
    stages = ["Raw events", "Processed tasks", "Predictions", "Cost analysis", "Historical replay"]
    stage_key = f"stage_{run}"
    if stage_key not in st.session_state:
        st.session_state[stage_key] = stages[0]
    stage = st.session_state[stage_key]
    flow = st.columns([1, 0.1, 1, 0.1, 1], vertical_alignment="center")
    stage_technology = ["Trace CSV", "Spark SQL → Parquet", "Spark MLlib · train, validate and score"]
    for index, name in enumerate(stages[:3]):
        flow[index * 2].button(f"{index + 1:02d} · {name}", key=f"stage_button_{run}_{index}",
                               on_click=select_pipeline_stage, args=(stage_key, name),
                               type="primary" if stage == name else "secondary", width="stretch")
        flow[index * 2].caption(stage_technology[index])
        if index < 2:
            flow[index * 2 + 1].markdown('<span class="br-flow-arrow" aria-hidden="true"></span>',
                                          unsafe_allow_html=True)
    st.markdown('<div class="br-arrow">↓ Separate analyses ↓</div>', unsafe_allow_html=True)
    branches = st.columns(2)
    for index, name in enumerate(stages[3:], start=3):
        branches[index - 3].button(f"{index + 1:02d} · {name}", key=f"stage_button_{run}_{index}",
                                   on_click=select_pipeline_stage, args=(stage_key, name),
                                   type="primary" if stage == name else "secondary", width="stretch")
    stage_details = {
        "Raw events": ("Trace CSV", "Event rows", ds.get("events_total")),
        "Processed tasks": ("Event rows", "Attempts and labeled task lifecycles", ds.get("tasks")),
        "Predictions": ("Submission-time features and model", "Test risk scores and outcomes", None),
        "Cost analysis": ("Predictions and task CPU", "Saved intervention scenario", None),
        "Historical replay": ("Recorded submission events and model", "Scored batches", None),
    }
    source, output, count = stage_details[stage]
    st.caption(f"Input: {source} · Output: {output}"
               + (f" · Run summary rows: {count:,}" if count is not None else ""))
    archived_events = os.path.join(P["proc"], "raw_task_events")
    event_pattern = (os.path.join(archived_events, "*.csv.gz")
                     if os.path.isdir(archived_events) else cfg.get("events"))

    if stage == "Raw events":
        st.write("Each input row is an event such as SUBMIT, SCHEDULE, EVICT, FAIL or FINISH. "
                 "A task can have multiple events.")
        event_file, events = sample_raw_events(event_pattern)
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

    elif stage == "Processed tasks":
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
                                                           matching_events(event_pattern, job_id, task_index))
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

    elif stage == "Predictions":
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

    elif stage == "Cost analysis":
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
                       "Uses the saved run assumptions and threshold, not interactive changes. "
                       "See Cost what-if for an interactive requested-CPU scenario.")
            st.table(pd.DataFrame([{"Test-window waste ($)": waste, "Net savings ($)": savings}]))

    elif stage == "Historical replay":
        st.write("Recorded submission events are replayed and scored in batches. "
                 "Open Live stream to see available batch counts and high-risk examples; "
                 "the replay is not live Google data.")
        if cloud_bucket:
            from botocore.exceptions import BotoCoreError, ClientError
            try:
                snapshot = load_cloud_replay(cloud_bucket, run)
            except (BotoCoreError, ClientError) as error:
                st.error(f"Cannot read cloud replay status: {error}")
                snapshot = None
            else:
                if snapshot and snapshot["run"] != run:
                    st.info(f"The cloud replay uses run {snapshot['run']}. Select it in the sidebar.")
                elif snapshot and snapshot.get("top"):
                    totals = snapshot.get("totals", {})
                    if "tasks" in totals:
                        st.caption(f"Replay tasks scored: {totals['tasks']:,} "
                                   "(includes repeated submissions across replays).")
                    st.caption("High-risk examples from the latest published replay batch.")
                    st.dataframe(pd.DataFrame(snapshot["top"]).head(8), hide_index=True, width="stretch",
                                 alt="Example high-risk tasks from the latest replay batch.")
                else:
                    st.info("No replay sample has been published for this run. Use Live stream to start a replay.")
        else:
            replay_sample = os.path.join(R, "stream_top.csv")
            if os.path.exists(replay_sample):
                st.dataframe(pd.read_csv(replay_sample).head(8), hide_index=True, width="stretch",
                             alt="Example high-risk tasks from the latest replay batch.")
            else:
                st.info("No replay sample has been saved for this run.")

with tab2:
    rows = [("User-rate baseline", "baseline_user_rate"), ("Priority-only baseline", "baseline_priority"),
            ("Logistic regression", "logistic_regression"), ("Gradient-boosted trees", "gbt"),
            ("GBT, calibrated", "gbt_calibrated")]
    tbl = pd.DataFrame([{"Model": n, "AUC-ROC": m[k]["auc_roc"], "AUC-PR": m[k]["auc_pr"]} for n, k in rows if k in m])
    st.dataframe(tbl.style.format({"AUC-ROC": "{:.3f}", "AUC-PR": "{:.3f}"}), hide_index=True, width="stretch")
    st.subheader("Chronological evaluation")
    periods = [("Fit" if m.get("n_val") is not None else "Training", "n_train"),
               ("Validation", "n_val"), ("Test", "n_test")]
    for column, (label, key) in zip(st.columns(3), periods):
        value = m.get(key)
        column.metric(f"{label} tasks", f"{value:,}" if value is not None else "n/a")
    st.caption("Earlier submissions → later submissions. Models are trained on the fit period when a "
               "validation split is recorded; test evaluates later tasks. Validation can be used for "
               "calibration and policy selection.")
    st.caption("Fit-period user history is not strictly point-in-time for every training task, "
               "so stricter as-of evaluation is needed before production use.")
    if m.get("test_pos_rate") is not None:
        st.caption(f"Random-guess AUC-PR = test base rate {m['test_pos_rate']:.1%}.")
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
        c[0].metric("Tasks flagged", rate(int(f.sum()), len(d)))
        c[1].metric("Precision", rate(int(tp), int(tp + fp)))
        c[2].metric("Recall", rate(int(tp), int(tp + fn)))
        c[3].metric("Waste avoided", f"${avoided:,.0f}")
        c[4].metric("Net savings", f"${avoided - cost:,.0f}")

        st.subheader("Selected threshold vs flag all")
        flag_all_avoided = recovery * d.waste_usd.sum()
        flag_all_overhead = overhead * d.usd.sum()
        comparison = pd.DataFrame([
            {"Policy": "Selected threshold", "Tasks flagged": rate(int(f.sum()), len(d)),
             "Waste avoided": avoided, "Overhead": cost, "Net savings": avoided - cost},
            {"Policy": "Flag all", "Tasks flagged": rate(len(d), len(d)),
             "Waste avoided": flag_all_avoided, "Overhead": flag_all_overhead,
             "Net savings": flag_all_avoided - flag_all_overhead},
        ]).set_index("Policy")
        st.table(comparison.style.format({key: "${:,.2f}" for key in
                                        ("Waste avoided", "Overhead", "Net savings")}))
        st.caption("Both use requested CPU and the current sidebar assumptions, not measured savings "
                   "or the run's saved results, which may use measured CPU.")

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
            selection = ("Each cell's threshold was re-selected on validation; this can make test results "
                         "non-monotonic. " if saved_cost and saved_cost.get("threshold_chosen_on") == "validation"
                         else "Threshold selection details depend on the saved run. ")
            st.caption("Test net savings as a share of waste. " + selection
                       + "The saved analysis uses the run's CPU source and assumptions, "
                       "not the interactive sidebar settings.")
        else:
            st.warning("The saved sensitivity file does not contain the expected columns.")
    else:
        st.info("A sensitivity analysis is not available for this run.")

with tab4:
    st.subheader("Live scoring replay")
    st.caption("Historical Google ClusterData events are replayed; this is not live Google data.")
    if not cloud_bucket:
        st.write("Start the stream in two terminals, then watch batches arrive here:")
        st.code(f"python stream/stream_score.py --run {run}   # terminal 1\n"
                f"python stream/replay.py --run {run} --events \"{cfg.get('events')}\"   # terminal 2",
                language="bash")

    @st.fragment(run_every=5)
    def live():
        if cloud_bucket:
            from botocore.exceptions import BotoCoreError, ClientError
            from cloud_stream_control import clear_replay, start_replay, stop_replay
            try:
                snapshot = load_cloud_replay(cloud_bucket)
            except (BotoCoreError, ClientError) as error:
                st.error(f"Cannot read cloud replay status: {error}")
                return
            if snapshot and snapshot["run"] != run:
                st.info(f"The cloud replay uses run {snapshot['run']}. Select it in the sidebar.")
                return
            st.caption("Update starts a shared AWS task that repeats historical submissions until stopped. "
                       "AWS charges continue while it runs, even if you close this page.")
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
            if st.button("Stop replay", key="stop_cloud_replay"):
                try:
                    stopped = stop_replay(cloud_bucket)
                except (BotoCoreError, ClientError, RuntimeError) as error:
                    st.error(f"Could not stop the cloud replay: {error}")
                else:
                    if stopped:
                        st.success("Stop requested. The last results will remain available.")
                    else:
                        st.info("No replay can be stopped yet; if it is starting, try again shortly.")
            if st.button("Clear live stream", key="clear_cloud_replay"):
                try:
                    cleared = clear_replay(cloud_bucket, run)
                except (BotoCoreError, ClientError, RuntimeError) as error:
                    st.error(f"Could not clear the cloud replay: {error}")
                else:
                    if cleared:
                        st.rerun()
                    else:
                        st.info("Stop the replay and wait for it to finish before clearing.")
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
            elif snapshot["state"] == "stopped":
                st.caption("Replay stopped. Results remain available until the next update.")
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
            if cloud_bucket and snapshot.get("totals") == {"batches": 0, "tasks": 0, "flagged": 0}:
                c = st.columns(3)
                c[0].metric("Batches scored", 0)
                c[1].metric("Tasks scored", "0")
                c[2].metric("Tasks flagged", "0")
            st.info("Waiting for the first scored batch...")
            return
        if "threshold" in s.columns and not s["threshold"].dropna().empty:
            st.caption(f"Latest replay threshold: {float(s['threshold'].dropna().iloc[-1]):.3g}. "
                       "This may differ from the saved cost-analysis threshold.")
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
            st.caption("Totals include repeated replayed events and may include earlier thresholds; "
                       "the chart shows the latest 50 batches.")
        else:
            st.caption("Counts cover the available replay batches.")
        st.bar_chart(s.set_index("batch")[["flagged"]], color="#f87171")
        if not top.empty:
            st.write("Riskiest tasks in the latest batch")
            st.dataframe(top, hide_index=True, width="stretch")
    live()
