# Getting the real data

The pipeline reads 13-column, header-less CSV in the Google ClusterData 2011 `task_events` layout:
time, missing_info, job_id, task_index, machine_id, event_type, user, sched_class, priority, cpu_req, ram_req, disk_req, diff_machine
Event types: 0 SUBMIT, 1 SCHEDULE, 2 EVICT, 3 FAIL, 4 FINISH, 5 KILL, 6 LOST.

Verify against the trace's own format document before you trust it: the schema was written from memory of the 2011 format.

## Option A (recommended for one week): 2011 trace
Public bucket `gs://clusterdata-2011-2/`, folder `task_events/` (about 500 gzipped part files). Spark reads .csv.gz directly.
Start with 5 to 10 part files (`mkdir -p data/raw/real/task_events; gsutil -m cp "gs://clusterdata-2011-2/task_events/part-0000[0-9]-of-00500.csv.gz" data/raw/real/task_events/`),
get everything working, then scale up. One part file is roughly 1 to 2 million events.
Caveat: tasks whose SUBMIT is before the trace window or whose end is after it are dropped, so use contiguous parts.

## Option B: 2019 trace (what the proposal may cite)
It lives in BigQuery (`google.com:google-cluster-data`) and needs a GCP project. Export `instance_events` for one cell
to GCS as CSV, then map columns to the 13 above (collection_id -> job_id, instance_index -> task_index,
type names -> numbers, resource_request.cpus/memory -> cpu_req/ram_req). Allow a full day for this. Only do it if the
proposal promised 2019.

## Option C: Loghub
Not supported by this code. It is log text, not task events, so it needs a different pipeline.
