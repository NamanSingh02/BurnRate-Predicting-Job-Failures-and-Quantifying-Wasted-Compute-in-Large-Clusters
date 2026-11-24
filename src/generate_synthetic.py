"""Writes SYNTHETIC task events in the Google 2011 task_events format.

Use this only to test the pipeline end to end. Never report its numbers as results.
"""
import argparse, os
import numpy as np
import pandas as pd

COLS = ["time", "missing_info", "job_id", "task_index", "machine_id", "event_type",
        "user", "sched_class", "priority", "cpu_req", "ram_req", "disk_req", "diff_machine"]


def main(a):
    rng = np.random.default_rng(a.seed)
    n = a.n_tasks
    days = 29
    users = np.array([f"user_{i:04d}" for i in range(a.n_users)])
    user_eff = dict(zip(users, rng.normal(0, 0.9, a.n_users)))
    u = rng.choice(users, n, p=rng.dirichlet(np.ones(a.n_users) * 0.5))
    submit = (rng.uniform(0, days * 86400, n) * 1e6).astype(np.int64) + 600_000_000
    sched = rng.choice([0, 1, 2, 3], n, p=[0.35, 0.40, 0.20, 0.05])
    prio = rng.choice([0, 1, 2, 4, 9, 11], n, p=[0.25, 0.30, 0.10, 0.15, 0.17, 0.03])
    cpu = np.clip(rng.beta(1.2, 12, n), 0.001, 0.9)
    ram = np.clip(rng.beta(1.0, 10, n), 0.001, 0.9)
    disk = np.clip(rng.beta(1.0, 40, n), 0.0001, 0.5)
    hour = (submit // 3_600_000_000) % 24
    logit = (-2.6 + 4.0 * ram + 3.0 * cpu + 0.9 * (prio <= 1) + 0.5 * (sched == 0)
             + 0.35 * np.sin(hour / 24 * 2 * np.pi)
             + np.array([user_eff[x] for x in u]))
    p_bad = 1 / (1 + np.exp(-logit))
    bad = rng.random(n) < p_bad
    is_evict = bad & (rng.random(n) < np.where(prio <= 1, 0.65, 0.25))
    killed = (~bad) & (rng.random(n) < 0.08)
    end_type = np.where(is_evict, 2, np.where(bad, 3, np.where(killed, 5, 4)))
    queue = (rng.exponential(30, n) * 1e6).astype(np.int64)
    run = rng.lognormal(5.0, 1.4, n)
    run = np.where(bad, run * rng.uniform(0.2, 0.9, n), run)
    start = submit + queue
    end = start + (run * 1e6).astype(np.int64)
    job = rng.integers(1_000_000, 9_000_000, n)
    idx = rng.integers(0, 50, n)
    mach = rng.integers(1, 12000, n)

    def block(t, ev, m):
        return pd.DataFrame({"time": t, "missing_info": "", "job_id": job, "task_index": idx,
                             "machine_id": m, "event_type": ev, "user": u, "sched_class": sched,
                             "priority": prio, "cpu_req": cpu, "ram_req": ram, "disk_req": disk,
                             "diff_machine": 0})
    sub = block(submit, 0, "")
    sch = block(start, 1, mach)
    fin = block(end, end_type, mach)
    for df in (sch, fin):
        df[["sched_class", "priority", "cpu_req", "ram_req", "disk_req"]] = np.nan
        df["user"] = ""
    ev = pd.concat([sub, sch, fin]).sort_values("time")[COLS]
    ev[["sched_class", "priority"]] = ev[["sched_class", "priority"]].astype("Int64")  # avoid "1.0" in CSV
    ev = ev[ev.time < days * 86400 * 1e6 + 600_000_000 + 10 ** 10]
    os.makedirs(a.out, exist_ok=True)
    bounds = np.linspace(0, len(ev), a.parts + 1).astype(int)
    for i in range(a.parts):
        p = ev.iloc[bounds[i]:bounds[i + 1]]
        p.to_csv(os.path.join(a.out, f"part-{i:05d}-of-{a.parts:05d}.csv"), header=False, index=False)
    print(f"wrote {len(ev):,} events for {n:,} tasks to {a.out}; bad rate ~{bad.mean():.1%}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--n_tasks", type=int, default=150000)
    ap.add_argument("--n_users", type=int, default=300)
    ap.add_argument("--parts", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    main(ap.parse_args())
