"""Run bookkeeping. Every pipeline run gets its own folder, nothing is overwritten.

  python src/runlog.py init   --run <id> --name <name> --events "<glob>"   # before the pipeline
  python src/runlog.py finish --run <id>                                   # after it

init   -> runs/<id>/config.json (events, file list, git commit, versions)
finish -> runs/<id>/README.md and one row in runs/index.csv (upserted by run id)
"""
import argparse, datetime, json, os, platform, subprocess, sys
import pandas as pd
from common import RUNS_DIR, expand_files, run_paths, write_json

INDEX = os.path.join(RUNS_DIR, "index.csv")
MODEL_KEYS = ["baseline_user_rate", "baseline_priority", "logistic_regression", "gbt", "gbt_calibrated"]
CODE_PATHS = ["src", "stream", "scripts", "run_all.sh"]


def git(*args):
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return None


def init(a):
    p = run_paths(a.run)
    if os.path.exists(p["config"]):
        raise SystemExit(f"{p['dir']} already exists. Runs are never overwritten; pick a new name.")
    os.makedirs(p["figures"], exist_ok=True)
    files = expand_files(a.events)
    changed = git("status", "--porcelain", "--", *CODE_PATHS)
    try:
        import pyspark
        spark_version = pyspark.__version__
    except ImportError:
        spark_version = None
    cfg = {"run": a.run, "name": a.name,
           "created": datetime.datetime.now().isoformat(timespec="seconds"),
           "command": f'RUN={a.name} EVENTS="{a.events}" ./run_all.sh',
           "events": a.events, "n_files": len(files), "files": files,
           "git_commit": git("rev-parse", "HEAD"),
           # True means the code differed from the commit when the run was made.
           "git_dirty": bool(changed), "git_changed_files": changed.splitlines() if changed else [],
           "python": sys.version.split()[0], "pyspark": spark_version, "platform": platform.platform(),
           "java_home": os.environ.get("JAVA_HOME"), "steps": {}}
    write_json(cfg, p["config"])
    if changed:
        # Exact code used, relative to git_commit, so a run made from uncommitted code is reproducible.
        diff = git("diff", "HEAD", "--", *CODE_PATHS) or ""
        untracked = (git("ls-files", "--others", "--exclude-standard", "--", *CODE_PATHS) or "").split()
        for f in untracked:
            diff += f"\n\n# ===== untracked file: {f} =====\n" + open(f, errors="replace").read()
        open(os.path.join(p["dir"], "code.diff"), "w").write(diff + "\n")
    print(f"run folder: {p['dir']}   (large files: {p['proc']})")


def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def finish(a):
    p = run_paths(a.run)
    cfg, ds, m, cs = load(p["config"]), load(p["data_summary"]), load(p["metrics"]), load(p["cost_summary"])

    row = {"run": a.run, "name": cfg.get("name"), "date": cfg.get("created"),
           "git_commit": (cfg.get("git_commit") or "")[:8], "git_dirty": cfg.get("git_dirty"),
           "n_files": cfg.get("n_files"), "label_definition": ds.get("label_definition", "EVICT/FAIL"),
           "excluded_crashloop": m.get("excluded_crashloop", False),
           "n_tasks": ds.get("tasks"), "label_rate": ds.get("label_rate")}
    for k in MODEL_KEYS:
        if k in m:
            row[f"{k}_auc_roc"] = m[k].get("auc_roc")
            row[f"{k}_auc_pr"] = m[k].get("auc_pr")
    row["best_threshold"] = cs.get("best_threshold")
    row["savings_share"] = cs.get("net_savings_share_of_waste")
    row["threshold_chosen_on"] = cs.get("threshold_chosen_on", "test")
    row["cpu_source"] = cs.get("cpu_source", "requested")
    main = cs.get("by_model", {}).get(cs.get("model"), {})
    row["savings_share_test_tuned"] = main.get("test_tuned", {}).get("net_savings_share_of_waste")

    idx = pd.read_csv(INDEX) if os.path.exists(INDEX) else pd.DataFrame()
    if len(idx):
        idx = idx[idx.run != a.run]
    idx = pd.concat([idx, pd.DataFrame([row])], ignore_index=True).sort_values("run")
    idx.to_csv(INDEX, index=False)

    lines = [f"# Run {a.run}", "",
             f"- Name: `{cfg.get('name')}`", f"- Created: {cfg.get('created')}",
             f"- Command: `{cfg.get('command')}`",
             f"- Code: commit `{(cfg.get('git_commit') or 'unknown')[:8]}`"
             + (" **with uncommitted changes** (see config.json)" if cfg.get("git_dirty") else ""),
             f"- Input: {cfg.get('n_files')} file(s) matching `{cfg.get('events')}`", ""]
    if a.note:
        lines += [a.note, ""]
    if ds:
        ev = ds.get("events_total")
        lines += ["## Data", ""] + ([f"- Events read: {ev:,}, window {ds.get('window_hours', 0):.1f} hours"] if ev else []) + [
                  f"- Counted as bad: {ds.get('label_definition', 'EVICT/FAIL')}",
                  f"- Tasks: {ds.get('tasks', 0):,}, label rate {ds.get('label_rate', 0):.2%}",
                  f"- Label counts: {ds.get('label_counts')}", ""]
    if m:
        lines += ["## Models (test set)", "", "| model | AUC-ROC | AUC-PR |", "|---|---|---|"]
        lines += [f"| {k} | {fmt(m[k].get('auc_roc'))} | {fmt(m[k].get('auc_pr'))} |" for k in MODEL_KEYS if k in m]
        lines += ["", f"Train {m.get('n_train', 0):,} tasks, test {m.get('n_test', 0):,} tasks.", ""]
    if cs:
        lines += ["## Cost", "",
                  f"- Model {cs.get('model', 'gbt')}, threshold {cs.get('best_threshold')} chosen on "
                  f"{cs.get('threshold_chosen_on', 'test')}, net savings {cs.get('net_savings_share_of_waste', 0):.1%} of test waste"
                  + (" (threshold at the edge of the search range)" if cs.get("threshold_at_edge") else ""),
                  f"- Precision {fmt(cs.get('precision_at_best'))}, recall {fmt(cs.get('recall_at_best'))}",
                  f"- Assumptions: {cs.get('assumptions')}", ""]
    files = sorted(f for f in os.listdir(p["dir"]) if f != "README.md")
    lines += ["## Files", "", *[f"- `{f}`" for f in files],
              f"- Large intermediates (not in git): `{p['proc']}/`", ""]
    open(os.path.join(p["dir"], "README.md"), "w").write("\n".join(lines))
    print(f"finished {a.run}; index has {len(idx)} run(s)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["init", "finish"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", default=None)
    ap.add_argument("--events", default=None)
    ap.add_argument("--note", default=None, help="free text added to the run README")
    a = ap.parse_args()
    init(a) if a.action == "init" else finish(a)
