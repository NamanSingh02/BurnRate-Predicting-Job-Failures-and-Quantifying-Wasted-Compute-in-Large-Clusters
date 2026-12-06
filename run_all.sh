#!/usr/bin/env bash
# Full pipeline. Every run gets its own folder: runs/<YYYY-MM-DD_HHMM>_<RUN>/ (never overwritten).
#   Synthetic smoke test:  ./run_all.sh
#   Real trace:            RUN=baseline_10parts EVENTS="data/raw/real/task_events/*.csv.gz" ./run_all.sh
#   Actual CPU usage:      USAGE="data/raw/real/task_usage/*.csv.gz"  (task_usage parts covering the same hours)
#   Extra args per step:   BUILD_ARGS="..." TRAIN_ARGS="..." COST_ARGS="..."   NOTE="text for the run README"
set -e
cd "$(dirname "$0")"

# Spark 4 needs Java 17 or 21. Use Homebrew's openjdk@17 when installed, so this works from any shell.
for J in /opt/homebrew/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home \
         /usr/local/opt/openjdk@17/libexec/openjdk.jdk/Contents/Home; do
  if [ -d "$J" ]; then export JAVA_HOME="$J"; export PATH="$J/bin:$PATH"; break; fi
done
if [ -f .venv/bin/activate ] && [ -z "$VIRTUAL_ENV" ]; then source .venv/bin/activate; fi

if [ -z "$EVENTS" ]; then
  python src/generate_synthetic.py
  EVENTS="data/raw/*.csv"
  RUN="${RUN:-synthetic_smoke}"
fi
if [ -z "$RUN" ]; then
  echo "Set a run name, e.g.  RUN=baseline_10parts EVENTS=\"$EVENTS\" ./run_all.sh" >&2
  exit 1
fi
RUN_ID="$(date +%Y-%m-%d_%H%M)_${RUN}"

python src/runlog.py init --run "$RUN_ID" --name "$RUN" --events "$EVENTS"
python src/build_tasks.py --run "$RUN_ID" --events "$EVENTS" $BUILD_ARGS
if [ -n "$USAGE" ]; then python src/usage_agg.py --run "$RUN_ID" --usage "$USAGE"; fi
python src/train.py --run "$RUN_ID" $TRAIN_ARGS
python src/cost.py --run "$RUN_ID" $COST_ARGS
python src/make_figures.py --run "$RUN_ID"
python src/runlog.py finish --run "$RUN_ID" ${NOTE:+--note "$NOTE"}

echo "Done. Results: runs/$RUN_ID/   Large files: data/processed/$RUN_ID/"
echo "Streaming demo: terminal 1: python stream/stream_score.py --run $RUN_ID   terminal 2: python stream/replay.py --run $RUN_ID --events \"$EVENTS\""
