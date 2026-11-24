#!/usr/bin/env bash
# Full pipeline.
#   Synthetic smoke test:  ./run_all.sh
#   Real trace:            EVENTS="data/raw/real/task_events/*.csv.gz" ./run_all.sh
set -e
if [ -z "$EVENTS" ]; then
  python src/generate_synthetic.py
  EVENTS="data/raw/*.csv"
fi
python src/build_tasks.py --events "$EVENTS"
python src/train.py
python src/cost.py
python src/make_figures.py
echo "Done. See results/ and figures/."
echo "Streaming demo: terminal 1: python stream/stream_score.py   terminal 2: python stream/replay.py --events \"$EVENTS\""
