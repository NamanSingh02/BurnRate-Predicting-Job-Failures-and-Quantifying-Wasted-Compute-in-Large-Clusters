# Presentation outline (about 10 minutes, 10 slides; scale to the time you are given)

Dark background, one idea per slide, figure first and text second. Figures are in figures/.

1. Title. BurnRate, team name, members. One line: "Predict failing cluster tasks before they burn compute."
2. Problem. Failed and evicted tasks waste compute that is already paid for. Put ONE real number from your data here (figure 06: share of compute wasted).
3. Data. Google cluster trace: which version, how many parts, how many events and tasks, time span. Why it is big data (volume, why Spark).
4. Pipeline diagram. Raw events -> Spark build_tasks -> features -> Spark ML -> cost model -> streaming scorer. Mark each box with the tool.
5. Labels and features. Label definition (FAIL or EVICT vs FINISH, KILL and LOST dropped and why). Submit-time features only. Say "no leakage" and show the leave-one-out user rate in one sentence.
6. Exploratory insight. figure 01 (failure by priority and scheduling class). Say what surprised you.
7. Models. figure 03 (baseline vs LR vs GBT, time-split test) and figure 04 (feature importance). Be honest about AUC-PR vs the base rate.
8. From score to dollars. figure 05 (net savings by threshold). State the assumptions on the slide: cores per unit, price, recovery, overhead.
9. Live demo. Terminal 1 stream_score, terminal 2 replay. Show flagged counts per batch. Have the recorded video as fallback.
10. Limits and next steps. Final-attempt-only waste, assumptions, one trace, no online learning. Then thanks and questions.

## Demo script (90 seconds)
1. Show the two terminals already open and the model loaded.
2. Start replay. Say: "Each file is a minute of job submissions."
3. Point to a batch: tasks scored, number flagged, top-5 risky tasks with their user and priority.
4. Say what an operator would do with a flag: delay, move to a safer machine, or lower priority.

## Likely questions (prepare answers)
- Why a time split? Random split leaks future behavior of the same users and jobs.
- Why is precision low at the best threshold? The cost model prefers recall because a missed failure is expensive; show the precision and recall at that threshold.
- Is the dollar number real? No, it is a scenario from stated assumptions; show the sensitivity table.
- Why not deep learning? Tabular features, a week, and interpretability; GBT is the standard strong baseline.
- Why Spark? The full trace is hundreds of millions of events; show your row counts and the runtime.
- What about the KILL events? Dropped on purpose, explain.
- What did AI help with? State AI usage explicitly (your document preference): code scaffolding and drafting, with the team checking and running everything.
