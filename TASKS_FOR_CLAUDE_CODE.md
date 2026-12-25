# Prompts for Claude Code (one laptop)

Start Claude Code in the project folder (`cd projectX`, then `claude`) and paste ONE prompt at a time.
Do them in this order. After each one, test, then commit (prompt 0 shows how).

---

## 0. Push to GitHub
```
Commit all current changes with a clear message and push to origin main. Show me git status first and tell me what will be committed. Do not commit task_log.db or nodes.json (check .gitignore).
```

## 1. Cap the request rate
```
In cluster/live_system.py the 2-hour live run at rate=18 overloaded the half-size cluster after trace window 1036 (about 24-25 req/s) and it never recovered. Add a max_rate option (default 20 req/s): when a trace window would exceed it, scale that window's arrivals down to the cap. Print when the cap is active and show it on the dashboard. Read README.md section 6 first. Keep my style: standalone functions, dicts and lists, no classes. Explain the change before editing.
```

## 2. Recover after a collapse
```
When the live cluster collapses (p95 latency far above 1 s, many 503 drops) it stays slow even after the load drops. Add load shedding / admission control in cluster/scale_live.py and cluster/live_system.py: if a pool's queue is past a limit, reject new requests early (count them as shed, not dropped) until it recovers. Also let the scaling decision react to queue length. Explain the design first, then implement, then test it with a short run at a high rate.
```

## 3. Calibrate only from healthy runs
```
cluster/live_learner.py recalibrates the scaling simulator (scale_sim.calibrate) from ALL half-size runs in task_log.db, so overloaded live runs made the simulator pessimistic (pair score drifted 0.39 -> 0.94 in learn_log.json). Change it to use only recent runs (e.g. last 60 live segments plus the original experiment runs) and skip runs where the failure rate was above 5%. Keep the fitted hiccups. Show me how many runs are used before and after.
```

## 4. Reset ADRS weights after a collapse
```
During a collapse the live ADRS weights hit their ceilings (latency 3.0, drops 100) and stay there (see adrs_live table and learn_log.json adrs_start). In cluster/adrs.py / cluster/scale_live.py, reset each agent's weights to their start values after 3 healthy live episodes in a row, and let live_learner.py start from the reset weights. Explain the rule first.
```

## 5. Rehearse the 4-laptop setup on this laptop
```
Help me run the 4-laptop design on this one laptop using cluster/nodes.single_laptop.json (copy to nodes.json): three node agents (laptop1-3) in three terminals and live_system.py cluster in a fourth. First check Docker Desktop is running and docker compose (main cluster) is stopped. Run network_check.py, then a 5-minute run at rate=12, and summarise the result. Read README.md section 7 first.
```

## 6. Demo script
```
Write a demo script (demo.ps1 for Windows PowerShell) that starts the one-laptop 4-laptop setup in separate windows: 3 node agents, then network_check.py, then live_system.py cluster rate=12, and opens http://localhost:8050 in the browser. Add a stop script. Also write a 2-minute talking-points file (DEMO.md) explaining what the audience sees on each dashboard panel.
```

## 7. Rerun best_fit and DQN live
```
Our older live dispatch numbers for best_fit and DQN used the old 1x fallback rule; scheduling.py now uses a 2x fallback. Using the main cluster (docker compose up -d), rerun dispatcher.py for best_fit and dqn_adrs_s2 with 3 repeats each on the same stretch, and give me a table (mean latency, p95, drops) with mean and spread. Do not run any training at the same time.
```

## 8. Long runs (memory)
```
cluster/live_system.py keeps every finished request in memory (rows list, feed dispatch_log) and scans them every second, which is fine for 1-2 hours only. Change it so only the last few minutes are kept in memory for the dashboard and live ADRS, while totals are kept as running counters. Rows are already saved to task_log.db per segment. Test that a run still shows the same numbers.
```

## 9. Clean-up and one config file
```
Clean up the project: (1) list the old *_last.zip and *candidate*.zip files and delete them after I confirm; (2) move the settings that are constants scattered across scripts (rates, segment length, learn interval, ADRS goals, ports) into one config.json read by the scripts, without changing behaviour. Show me the list of settings before moving them.
```

## 10. A dispatch agent that keeps learning live
```
Today only the scaling agent is retrained live; DQN fine-tuning on the scaling cluster failed (its Q-values were ~30x off the returns of the new environment, see README section 4, M11). Try a dispatch agent that can learn there: (a) DQN with reward normalisation / smaller reward scale, or (b) PPO for dispatch on cluster/joint_env.py. Explain the plan first, then train in the simulator, compare against best_fit and dqn_adrs_s2 with train_joint.py's pair_score, and only then plug it into live_learner.py.
```

## 11. Joint training with 3 seeds
```
Run joint training with 3 seeds (python train_joint.py 3 seed=1, seed=2, seed=3; each about 35 minutes; one at a time, nothing else running), then python train_joint.py eval, and summarise: does training together beat training alone and the best rules on the unseen live test stretch? Update README.md section 4 with the result.
```

## 12. Baselines (only if reviewers ask)
```
Add two dispatch baselines on the same environment as DQN (cluster/rl_env.py): PPO dispatch and tabular Q-learning (bin the loads; Q-table in a dict). Same reward, shield, validation and best-snapshot rule as train_dqn.py, 3 seeds each, then compare with compare_adrs.py.
```

---

# Done when (Claude Code: check these before committing, show the numbers, say PASS or FAIL)

| # | Task | Done when |
|---|---|---|
| 0 | Push | `git status` says "nothing to commit, working tree clean"; the newest commit shows on GitHub |
| 1 | Rate cap | a 5-min run `python live_system.py rate=18` shows the cap message and keeps mean latency under 0.5 s with under 1% failed (before: 4.8 s, 18% failed) |
| 2 | Recovery | in a run that briefly goes above capacity, p95 latency returns under 1 s within 60 s after the load drops; shed requests are counted separately from drops |
| 3 | Healthy calibration | the learner prints how many runs it used (fewer than before); a learning cycle's "score before" on the same agents stays near 0.39-0.45 instead of drifting up |
| 4 | ADRS reset | after a collapse and 3 healthy live episodes, the dashboard's ADRS weights are back at their start values (latency 1.0, drops 20) |
| 5 | 4-laptop rehearsal | `network_check.py` prints "All good"; the dashboard Laptops panel shows laptop1-3 with logs under 15 s old; 5-min run at rate=12 has 0% failed |
| 6 | Demo script | running demo.ps1 on a fresh terminal opens everything and the dashboard works; the stop script stops all of it |
| 7 | Live reruns | a table with 3 repeats each for best_fit and dqn_adrs_s2: mean, p95, drops, and the spread between repeats |
| 8 | Long runs | memory use of live_system.py stays flat over a 20-min run (check in Task Manager); totals match task_log.db |
| 9 | Clean-up | every script still runs (`python dashboard.py test`, `python network_check.py`, a 2-min live run); old model files removed only after I confirmed |
| 10 | Live-learning dispatcher | in the simulator its pair score beats dqn_adrs_s2 + the same scaler by at least 1% on validation AND on the unseen live test stretch; otherwise report FAIL and do not plug it in |
| 11 | 3-seed joint training | `train_joint.py eval` table with all 3 seeds, the mean and spread; a clear yes/no on "beats the best rule on the unseen stretch" |
| 12 | Baselines | PPO and Q-learning rows in the compare_adrs.py table, 3 seeds each |

Rule for every task: no change counts as done if an earlier check now fails.
