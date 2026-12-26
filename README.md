# G064 – Multi-agent DRL + ADRS for dynamic task scheduling in a heterogeneous cloud

A working, live software system built from our paper *Adaptive-Reward Deep Reinforcement Learning for Task
Scheduling in Heterogeneous Cloud* (ADRS). A small heterogeneous cloud runs on a laptop in Docker. Requests
generated from the **Azure Public Dataset V2** arrive in real time, and **two learning agents** handle them:

| Agent | Algorithm | Decides | How often |
|---|---|---|---|
| Dispatch agent | **DQN** + safety shield | which server pool gets each request | every request |
| Scaling agent | **PPO** + Auto-SARIMA forecast | how many replicas each pool runs (1 or 2) | every 5 s |

Both agents learn with **ADRS** (paper Eq. 9–11): after every episode each objective is checked against its
goal, and the reward weights of missed goals go up. Every finished request is logged, and the system retrains
from those logs (continual learning). A live web dashboard shows everything as it happens.

*Status: 23 December 2026. Numbers below are from runs on one team laptop. Next: first run on 4 real laptops (§7).*

---

## 1. Architecture

```
Azure V2 trace (4 days, 5-min CPU load per VM category)
        │  workload.py: Poisson arrivals, load stretch (gain 5), 1 trace window = 2 s
        ▼
  ┌─────────────── live_system.py / scale_live.py ───────────────┐
  │  Agent 1  DQN dispatch ──► pool ──► least-connections replica │
  │  Agent 2  PPO scaling (every 5 s, uses Auto-SARIMA forecast)  │
  │  live ADRS (15-s episodes) · dashboard (http://localhost:8050)│
  └───────────────┬──────────────────────────────────┬───────────┘
                  ▼                                  ▼
   Docker cluster (FastAPI workers, real CPU/disk work)   task_log.db (SQLite)
   cpu · gpu · storage · io  (+ a second replica each)    every task, scaling event, ADRS weight
                                                         │
                     calibrated simulators ◄─────────────┘
                     (simulator.py, scale_sim.py)
                                │
                     training: DQN / PPO / joint, each with ADRS
                     background learner (live_learner.py) ─► new model files ─► swapped in live
```

## 2. Repository layout

| Path | What it is |
|---|---|
| `azure_v2_fetch.py` | Streams Azure V2 files one at a time (download → summarise → delete), resumable |
| `azure_v2/azure_v2_load_5min.csv` | The summarised trace: 1,160 five-minute windows (≈4 days) |
| `cluster/worker/` | The worker server (FastAPI) and its Dockerfile |
| `cluster/docker-compose.yml` | Main cluster: cpu 2 CPU, gpu 4, storage 1, io 1 (+ replicas, profile `replicas`) |
| `cluster/docker-compose.scaling.yml` | Half-size cluster for scaling experiments (`g064-scaling`, ports 9001–9014) |
| `cluster/workload.py` | Trace → request stream |
| `cluster/scheduling.py` | Rule policies (round robin, least connections, random, best_fit), DQN policy, shield, metrics |
| `cluster/dispatcher.py`, `stress_live.py`, `test_cluster.py` | Live dispatch runs, CPU-hog stress test, smoke test |
| `cluster/simulator.py` | Discrete-event simulator of the main cluster, calibrated from `task_log.db` |
| `cluster/rl_env.py`, `train_dqn.py` | DQN dispatch environment and training (`adrs` / `fixed` / `fixed2` modes, seeds) |
| `cluster/config.json`, `config.py` | **Settings in one place**: rates, ports, segment length, learning interval, ADRS goals, overload guard. Same file on every laptop |
| `cluster/adrs.py` | **ADRS** exactly as in the paper, shared by both agents |
| `cluster/compare_adrs.py` | ADRS vs fixed-weight comparison over seeds |
| `cluster/learn_loop.py` | Continual learning for the dispatcher (recalibrate → fine-tune → promotion gate) |
| `cluster/forecast.py` | Auto-SARIMA walk-forward forecast → `forecast.csv` |
| `cluster/scaling.py`, `scale_live.py` | Scalers (fixed, threshold/HPA, forecast, all_on, RL) and live scaling runs |
| `cluster/scale_sim.py`, `scaler_env.py`, `train_scaler.py` | Scaling simulator, PPO environment, PPO training with ADRS |
| `cluster/joint_env.py`, `train_joint.py`, `fast_policy.py` | Multi-agent (joint) training; agents as fast numpy copies |
| `cluster/train_ppo_dispatch.py` | PPO dispatch agent for the scaling cluster (warm start from the DQN), its verdict, and the live learner's short dispatch phase |
| `cluster/dashboard.py` | Live dashboard (built-in `http.server`, no extra installs) |
| `cluster/live_system.py`, `live_learner.py` | Nonstop live system with background learning and hot-swap |
| `cluster/nodes.example.json`, `node_agent.py`, `network_check.py` | The 4-laptop cluster: config template, server-laptop agent, pre-demo check (§7) |
| `cluster/*.zip`, `cluster/models/` | Trained agents (Stable-Baselines3) |

## 3. Setup and running

```bash
pip install -r requirements.txt          # Python 3.11, Docker Desktop (WSL2) on Windows
cd cluster
docker compose up -d                     # main cluster
python test_cluster.py                   # smoke test
```

| Goal | Command |
|---|---|
| Live dispatch comparison | `python dispatcher.py` |
| One live scaling demo with dashboard | `docker compose stop` then `python scale_live.py demo dqn_adrs_s2 rl_joint` |
| Nonstop live system + learning | `docker compose stop` then `python live_system.py rate=12` (see §6 on the rate) |
| Demo: the 4-laptop setup on one laptop | `powershell -ExecutionPolicy Bypass -File demo.ps1` (stop: `stop_demo.ps1`), see `DEMO.md` |
| Dashboard with made-up data | `python dashboard.py test` |
| On the 4-laptop cluster | see §7.3: `python node_agent.py laptopN` on laptops 1–3, then `python live_system.py cluster rate=12` on laptop 4 |
| Train DQN with / without ADRS | `python train_dqn.py adrs 2`, `python train_dqn.py fixed 2`, then `python compare_adrs.py` |
| Train PPO scaler with ADRS | `python train_scaler.py adrs` |
| Joint (multi-agent) training | `python train_joint.py 3` (options `dispatch=scratch`, `dispatch=curriculum`, `seed=N`) |
| Train / judge the PPO dispatcher | `python train_ppo_dispatch.py warm seed=4` (25 min, writes `ppo_dispatch_s4.zip`), `python train_ppo_dispatch.py verdict ppo_dispatch.zip ppo_dispatch_s4.zip` |
| Live with the PPO dispatcher (both agents learn) | `docker compose stop` then `python live_system.py ppo_dispatch rl_joint rate=12` |

`task_log.db` (all experiment records) and the raw Azure files are not in the repository (size). The simulators
need a `task_log.db` with live runs: run `dispatcher.py` and `scale_live.py` once to create one, then `scale_sim.py` to
write `scale_calibration.json` (also not in the repository) before training a scaler or the pair.

---

## 4. What was done (milestones)

**M1 – Data.** Azure V2 streamed without storing it (files 1–26 of 195 + the VM table) into 1,160 complete
5-minute windows (≈4 days). Bitbrains, GWA DAS-2 and Grid'5000 set aside.

**M2 – Live cluster.** Docker Desktop on Windows (fixed: WSL feature, hypervisor launch type, reinstall).
Four heterogeneous FastAPI workers doing real CPU / disk work, with slots and queue limits (503 when full).
Speed test: each job type has a clearly best server (e.g. ML 8× faster on gpu than on cpu).

**M3 – Dispatch and logging.** Live dispatcher; every task logged to SQLite with the cluster state it saw.
Live, 10 req/s, windows 0–59 (mean latency, s): Round Robin 0.691 · Least Connections 0.556 · Random 2.775 ·
best_fit 0.141.

**M4 – Calibrated simulator.** Processor sharing, shared disk, host CPU limit and interference fitted to the
live runs, plus laptop "slowdown" events. Needed so agents can train for hours instead of minutes.

**M5 – DQN dispatch agent.** Four versions: v1 burst when the model loaded (fixed with a warm-up), v2 reward
hacking (drops too cheap → penalty 20), v3 fixation on a full server (fixed with a safety shield, best-snapshot
validation, reward scaling). **v4 live: 0.209 s, 0 drops** (best_fit 0.141).

**M6 – Robustness and continual learning.** Stress test with CPU hogs: DQN 0.203 vs best_fit 0.229 vs LC 1.645.
Cluster change (cpu server cut to a quarter): best_fit 0.214, old DQN 0.376, **DQN retrained from the new task
records 0.173** – the learning agent adapts, the hand-written rule cannot.

**M7 – Forecasting and auto-scaling.** Auto-SARIMA (ARIMA(2,1,0), Fourier K=4, period 288) beats naive at every
horizon (t+0: 0.0101 vs 0.0134). Scalers: threshold/HPA formula with stabilisation, forecast-based, all_on, PPO.
Problems found and fixed: flapping, a **metastable collapse** (best_fit spilling to wrong pools – fixed with a
2× fallback), connection errors (session pools), a half-size cluster so replicas actually add capacity.
Live, repeat=3: threshold 0.187 (608 CPU-s) · all_on 0.189 (944) · PPO 0.186 (934); threshold tipped 1 of 6 runs.

**M8 – Findings doc** of all experiments.

**M9 – ADRS for the dispatch agent** (`adrs.py`, paper Eq. 9–11; objectives p95 ≤ 1 s, drops ≤ 0.5 %,
overload ≤ 25 %). 3 seeds per method, 24 day-4 tests each:

| Method | normal 10/s | slowdown 10/s | normal 14/s | slowdown 14/s |
|---|---|---|---|---|
| best_fit | 0.205 | 0.680 | 0.222 | 1.705 |
| DQN fixed weights | 0.187 | 0.727 | 0.193 | 1.781 |
| DQN fixed, latency weight 2 | 0.161 | **0.653** | 0.174 | **1.699** |
| **DQN + ADRS** | **0.155** | 0.711 | **0.171** | 1.720 |

ADRS beat the starting fixed weights in 58 of 72 tests and tied a hand-tuned weight (37 of 72): ADRS settled on
a latency weight of ≈2.0 by itself in all three seeds, i.e. it **replaces manual tuning**. Seed spread
(0.607–0.764) was larger than the method gap, so 3 seeds are needed for any claim. Best dispatcher: `dqn_adrs_s2`.

**M10 – ADRS for the scaling agent** with the same module (objectives p95, drops, CPU-s per task ≤ 0.40).
Trained only on busy load, every scaler learned "all replicas on" (cost 0.250 = all_on).

**M11 – Multi-agent (joint) training.** The agents take turns learning while the other acts, with a 1 % gate.
- The **scaling agent learned to save CPU** with the real DQN as partner: validation 0.444 → 0.398, CPU
  0.526 → 0.418 CPU-s/task.
- The **dispatch agent could not be trained inside the joint environment** (6 runs). Causes found: SB3's DQN
  acts at random before `learning_starts` (fixed with a replay-buffer pre-fill); its Q-values were ≈30× off the
  returns of the new environment (−0.09 vs −2.86), so fine-tuning scrambled its decisions; training from
  scratch and a curriculum (short episodes, rising rates) also failed.
- On the unseen live test stretch no learned pair beat the best rule yet (18 req/s: 0.500 vs best_fit+all_on
  0.416; 10 req/s: 0.444 vs best_fit+threshold 0.409).

**M12 – Live dashboard + live ADRS.** Pools and replicas, request rate vs forecast, p95 vs goal, both agents'
decisions, and live ADRS (15-s episodes) for both agents, saved in table `adrs_live`.

**M13 – Nonstop live system with continual learning.** Serves the trace on a loop until Ctrl+C, saves a run
every 60 s, starts a low-priority background learner every 5 min (recalibrate → ADRS from the live weights →
short training → gate) and swaps improved agents in without stopping.
First 2-hour run (23 Dec, `rate=18`): 114 segments, 118,894 requests, 21 learning cycles, 5 new scaler
versions accepted and swapped in live. See §6 for what went wrong.

**M14 – Ready for 4 laptops** (mentor's request): node agents on the server laptops (Docker or plain Python),
remote start/stop for the scaling agent, node logs collected on laptop 4, a network check, and a Laptops panel
on the dashboard. Tested on one machine with 3 simulated laptops (§7.2); first real run pending.

**M15 – A dispatch agent that can learn on the scaling cluster (26 Dec).** PPO instead of DQN, `train_ppo_dispatch.py`:
copy the decisions of `dqn_adrs_s2` (99.1 % the same), let only the value network learn first, then PPO with small
steps (25 min, 5.4 M decisions), normalised rewards, ADRS, and the overload guard ON as in live. Attempt 1 of at most 2
passed. Pair score with `ppo_joint` (lower is better), guard on, seeds never used to choose a snapshot:

| Test | dqn_adrs_s2 | **ppo_dispatch** | best_fit + threshold |
|---|---|---|---|
| validation (900–915), 90 runs | 0.427 | **0.405** (−5.3 %) | 0.518 |
| unseen live stretch, 18 req/s, 30 runs | 0.421 | **0.385** | 0.535 |
| unseen live stretch, 10 req/s, 30 runs | 0.429 | **0.423** | 0.425 |
| live stretch, both rates | 0.425 | **0.404** (−4.9 %) | 0.480 |

- Guard off, the gain is smaller (validation 3.1 %, live stretch 1.9 %), and at 10 req/s best_fit + threshold is
  still the best (0.410 against 0.427).
- **Live it is a tie.** 3 alternating 5-min runs each at `rate=18`, same 5,876 requests per run (mean ± standard deviation):

  | Dispatcher | mean latency (s) | p95 (s) | shed | the 3 means |
  |---|---|---|---|---|
  | dqn_adrs_s2 | 0.256 ± 0.103 | 0.96 ± 0.90 | 40 ± 43 | 0.374 / 0.196 / 0.196 |
  | ppo_dispatch | 0.283 ± 0.118 | 1.24 ± 0.99 | 39 ± 42 | 0.406 / 0.272 / 0.171 |

  Stalls of the laptop decide these numbers (the first run of each agent was its worst), far more than the agent does.
  7 of PPO's 17,628 requests failed (connection errors, all in its first run), none of the DQN's.
- The live learner now also trains a PPO dispatcher (short phase, guard on, same 1 % gate). One cycle by hand took 3.7 min:
  the scaler was accepted, the dispatcher learned without breaking (0.350 throughout) and was rejected as not 1 % better.
- `dqn_adrs_s2` stays the default. Three training seeds: M16.

**M16 – The PPO dispatcher with 3 training seeds (26 Dec): PASS.** Task 11, changed: `ppo_dispatch` instead of the joint DQN.
Same recipe and 25 min per seed, one at a time (`train_ppo_dispatch.py warm seed=N`); seed 1 is the M15 agent. All pairs with
`ppo_joint`, guard on, on seeds never used to choose a snapshot. The rule was fixed before training: the mean at least 1 %
better than `dqn_adrs_s2` on both tests, and every seed better.

| Pair score (lower is better) | validation | live stretch, 18 + 10 req/s | 18 req/s | 10 req/s |
|---|---|---|---|---|
| best_fit + threshold | 0.518 | 0.480 | 0.535 | 0.425 |
| dqn_adrs_s2 | 0.427 | 0.425 | 0.421 | 0.429 |
| ppo_dispatch (seed 1) | 0.405 (−5.3 %) | 0.404 (−4.9 %) | 0.385 | 0.423 |
| ppo_dispatch_s2 | 0.405 (−5.3 %) | 0.405 (−4.7 %) | 0.386 | 0.424 |
| ppo_dispatch_s3 | 0.401 (−6.2 %) | 0.408 (−4.0 %) | 0.395 | 0.420 |
| **PPO, mean ± standard deviation** | **0.403 ± 0.002 (−5.6 %)** | **0.406 ± 0.002 (−4.5 %)** | 0.389 ± 0.006 | 0.422 ± 0.002 |

- The gap to the DQN is about ten times the spread between seeds. All seeds start from a copy of the same DQN, so this spread
  says how repeatable the fine-tuning is, not how much agents trained from zero would differ.
- Guard off: 3.4 % and 2.5 % better than the DQN, every seed better. On the live stretch the PPO mean is then only level with
  best_fit + threshold (0.408 against 0.413, within the noise), and at 10 req/s the rule is better (0.410 against 0.426).
- These are simulator results. Live, seed 1 tied with the DQN (M15, M17); seeds 2 and 3 have not run live.

**M17 – Longer live comparison: still a tie (26 Dec).** `ppo_dispatch` (seed 1) against `dqn_adrs_s2`, both with `rl_joint`,
`rate=18`, learning off. After a warm-up that is not counted, the agents took turns: 4 runs each of 9 trace segments (488 s),
the same 9,323 requests in every run. Rule fixed before the runs: the difference is clear only if the gap between the two mean
latencies is larger than the run-to-run spread (standard deviation) of both agents.

| Pair | Dispatcher | mean (s) | p95 (s) | failed | shed |
|---|---|---|---|---|---|
| 1 | dqn_adrs_s2 | 0.168 | 0.391 | 0 | 15 |
| 1 | ppo_dispatch | 0.160 | 0.361 | 0 | 0 |
| 2 | dqn_adrs_s2 | 0.237 | 0.471 | 0 | 63 |
| 2 | ppo_dispatch | 0.195 | 0.437 | 0 | 20 |
| 3 | dqn_adrs_s2 | 0.200 | 0.435 | 0 | 20 |
| 3 | ppo_dispatch | 0.174 | 0.385 | 0 | 24 |
| 4 | dqn_adrs_s2 | 0.169 | 0.395 | 0 | 7 |
| 4 | ppo_dispatch | 0.187 | 0.438 | 0 | 6 |
| **mean ± sd** | **dqn_adrs_s2** | **0.194 ± 0.033** | 0.423 ± 0.038 | 0 | 26 ± 25 |
| **mean ± sd** | **ppo_dispatch** | **0.179 ± 0.015** | 0.405 ± 0.039 | 0 | 13 ± 11 |

- **Not clear, so a tie:** PPO was 0.015 s (about 8 %) faster on average, but the DQN's own runs vary by 0.033 s. PPO was faster in
  3 of the 4 pairs. `dqn_adrs_s2` stays the default. With this much noise it would take roughly 50 runs per agent to confirm a
  gap this small.
- The runs were made in two sessions: the laptop ran low on memory during PPO's third run, which was stopped after about 4 min,
  left out, and repeated in full after a second warm-up (its saved part: 2,314 requests, mean 0.166 s, 0 failed, 4 shed; a
  collapse and recovery showed in the log). The agents always took turns in the order DQN, PPO.

## 5. Main lessons

1. Job-type awareness is worth ~3× latency; the hand-written best_fit is a strong baseline on a fixed cluster.
2. A learning dispatcher wins when the cluster changes (M6) and with ADRS under normal load (M9).
3. ADRS's real value here is **automatic reward tuning**, not extra performance over a well-tuned weight.
4. Near capacity the cluster has a **cliff**: small mistakes cause a collapse that does not recover by itself.
5. DQN fine-tuning across environments is fragile (value scale); PPO (actor-critic, clipped) is far more robust,
   also for dispatch: starting from a copy of the DQN it improved where DQN fine-tuning broke the agent (M15).
6. Always check results on stretches never used for training or snapshot selection; validation scores flatter.

## 6. Pending work

**Mentor's request – run on 4 laptops (3 servers + 1 for logs):** see §7 for the plan.
- [x] Roles confirmed (§7.1): agents + logs on laptop 4, pools split by server type, Docker optional
- [x] `nodes.json`, `node_agent.py`, network check, remote start/stop, node logs on laptop 4, Laptops panel (§7.2)
- [x] Rehearsal of the 4-laptop setup on one laptop in Docker mode (`nodes.single_laptop.json`, 25 Dec): network check
      all good, 5 min at `rate=12`: 4,562 requests, mean 0.176 s, p95 0.357 s, 0 failed, 15 shed, node logs at most 6.8 s old.
      A first try froze for 54 s because Windows went to sleep; `awake.py` now keeps every laptop on during a run
- [ ] In cluster mode the background learner still trains on the half-size simulator's speeds: do not keep the scalers it
      produces there until the simulator is recalibrated for the real cluster
- [ ] **First run on the 4 real laptops** (setup in §7.3)
- [ ] Recalibrate the simulators from real-cluster runs and retrain the agents for it (network delay and real
      laptop speeds change every number; the agents were trained for the one-laptop cluster)
- [ ] Decide the request rate for the real cluster (its capacity is higher than one laptop's)

**Fix first (found in the 2-hour live run):**
- [x] *(fixed 25 Dec: `max_rate=20` cap in `live_system.py` + an overload guard in `scheduling.admission`; the cap
      alone still collapsed, 5.25 s and 15.5 % failed; with the guard 0.216 s, 0 failed, 0.3 % shed over 5 min)*
      **Load is too high for the full trace.** At `rate=18` the windows after 1036 reach ≈24–25 req/s, above the
      half-size cluster's capacity; it tipped and never recovered (mean 4.8 s, 18 % failed; the first two
      segments, the tested stretch, ran at 0.12–0.14 s). Run with `rate=12`, or cap the arrival rate in
      `live_system.py`. The background learner was **not** the cause (5.15 s with it vs 5.20 s without).
- [x] **The 12:17 run of 25 Dec (`live-1798181247`: 60 req/s from t = 10 s for 30 s, 1,057 drops, only 37 shed).** Shedding
      did not fail, it was **switched off on purpose**: this was the forced collapse that tested the ADRS reset, and the
      test wrapper bypassed `scheduling.admission` for about the first 55 s of the process. In the log all drops arrived at
      t = 15.6–40.6 s and the first shed request at 40.9 s; before that, 1,482 requests went to pools already past the shed
      limit, which the guard never allows. The same burst with the guard on: **0 failed, 158 shed**, mean 0.383 s.
      Do not use this run as a result (the calibration leaves out its overloaded segments)
- [x] **Live scaler back to `rl_joint`** (`ppo_joint.zip`): on the healthy calibration its pair score is 0.370 against 0.406 for
      `ppo_v6` (fresh seeds: 0.418 against 0.442); v1–v6 were trained while the calibration was drifting. Live, 5 min at
      `rate=18`: 0.161 s, 0 of 5,885 failed, 4 shed. `live_models.json`, `learn_log.json`, `models/live/` and
      `scale_calibration.json` are now local to each laptop (not in git); without them a run starts with `dqn_adrs_s2` + `rl_joint`
- [x] *(fixed 25 Dec: `scale_sim.healthy_runs` uses the experiment runs + newest 60 live segments, minus runs with
      over 5 % not served; and a speed measured on fewer than 20 tasks is estimated instead, because one stalled task
      could decide it. Same agents, history replayed: 0.36–0.37 throughout, old rule 0.39 → 0.64)*
      **Calibration drift.** The learner recalibrates from all runs, so overloaded live runs made the simulator
      pessimistic (pair score 0.39 → 0.94). Use only recent, healthy runs (or weight them), and refit hiccups
      occasionally.
- [x] *(fixed 25 Dec: guard, load shedding and a queue-aware scaler; after 25 s at 90 req/s p95 is back under 1 s
      11 s after the load drops, 0 failed, 711 shed; after 120 s at 90 req/s 13 s, 0 failed, 3,417 shed. Still open: the disk stalls the storage/io workers for 2–3 s about
      every 30 s, so p95 (10 s) briefly passes 1 s even at normal load)*
      **No recovery from collapse.** Add load shedding / admission control, or let the scaler react to queue
      length, so the cluster comes back after a burst.
- [x] *(fixed 25 Dec: `adrs.recover` puts an agent's weights back to their start values after a collapse followed by
      3 healthy live episodes in a row; the learner uses the start values while a collapse is not over)*
      ADRS weights saturate at their ceilings (3.0 / 100) during collapse; consider resetting them after recovery.

**Agents:**
- [x] A dispatch agent that can learn on the scaling cluster, so both agents learn live: `ppo_dispatch`, M15 (26 Dec). About 5 %
      better in the simulator, a tie live
- [x] `ppo_dispatch` with 3 training seeds: 5.6 % / 4.5 % better in the simulator, every seed better (M16)
- [x] Longer live comparison of `ppo_dispatch` and `dqn_adrs_s2`: 4 runs of 8 min each, a tie (M17)
- [ ] A long live run of `ppo_dispatch` with the learner on, before it becomes the default
- [x] *(fixed 26 Dec: `live_learner.save_new` numbers each kind of file after its highest existing one and refuses to overwrite)*
      Changing the agents restarted the version count at 0, so the learner overwrote an older `models/live/ppo_v1.zip`
- [ ] Joint training (both agents in turn) with 3 seeds; M16 trained only the dispatcher, with the scaler frozen
- [x] Rerun best_fit and DQN live with the current 2× fallback (older live numbers used the 1× rule). 25 Dec, main cluster,
      10 req/s, windows 0–59, 1,441 requests per run, 3 alternating runs each (mean ± standard deviation, seconds):

      | Dispatcher | mean latency | p95 | drops | the 3 means |
      |---|---|---|---|---|
      | best_fit (2×) | 0.145 ± 0.006 | 0.314 ± 0.022 | 0 | 0.152 / 0.140 / 0.142 |
      | dqn_adrs_s2 | 0.147 ± 0.004 | 0.320 ± 0.005 | 0 | 0.150 / 0.142 / 0.150 |

      **A tie:** the gap (0.002 s) is smaller than the spread between repeats. The simulator's advantage for the DQN (M9: 0.155
      against 0.205) does not show live at this load.
- [ ] PPO and tabular Q-learning dispatch baselines, if reviewers ask (paper compares DQN/PPO/Q-learning).

**Software:**
- [x] Memory and speed for multi-hour runs: `live_system.py` keeps only the last 3 minutes of saved requests; the totals are
      running counters. 25 Dec, 20 min at `rate=18` with learning on: memory (private bytes) 940.6 MB from minute 4 to 20,
      and the dashboard totals equal `task_log.db` (20,092 requests, 76 shed, 1 failed, mean 0.196 s). Requests that finish
      after their segment was saved now reach the database too
- [x] Clean-up: old `*_last.zip` / `*candidate*.zip` removed; rates, ports, live-run, learning, scaling, overload-guard and
      ADRS settings are in `cluster/config.json` (every value checked to be the same as before the move)
- [x] Demo script: `demo.ps1`, `stop_demo.ps1`, talking points in `DEMO.md` (one laptop; a video is still open)

## 7. Running on 4 laptops (mentor's request)

Today the whole cluster runs in Docker on **one** laptop, so the "servers" share one CPU. The next step is a real
small cluster: **3 laptops as servers and a 4th laptop for logs**, connected over the same Wi-Fi or LAN.

### 7.1 Roles

```
                         same Wi-Fi / LAN (fixed IP for every laptop)
 ┌─────────────────────────────── Laptop 4: CONTROL + LOGS ───────────────────────────────┐
 │  request generator (Azure trace) · Agent 1 DQN dispatch · Agent 2 PPO scaling          │
 │  live ADRS · dashboard (http://<laptop4>:8050) · task_log.db · log collector · learner │
 └──────────┬───────────────────────────────┬───────────────────────────────┬─────────────┘
            │ HTTP: tasks + start/stop      │                               │
 ┌──────────▼──────────┐       ┌────────────▼────────┐       ┌──────────────▼──────────────┐
 │ Laptop 1: CPU node  │       │ Laptop 2: GPU node  │       │ Laptop 3: STORAGE + IO node │
 │ cpu-1, cpu-2        │       │ gpu-1, gpu-2        │       │ storage-1/2, io-1/2         │
 │ (web, analytics)    │       │ (ml)                │       │ (backup, stream)            │
 │ node agent :7000    │       │ node agent :7000    │       │ node agent :7000            │
 └─────────────────────┘       └─────────────────────┘       └─────────────────────────────┘
```

| Laptop | Role | Runs |
|---|---|---|
| 1 | CPU server node | Docker: `cpu-1` (+ `cpu-2` when the scaler adds it); node agent |
| 2 | "GPU" server node | Docker: `gpu-1` (+ `gpu-2`); node agent. Its jobs are the ML-type work; a real GPU is not required |
| 3 | Storage + IO server node | Docker: `storage-1`, `io-1` (+ `storage-2`, `io-2`); node agent |
| 4 | Control + logs | Request generator, both agents, live ADRS, dashboard, `task_log.db`, worker-log collector, background learner |

*Confirmed (23 Dec):* the two agents run on laptop 4 together with the logs, because they need the logs to learn
and the dashboard reads both. Pools are split by server type, so every laptop is a different kind of server: this
keeps the cluster heterogeneous, as in the paper. Give the IO/storage role to the least powerful laptop.
Laptops may run different operating systems; a laptop without Docker runs its workers as plain Python processes.

### 7.2 What was built (Milestone 14 – done, tested on one machine)

| File | What it does |
|---|---|
| `cluster/nodes.example.json` | Template: every laptop's IP, its mode, and the replicas it hosts. Copy to `nodes.json` (the same file on all 4 laptops) |
| `cluster/node_agent.py` | Runs on laptops 1–3. Starts its always-on worker(s), lets laptop 4 start/stop replicas over HTTP (port 7000), and sends its workers' metrics to laptop 4 every 5 s |
| two worker modes (per laptop, in `nodes.json`) | `docker`: a container from image `g064-worker` with a CPU limit (built automatically on first start). `process`: the worker as a plain Python process – **no Docker needed**, works on Windows, Linux and Mac |
| `cluster/network_check.py` | Run on laptop 4 before a demo: node agents reachable, clock difference, every worker reachable, round-trip time, one real test task each |
| `scheduling.py` | With `cluster` on the command line, replicas come from `nodes.json` (`http://<laptop-ip>:<port>`) |
| `scale_live.py`, `live_system.py` | `cluster` mode: start/stop through the node agents; laptop 4's dashboard accepts the node logs (`POST /log`) and stores them in table `node_log` of `task_log.db` |
| `dashboard.py` | New **Laptops** panel: each laptop, its last log, every replica (up / stopped), tasks running / waiting, completed, dropped |
| `worker/app.py` | Uses the system temp folder, so it also runs directly on Windows |

**Test (one machine, 3 node agents in process mode as laptops 1–3, 23 Dec):** network check all OK
(round trip ≈1.5 ms); live system in cluster mode with `dqn_adrs_s2` + `rl_joint`: 497 real requests,
mean latency 0.123 s, 0 failed; the scaler started and stopped replicas through the node agents; 44 log
messages from all 3 nodes arrived on "laptop 4" and showed on the dashboard. Not yet tested on 4 real laptops.

### 7.3 Setup on the 4 laptops

**All 4 laptops**
1. Same Wi-Fi or LAN. Find each laptop's IP (`ipconfig` on Windows → "IPv4 Address").
2. Clone the repository; `pip install -r requirements.txt`.
3. In `cluster/`, copy `nodes.example.json` to `nodes.json` and put in the 4 real IPs (laptop 4 = `control`).
   Use `"mode": "process"` for any laptop without Docker. The same `nodes.json` goes on every laptop.

**Laptops 1–3 (servers)**
4. Open the ports in Windows Firewall – PowerShell **as Administrator**:
   `New-NetFirewallRule -DisplayName "G064 node" -Direction Inbound -Protocol TCP -LocalPort 7000,8001-8014 -Action Allow`
5. Docker mode: start Docker Desktop. Then in `cluster/`: `python node_agent.py laptop1` (laptop2, laptop3 on the others).
   Leave it running; it prints "logs to laptop 4: OK" once laptop 4 is up.

**Laptop 4 (control + logs)**
6. Open port 8050 (logs from the nodes, and the dashboard for the others):
   `New-NetFirewallRule -DisplayName "G064 control" -Direction Inbound -Protocol TCP -LocalPort 8050 -Action Allow`
7. In `cluster/` (it needs the trained models, `forecast.csv` and the `azure_v2` CSV): `python network_check.py` – fix anything it reports.
8. `python live_system.py cluster rate=12` (or a single demo: `python scale_live.py cluster demo dqn_adrs_s2 rl_joint`).
9. Dashboard: `http://localhost:8050` on laptop 4, or `http://<laptop4-ip>:8050` from any laptop. Ctrl+C stops the run.

## 8. Team

Group G064 (B.Tech final-year project). Paper accepted at ICCI 2026 (camera-ready).
