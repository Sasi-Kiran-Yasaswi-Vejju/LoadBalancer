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

*Status: 23 December 2026. Numbers below are from runs on one team laptop. Next: a real 4-laptop cluster (§7).*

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
| `cluster/adrs.py` | **ADRS** exactly as in the paper, shared by both agents |
| `cluster/compare_adrs.py` | ADRS vs fixed-weight comparison over seeds |
| `cluster/learn_loop.py` | Continual learning for the dispatcher (recalibrate → fine-tune → promotion gate) |
| `cluster/forecast.py` | Auto-SARIMA walk-forward forecast → `forecast.csv` |
| `cluster/scaling.py`, `scale_live.py` | Scalers (fixed, threshold/HPA, forecast, all_on, RL) and live scaling runs |
| `cluster/scale_sim.py`, `scaler_env.py`, `train_scaler.py` | Scaling simulator, PPO environment, PPO training with ADRS |
| `cluster/joint_env.py`, `train_joint.py`, `fast_policy.py` | Multi-agent (joint) training; agents as fast numpy copies |
| `cluster/dashboard.py` | Live dashboard (built-in `http.server`, no extra installs) |
| `cluster/live_system.py`, `live_learner.py` | Nonstop live system with background learning and hot-swap |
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
| Dashboard with made-up data | `python dashboard.py test` |
| Train DQN with / without ADRS | `python train_dqn.py adrs 2`, `python train_dqn.py fixed 2`, then `python compare_adrs.py` |
| Train PPO scaler with ADRS | `python train_scaler.py adrs` |
| Joint (multi-agent) training | `python train_joint.py 3` (options `dispatch=scratch`, `dispatch=curriculum`, `seed=N`) |

`task_log.db` (all experiment records) and the raw Azure files are not in the repository (size). The simulators
need a `task_log.db` with live runs: run `dispatcher.py` and `scale_live.py` once to create one.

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

## 5. Main lessons

1. Job-type awareness is worth ~3× latency; the hand-written best_fit is a strong baseline on a fixed cluster.
2. A learning dispatcher wins when the cluster changes (M6) and with ADRS under normal load (M9).
3. ADRS's real value here is **automatic reward tuning**, not extra performance over a well-tuned weight.
4. Near capacity the cluster has a **cliff**: small mistakes cause a collapse that does not recover by itself.
5. DQN fine-tuning across environments is fragile (value scale); PPO (actor-critic, clipped) is far more robust.
6. Always check results on stretches never used for training or snapshot selection; validation scores flatter.

## 6. Pending work

**Mentor's request – run on 4 laptops (3 servers + 1 for logs):** see §7 for the plan.
- [ ] Confirm the roles in §7.1 (which laptop runs the agents, how pools are split)
- [ ] `nodes.json`, `node_agent.py`, `docker-compose.node.yml`, network check script
- [ ] Remote start/stop and CPU meter in `scale_live.py` / `live_system.py`; worker logs collected on laptop 4
- [ ] First runs on the real cluster, recalibrate the simulators, retrain the agents for it

**Fix first (found in the 2-hour live run):**
- [ ] **Load is too high for the full trace.** At `rate=18` the windows after 1036 reach ≈24–25 req/s, above the
      half-size cluster's capacity; it tipped and never recovered (mean 4.8 s, 18 % failed; the first two
      segments, the tested stretch, ran at 0.12–0.14 s). Run with `rate=12`, or cap the arrival rate in
      `live_system.py`. The background learner was **not** the cause (5.15 s with it vs 5.20 s without).
- [ ] **Calibration drift.** The learner recalibrates from all runs, so overloaded live runs made the simulator
      pessimistic (pair score 0.39 → 0.94). Use only recent, healthy runs (or weight them), and refit hiccups
      occasionally.
- [ ] **No recovery from collapse.** Add load shedding / admission control, or let the scaler react to queue
      length, so the cluster comes back after a burst.
- [ ] ADRS weights saturate at their ceilings (3.0 / 100) during collapse; consider resetting them after recovery.

**Agents:**
- [ ] A dispatch agent that can learn on the scaling cluster (DQN with reward/value normalisation, or PPO for
      dispatch), so both agents learn live (today only the scaler is retrained).
- [ ] Joint training with 3 seeds, and a learned pair that beats the best rules on the unseen test stretch.
- [ ] Rerun best_fit and DQN live with the current 2× fallback (older live numbers used the 1× rule).
- [ ] PPO and tabular Q-learning dispatch baselines, if reviewers ask (paper compares DQN/PPO/Q-learning).

**Software:**
- [ ] Memory and speed for multi-hour runs (rows are kept in memory; fine for ~1–2 h).
- [ ] Clean-up: remove old `*_last.zip` / `*candidate*.zip`, one config file instead of constants in scripts.
- [ ] Short demo script / video for the presentation.

## 7. Next: running on 4 laptops (mentor's request) – planned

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

*Proposed, to be confirmed:* the two agents run on laptop 4 together with the logs, because they need the logs
to learn and the dashboard reads both. Pools are split by server type, so every laptop is a different kind of
server: this keeps the cluster heterogeneous, as in the paper. Any laptop with less power gets the IO/storage role.

### 7.2 What changes in the code

| Change | Why |
|---|---|
| `nodes.json` – one config file with every laptop's IP and which replicas it hosts | the code stops assuming `localhost` |
| `node_agent.py` – a small server on laptops 1–3: start/stop a replica, health check, CPU use | the scaling agent can no longer run `docker` on other laptops directly |
| `docker-compose.node.yml` – the containers for one node type | each server laptop starts only its own pool |
| `scheduling.read_compose()` → reads `nodes.json` | replica URLs become `http://<laptop-ip>:<port>` |
| `scale_live.py` / `live_system.py` – start/stop and the CPU meter via the node agents | scaling and the CPU cost work across laptops |
| worker logs sent to laptop 4 (log collector endpoint) | all logs in one place, as the mentor asked |
| a "network check" script: every laptop reachable, clocks and latency measured | find firewall / Wi-Fi problems before a demo |
| recalibrate the simulators from runs on the real cluster | network delay and real laptop speeds change every number |

### 7.3 Setup steps (when the code is ready)

1. All 4 laptops on the same network; give each a fixed IP (or note the IP each time).
2. On every laptop: clone this repository, `pip install -r requirements.txt`.
3. Laptops 1–3: install Docker Desktop; allow ports 7000 and 8001–8014 in Windows Firewall; start `node_agent.py`.
4. Laptop 4: fill in `nodes.json`, run the network check, then `python live_system.py`.
5. Open the dashboard on laptop 4 (or from any laptop at `http://<laptop4-ip>:8050`).

## 8. Team

Group G064 (B.Tech final-year project). Paper accepted at ICCI 2026 (camera-ready).
