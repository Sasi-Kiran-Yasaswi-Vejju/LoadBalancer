"""
G064 - Milestone 6: continual learning. The system learns from the tasks it has already handled.

One round of the loop:
  1. (optional) LIVE RUN   the current agent handles 2 minutes of real requests -> new rows in task_log.db
  2. RECALIBRATE           the simulator re-measures the servers from ALL normal live runs so far
                           (speeds, shared disk, laptop CPU, interference) -> calibration.json
  3. FINE-TUNE             a copy of the current agent keeps training in the updated simulator
  4. GATE                  the copy replaces the current agent ONLY if it is better on the validation
                           test (normal + slowdown). Every model ever used is kept in models/.

So records of handled tasks -> a more accurate simulator -> a better-trained agent -> new records.

Run:
    python learn_loop.py                  # steps 2-4 (uses the live runs already in the log)
    python learn_loop.py live             # steps 1-4 (cluster must be up)
    python learn_loop.py live scratch     # same, but step 3 trains a NEW agent from scratch
                                          # (about 4 min; use it after the cluster has changed)
    python learn_loop.py changed          # mark "the cluster changed now": from here on, the simulator
                                          # is calibrated only from runs made after this mark
"""

import os
import sys
import json
import time
import shutil
import sqlite3

from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

import rl_env
import simulator as sim
import train_dqn
import workload
from scheduling import DQN_PATH

FINE_TUNE_STEPS = 60_000          # about 200 episodes: a short refresher, not training from zero
FINE_TUNE_LR = 1e-4               # 5x smaller steps than training from scratch: adjust, don't relearn
FINE_TUNE_EPS = (0.05, 0.02)      # random choices: 5% at first, then 2% (training from scratch starts at 100%)
PROMOTE_MARGIN = 0.02             # the new agent must be at least 2% better to replace the old one
CANDIDATE_PATH = "dqn_candidate.zip"
MODELS_DIR = "models"
HISTORY_PATH = os.path.join(MODELS_DIR, "history.json")

# runs recorded before run_info existed: label them once, so stress runs are not used for calibration
KNOWN_OLD_RUNS = {
    "round_robin-1797928301": "old-rate-20", "least_connections-1797928434": "old-rate-20",
    "random-1797928563": "old-rate-20",
    "dqn-1797945020": "stress", "best_fit-1797945157": "stress", "least_connections-1797945288": "stress",
}


# ---------- BLOCK 1: make sure every run in the log has a label ----------
def label_old_runs(db_path=sim.DB_PATH):
    con = sqlite3.connect(db_path)
    con.execute("""CREATE TABLE IF NOT EXISTS run_info (
        run_id TEXT PRIMARY KEY, policy TEXT, kind TEXT, experiment TEXT, saved_at REAL)""")
    runs = con.execute("SELECT DISTINCT run_id, policy FROM task_log").fetchall()
    added = 0
    for run_id, policy in runs:
        if con.execute("SELECT 1 FROM run_info WHERE run_id = ?", (run_id,)).fetchone():
            continue
        kind = KNOWN_OLD_RUNS.get(run_id, "normal")
        con.execute("INSERT INTO run_info VALUES (?, ?, ?, ?, ?)", (run_id, policy, kind, "{}", time.time()))
        added += 1
    con.commit()
    counts = dict(con.execute("SELECT kind, COUNT(*) FROM run_info GROUP BY kind").fetchall())
    con.close()
    return added, counts


# ---------- BLOCK 2: recalibrate the simulator from the log ----------
def recalibrate():
    calib = sim.calibrate()
    arrivals = workload.make_arrivals(workload.load_windows(), **sim.EXPERIMENT)
    targets = sim.live_targets()
    calib = sim.fit_shared_resources(calib, arrivals, targets)
    return calib, targets


# ---------- BLOCK 3: fine-tune a copy of the current agent ----------
def linear_schedule(start, end, fraction):
    # SB3 passes "progress remaining": 1.0 at the start of training, 0.0 at the end
    def value(progress_remaining):
        done = 1.0 - progress_remaining
        return end if done >= fraction else start + (end - start) * done / fraction
    return value


def fine_tune():
    env = Monitor(rl_env.ClusterEnv("train", seed=int(time.time()) % 10_000))
    model = DQN.load(DQN_PATH, env=env, device="cpu")
    # small, careful changes: low learning rate, little exploration
    model.lr_schedule = lambda _: FINE_TUNE_LR
    model.exploration_schedule = linear_schedule(FINE_TUNE_EPS[0], FINE_TUNE_EPS[1], 0.5)
    model.learning_starts = 5_000          # refill the replay buffer before learning (it is not saved)

    train_dqn.prepare_validation()         # validation uses the NEW calibration
    current_cost = train_dqn.validation_cost(DQN.load(DQN_PATH, device="cpu"))
    print(f"  current agent's validation cost: {current_cost:.3f}")

    train_dqn.progress = train_dqn.new_progress(save_path=CANDIDATE_PATH)
    model.learn(total_timesteps=FINE_TUNE_STEPS, callback=train_dqn.on_step, reset_num_timesteps=True)
    return current_cost, train_dqn.progress["best_cost"]


def retrain_from_scratch():
    train_dqn.prepare_validation()
    current_cost = train_dqn.validation_cost(DQN.load(DQN_PATH, device="cpu"))
    print(f"  current agent's validation cost: {current_cost:.3f}")
    train_dqn.progress = train_dqn.new_progress(save_path=CANDIDATE_PATH)
    train_dqn.train()                      # same settings as the original training, best snapshot kept
    return current_cost, train_dqn.progress["best_cost"]


# ---------- BLOCK 4: promote only if better, and keep every version ----------
def load_history():
    if os.path.exists(HISTORY_PATH):
        with open(HISTORY_PATH) as f:
            return json.load(f)
    return []


def gate(current_cost, candidate_cost, calib, targets):
    os.makedirs(MODELS_DIR, exist_ok=True)
    history = load_history()
    version = len([h for h in history if h["promoted"]]) + 1
    if not history:  # first round: archive the model we started from as version 0
        shutil.copy(DQN_PATH, os.path.join(MODELS_DIR, "dqn_v0.zip"))

    promoted = os.path.exists(CANDIDATE_PATH) and candidate_cost < current_cost * (1 - PROMOTE_MARGIN)
    if promoted:
        shutil.copy(CANDIDATE_PATH, os.path.join(MODELS_DIR, f"dqn_v{version}.zip"))
        shutil.copy(CANDIDATE_PATH, DQN_PATH)

    history.append({
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "current_cost": round(current_cost, 4),
        "candidate_cost": round(candidate_cost, 4),
        "promoted": promoted,
        "version": version if promoted else None,
        "calibration": {k: calib[k] for k in ("disk_capacity", "host_cpus", "interference", "fit_error")},
        "live_runs_used": {p: t["run_id"] for p, t in targets.items()},
    })
    with open(HISTORY_PATH, "w") as f:
        json.dump(history, f, indent=2)
    return promoted, version


def mark_change(note=""):
    con = sqlite3.connect(sim.DB_PATH)
    con.execute("CREATE TABLE IF NOT EXISTS cluster_changes (changed_at REAL, note TEXT)")
    con.execute("INSERT INTO cluster_changes VALUES (?, ?)", (time.time(), note))
    con.commit()
    con.close()


if __name__ == "__main__":
    if "changed" in sys.argv[1:]:
        from scheduling import SERVERS
        mark_change(json.dumps({s: {"slots": v["slots"], "cpus": v["cpus"]} for s, v in SERVERS.items()}))
        print("Marked: the cluster changed now. Calibration will only use runs made from now on.")
        print("Cluster as read from docker-compose.yml:")
        for s, v in SERVERS.items():
            print(f"  {s:<10} slots {v['slots']}  cpus {v['cpus']}")
        sys.exit(0)

    do_live = "live" in sys.argv[1:]
    scratch = "scratch" in sys.argv[1:]

    print("Step 0: labelling runs in the log ...")
    added, counts = label_old_runs()
    print(f"  {added} runs newly labelled; runs by kind: {counts}")

    if do_live:
        import dispatcher
        print("\nStep 1: live run with the current agent ...")
        arrivals = workload.make_arrivals(workload.load_windows(), **dispatcher.EXPERIMENT)
        rows = dispatcher.run_policy("dqn", arrivals, kind="normal")
        s = sim.summarise(rows)
        print(f"  live cost {s['cost']:.3f}, drops {s['drop_%']:.1f}%")

    print("\nStep 2: recalibrating the simulator from the log (about 1 min) ...")
    calib, targets = recalibrate()
    print(f"  disk {calib['disk_capacity']}, laptop CPUs {calib['host_cpus']}, "
          f"interference {calib['interference']}, fit error {calib['fit_error']:.3f}")
    print("  live runs used: " + ", ".join(f"{p}={t['run_id']}" for p, t in targets.items()))

    if os.path.exists(CANDIDATE_PATH):
        os.remove(CANDIDATE_PATH)          # never let an old candidate slip through the gate
    if scratch:
        print(f"\nStep 3: training a NEW agent from scratch for {train_dqn.TOTAL_STEPS:,} decisions ...")
        current_cost, candidate_cost = retrain_from_scratch()
    else:
        print(f"\nStep 3: fine-tuning a copy of the agent for {FINE_TUNE_STEPS:,} decisions ...")
        current_cost, candidate_cost = fine_tune()

    print("\nStep 4: gate")
    promoted, version = gate(current_cost, candidate_cost, calib, targets)
    if promoted:
        print(f"  PROMOTED: candidate {candidate_cost:.3f} < current {current_cost:.3f} "
              f"-> now dqn v{version} (old one kept in {MODELS_DIR}/)")
    else:
        verdict = "worse than" if candidate_cost >= current_cost else "not 2% better than"
        print(f"  KEPT the current agent: candidate {candidate_cost:.3f} is {verdict} "
              f"current {current_cost:.3f}")
    print(f"  history: {HISTORY_PATH}")
