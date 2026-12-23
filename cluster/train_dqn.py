"""
G064 - Milestone 5: train a DQN dispatch agent in the simulator, then compare it with the baselines.

Run (after `python simulator.py` has created calibration.json):
    python train_dqn.py              # the original fixed reward (DQN v4) -> dqn_dispatch.zip
    python train_dqn.py adrs         # Milestone 9: reward weights set by ADRS   -> dqn_adrs.zip
    python train_dqn.py fixed        # same reward terms, weights frozen at w0  -> dqn_fixed.zip
    python train_dqn.py fixed2       # frozen too, but latency weight 2 (about ADRS's average) -> dqn_fixed2.zip
    python train_dqn.py adrs 2       # a second seed -> dqn_adrs_s2.zip  (seed 1 has no suffix)
    (about 3 minutes each on a laptop CPU; adrs and fixed use the same seed, so the ONLY
     difference between them is whether ADRS moves the weights)
Then test it on the LIVE cluster:
    python dispatcher.py dqn
"""

import json
import time
from stable_baselines3 import DQN
from stable_baselines3.common.monitor import Monitor

import sys
import adrs as A
import rl_env
import workload
import simulator as sim
from scheduling import DQN_PATH, available_policies, summarise, print_table

TOTAL_STEPS = 250_000   # = about 830 episodes of 300 decisions


# ---------- BLOCK 1: progress printing + keeping the best snapshot ----------
# SB3 calls on_step at every step. Every 10,000 steps we test the agent on a stretch of the trace
# it never trains on (windows 860-899, normal and with a slowdown) and save it only if it is the best yet.
def new_progress(save_path=DQN_PATH, best_cost=float("inf")):
    return {"episodes": [], "last_print": 0, "t0": time.time(), "best_cost": best_cost,
            "save_path": save_path, "adrs": None, "env": None}


progress = new_progress()
VALIDATION = None   # filled in by prepare_validation()


def prepare_validation():
    global VALIDATION
    windows = workload.load_windows()
    with open(sim.CALIBRATION_PATH) as f:
        calib = json.load(f)
    arrivals = workload.make_arrivals(windows, **dict(sim.EXPERIMENT, start=860, n_windows=40, seed=7))
    VALIDATION = {"calib": calib, "arrivals": arrivals,
                  "events": [{"start": 30.0, "end": 42.0, "factor": 5.0}]}


def validation_cost(model):
    v = VALIDATION
    normal = summarise(sim.simulate("dqn", v["arrivals"], v["calib"], memory={"model": model}))
    stress = summarise(sim.simulate("dqn", v["arrivals"], v["calib"], events=v["events"],
                                    memory={"model": model}))
    return (normal["cost"] + stress["cost"]) / 2


def on_step(local_vars, global_vars):
    for info in local_vars["infos"]:
        if "episode" in info:                       # added by Monitor when an episode ends
            progress["episodes"].append((info["episode"]["r"], info.get("mean_latency")))
            if progress["adrs"] is not None:        # ---- ADRS: check the goals, set next episode's weights
                progress["env"].weights = A.update(progress["adrs"], info)
    steps = local_vars["self"].num_timesteps
    if steps - progress["last_print"] >= 10_000 and progress["episodes"]:
        recent = progress["episodes"][-20:]
        reward = sum(r for r, _ in recent) / len(recent)
        lat = sum(l for _, l in recent) / len(recent)
        model = local_vars["self"]
        cost = validation_cost(model)
        mark = ""
        if cost < progress["best_cost"]:
            progress["best_cost"] = cost
            model.save(progress["save_path"])
            mark = "  <- best so far, saved"
        w = progress["env"].weights if progress["env"] is not None else rl_env.FIXED_V4_WEIGHTS
        print(f"  step {steps:>7,}  ep {len(progress['episodes']):>4}  "
              f"reward {reward:7.1f}  latency {lat:.3f} s  "
              f"w lat/drop/over {w['latency']:.2f}/{w['drops']:.1f}/{w['overload']:.2f}  "
              f"validation cost {cost:.3f}  ({time.time() - progress['t0']:.0f} s){mark}")
        progress["last_print"] = steps
    return True                                     # True = keep training


# ---------- BLOCK 2: train ----------
def model_name(mode, seed):
    return f"dqn_{mode}" + ("" if seed == 1 else f"_s{seed}")


def train(mode="v4", seed=1):
    # mode: "v4" = original fixed reward, "adrs" = ADRS weights, "fixed" = ADRS terms frozen at w0,
    #       "fixed2" = frozen, with latency weight 2 (is ADRS more than "just a bigger latency weight"?)
    raw_env = rl_env.ClusterEnv("train", seed=seed)
    if mode in ("adrs", "fixed", "fixed2"):
        objectives = A.DISPATCH_OBJECTIVES
        if mode == "fixed2":
            objectives = dict(objectives, latency=dict(objectives["latency"], w0=2.0))
        progress["adrs"] = A.new_adrs(objectives, adaptive=(mode == "adrs"))
        progress["save_path"] = model_name(mode, seed) + ".zip"
        raw_env.weights = A.weights(progress["adrs"])
    progress["env"] = raw_env
    env = Monitor(raw_env)
    model = DQN(
        "MlpPolicy", env,
        learning_rate=5e-4,           # smaller steps: slowdown episodes make rewards noisy
        buffer_size=100_000,          # replay buffer: past experiences the agent re-learns from
        learning_starts=2_000,        # act randomly for the first 2,000 steps to fill the buffer
        batch_size=64,
        gamma=0.99,
        train_freq=4,
        target_update_interval=1_000,
        exploration_fraction=0.3,     # explore a lot in the first 30% of training ...
        exploration_final_eps=0.02,   # ... then pick a random server only 2% of the time
        policy_kwargs={"net_arch": [64, 64]},
        seed=seed, verbose=0,
    )
    prepare_validation()
    print(f"Training DQN ({mode}, seed {seed}) for {TOTAL_STEPS:,} decisions ...")
    progress["t0"] = time.time()
    model.learn(total_timesteps=TOTAL_STEPS, callback=on_step)
    model.save(model_name(mode, seed) + "_last.zip" if mode != "v4" else "dqn_last.zip")
    if progress["adrs"] is not None:
        with open(f"adrs_log_{model_name(mode, seed)}.json", "w") as f:
            json.dump(progress["adrs"]["log"], f)
        print(f"ADRS weights at the end: {A.weights(progress['adrs'])}")
    print(f"Best snapshot (validation cost {progress['best_cost']:.3f}) is in {progress['save_path']}; "
          f"the final one is in dqn_last.zip")


# ---------- BLOCK 3: compare every policy in the simulator ----------
def evaluate():
    windows = workload.load_windows()
    with open(sim.CALIBRATION_PATH) as f:
        calib = json.load(f)
    tests = {
        "SIMULATED, live-test requests (windows 0-59)": dict(sim.EXPERIMENT),
        "SIMULATED, held-out day 4 (windows 900-959, never seen in training)":
            dict(sim.EXPERIMENT, start=900),
    }
    for title, cfg in tests.items():
        arrivals = workload.make_arrivals(windows, **cfg)
        results = {p: summarise(sim.simulate(p, arrivals, calib)) for p in available_policies()}
        print_table(results, title=title)

    # stress test: the same slowdown you saw live (everything 5x slower for 12 s, starting at 40 s)
    arrivals = workload.make_arrivals(windows, **sim.EXPERIMENT)
    events = [{"start": 40.0, "end": 52.0, "factor": 5.0}]
    results = {p: summarise(sim.simulate(p, arrivals, calib, events=events)) for p in available_policies()}
    print_table(results, title="SIMULATED STRESS TEST: laptop 5x slower for 12 s (like your live run)")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "v4"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    train(mode, seed)
    if mode == "v4":
        evaluate()
    else:
        print("Compare them with:  python compare_adrs.py")
