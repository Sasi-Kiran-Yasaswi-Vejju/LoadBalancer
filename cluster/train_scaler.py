"""
G064 - Milestones 7c + 10: train the RL scaling agent (PPO) with ADRS, in the scaling simulator.

The dispatch policy is frozen (best_fit); only the scaler learns.

ADRS (Milestone 10): the SAME adrs.py as the dispatch agent, with three objectives (adrs.SCALER_OBJECTIVES):
      p95 latency <= 1.0 s,  drops <= 0.5 %,  CPU-seconds per task <= 0.40
  After every episode, each missed goal raises its own weight (paper Eq. 9-11); met goals drift back.
  Latency/drops pull towards MORE replicas, CPU pulls towards FEWER - ADRS finds the balance.
  (Milestone 7c used a simpler rule that only moved the CPU weight; that agent is ppo_scaler.zip.)

Run (after `python scale_sim.py` has written scale_calibration.json):
    python train_scaler.py adrs       # -> ppo_scaler_adrs.zip   (about 10-20 minutes)
    python train_scaler.py fixed      # same terms, weights frozen at w0 -> ppo_scaler_fixed.zip
Then test live:
    docker compose stop
    python scale_live.py repeat=3 threshold all_on rl_adrs
    docker compose up -d
"""

import json
import sys
import time
import random
import statistics

import adrs as A
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

import workload
import scaling
import scale_sim as ss
import scaler_env as E
from scheduling import summarise

TOTAL_STEPS = 72_000            # 24 decisions per episode -> about 3,000 episodes
E.RATE_RANGE = (16.0, 24.0)     # include near-cliff conditions, where scaling matters
SLO_P95_S = 1.0
SLO_DROP_PCT = 0.5
EVAL_CPU_WEIGHT = 0.5           # fixed weight for comparing snapshots: score = cost + 0.5 x CPU-s per task
VALIDATION_STARTS = [900, 903, 906, 909, 912, 915]   # held out: after training (576-899), before the live test (976)


# ---------- BLOCK 1: validation (same harsh conditions, never trained on) ----------
def prepare_validation():
    windows = workload.load_windows()
    with open(ss.CALIB_PATH) as f:
        calib = json.load(f)
    ss.use_fitted_hiccups(calib)
    return {"windows": windows, "calib": calib, "forecasts": scaling.load_forecasts()}


def run_episode(v, start, rate, seed, choose):
    rng = random.Random(seed)
    exp = {"start": start, "n_windows": 60, "base_rate": rate, "gain": 5.0, "window_seconds": 2.0,
           "seed": seed}
    env, obs = E.env_reset(v["windows"], v["calib"], v["forecasts"], rng, 0.0, harsh=True, experiment=exp)
    done = False
    while not done:
        obs, _, done, info = E.env_step(env, choose(env, obs))
    return info


def rule_chooser(rule):
    def choose(env, obs):
        want = rule(env["obs"], env.setdefault("rule_memory", {}))
        return [want[p] - env["obs"]["pools"][p]["replicas"] + 1 for p in scaling.POOLS]
    return choose


def model_chooser(model):
    def choose(env, obs):
        action, _ = model.predict(obs, deterministic=True)
        return action
    return choose


def score(v, choose):
    infos = [run_episode(v, s, rate, 1000 + i, choose)
             for i, (s, rate) in enumerate((s, r) for s in VALIDATION_STARTS for r in (18.0, 22.0))]
    cost = statistics.mean(i["episode_cost"] for i in infos)
    cpu = statistics.mean(i["episode_cpu_per_task"] for i in infos)
    return cost + EVAL_CPU_WEIGHT * cpu, cost, cpu


# ---------- BLOCK 2: ADRS + progress + best snapshot (SB3 calls on_step at every step) ----------
progress = {"episodes": [], "last_eval": 0, "best": float("inf"), "t0": time.time(), "adrs": None,
            "save_path": scaling.SCALER_PATH}


def on_step(local_vars, global_vars):
    model = local_vars["self"]
    for info in local_vars["infos"]:
        if "episode_cost" in info:
            ok = info["episode_p95"] <= SLO_P95_S and info["episode_drop_pct"] <= SLO_DROP_PCT
            progress["episodes"].append((info["episode_cost"], info["episode_cpu_per_task"], ok))
            observed = {"p95_latency": info["episode_p95"], "drop_rate": info["episode_drop_pct"] / 100,
                        "cpu_per_task": info["episode_cpu_per_task"]}
            progress["env"].w_cpu = A.update(progress["adrs"], observed)     # ---- ADRS, every episode ----
    steps = model.num_timesteps
    if steps - progress["last_eval"] >= 6_000 and progress["episodes"]:
        progress["last_eval"] = steps
        s, cost, cpu = score(progress["validation"], model_chooser(model))
        mark = ""
        if s < progress["best"]:
            progress["best"] = s
            model.save(progress["save_path"])
            mark = "  <- best so far, saved"
        recent = progress["episodes"][-40:]
        slo = 100 * sum(1 for *_, good in recent if good) / len(recent)
        w = progress["env"].w_cpu
        print(f"  step {steps:>6,}  ep {len(progress['episodes']):>5}  "
              f"w lat/drop/cpu {w['latency']:.2f}/{w['drops']:.1f}/{w['cpu']:.2f}  "
              f"SLO met {slo:3.0f}%  | validation: cost {cost:.3f}  CPU-s/task {cpu:.3f}  score {s:.3f}"
              f"  ({time.time() - progress['t0']:.0f} s){mark}")
    return True


# ---------- BLOCK 3: train ----------
def train(mode="adrs"):
    v = prepare_validation()
    progress["validation"] = v
    print("Validation score of the rules (cost + 0.5 x CPU-s per task, lower is better):")
    for name, rule in [("fixed", None), ("threshold", scaling.scaler_threshold),
                       ("forecast", scaling.scaler_forecast), ("all_on", None)]:
        choose = (lambda env, obs: [1, 1, 1, 1]) if name == "fixed" else \
                 (lambda env, obs: [2, 2, 2, 2]) if name == "all_on" else rule_chooser(rule)
        s, cost, cpu = score(v, choose)
        print(f"  {name:<10} score {s:.3f}   (cost {cost:.3f}, CPU-s/task {cpu:.3f})")

    progress["adrs"] = A.new_adrs(A.SCALER_OBJECTIVES, adaptive=(mode == "adrs"))
    progress["save_path"] = scaling.SCALER_FILES[f"rl_{mode}"]
    raw_env = E.ScalerEnv(seed=1, w_cpu=A.weights(progress["adrs"]))
    progress["env"] = raw_env
    model = PPO("MlpPolicy", Monitor(raw_env),
                n_steps=480,              # 20 episodes per update
                batch_size=96, n_epochs=10, learning_rate=3e-4,
                gamma=0.97, gae_lambda=0.95, ent_coef=0.01,
                policy_kwargs={"net_arch": [64, 64]}, seed=1, verbose=0)
    print(f"\nTraining the scaling agent ({mode}) for {TOTAL_STEPS:,} decisions ...")
    progress["t0"] = time.time()
    model.learn(total_timesteps=TOTAL_STEPS, callback=on_step)
    model.save(f"ppo_scaler_{mode}_last.zip")
    with open(f"adrs_log_scaler_{mode}.json", "w") as f:
        json.dump(progress["adrs"]["log"], f)
    w = [e["weights"] for e in progress["adrs"]["log"]]
    print(f"\nBest snapshot (validation score {progress['best']:.3f}) is in {progress['save_path']}")
    print("ADRS mean weights over training: " + ", ".join(
        f"{k} {statistics.mean(x[k] for x in w):.2f}" for k in w[0]) + f"   at the end: {w[-1]}")


# ---------- BLOCK 4: test on the live-test stretch in the simulator ----------
def evaluate():
    v = prepare_validation()
    arrivals_exp = dict(ss.EXPERIMENT)
    print(f"\nSIMULATED test on the live stretch (windows 976-1035, 18 req/s), 20 seeds, harsh conditions:")
    print(f"{'scaler':<11}{'cost':>8}{'tipped':>9}{'CPU-s/task':>12}")
    import os
    choosers = {"fixed": lambda env, obs: [1, 1, 1, 1], "threshold": rule_chooser(scaling.scaler_threshold),
                "forecast": rule_chooser(scaling.scaler_forecast), "all_on": lambda env, obs: [2, 2, 2, 2]}
    for name, path in scaling.SCALER_FILES.items():       # every trained scaler that exists
        if os.path.exists(path):
            choosers[name] = model_chooser(PPO.load(path, device="cpu"))
    for name, choose in choosers.items():
        infos = [run_episode(v, arrivals_exp["start"], arrivals_exp["base_rate"], 5000 + s, choose)
                 for s in range(20)]
        costs = [i["episode_cost"] for i in infos]
        print(f"{name:<11}{statistics.mean(costs):>8.3f}{sum(c > 1 for c in costs):>6} of 20"
              f"{statistics.mean(i['episode_cpu_per_task'] for i in infos):>12.3f}")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "adrs"
    if mode != "eval":
        train(mode)
    evaluate()
