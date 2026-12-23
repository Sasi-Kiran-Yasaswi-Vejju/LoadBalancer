"""
G064 - Milestone 7c: the scaling simulator as an RL environment (one step = one 5-second decision).

  observation  21 numbers for ALL pools at once (scaling.scaler_features)
  action       per pool: 0 = remove a replica, 1 = keep, 2 = add one
  reward       -( w_latency x tasks-in-system x seconds  +  w_drops per dropped task
                  +  w_cpu x CPU-seconds ) / 10
               The first two add up to the total latency (drops counted as w_drops seconds) over an
               episode; the last is the resource cost. All three weights come from ADRS (adrs.py,
               SCALER_OBJECTIVES) during training - Milestone 10.

HARSHER than the simulator's defaults, because the simulator was too kind to the rules:
  - start-up times always drawn from those measured while the cluster was overloaded
  - request rate varies between episodes (16-21 per second on average)
  - more and longer laptop hiccups

The logic is in plain functions (env_reset, env_step); ScalerEnv is the thin class Gymnasium needs.
"""

import json
import random
import numpy as np
import gymnasium as gym

import workload
import scaling
import scale_sim as ss
from scheduling import POLICIES

DECISION_S = scaling.SCALE_INTERVAL_S
DROP_COST = 20.0
REWARD_SCALE = 10.0
TRAIN_WINDOWS = (576, 900)        # forecasts exist from window 576; the live test stretch (976-) is kept out
RATE_RANGE = (16.0, 21.0)
HARSH_HICCUP = {"per_minute": 1.0, "factor": (2.0, 5.0), "length_s": (1.0, 6.0)}


# ---------- BLOCK 1: start an episode ----------
def make_weights(w):
    # a number = the old form (only the CPU weight); a dict = weights from ADRS
    if isinstance(w, dict):
        return dict(w)
    return {"latency": 1.0, "drops": DROP_COST, "cpu": float(w)}


def env_reset(windows, calib, forecasts, rng, w_cpu, window_range=TRAIN_WINDOWS, harsh=True,
              experiment=None, dispatch=None):
    # dispatch: the frozen dispatch policy that runs inside the episode (best_fit unless given;
    # Milestone 11 passes the DQN agent here, so the scaler learns alongside the real dispatcher)
    if experiment is None:
        experiment = {"start": rng.randrange(window_range[0], window_range[1] - 60), "n_windows": 60,
                      "base_rate": rng.uniform(*RATE_RANGE), "gain": 5.0, "window_seconds": 2.0,
                      "seed": rng.randrange(10 ** 9)}
    arrivals = workload.make_arrivals(windows, **experiment)
    state = ss.new_state(0)
    if harsh:
        state["hiccups"] = ss.make_hiccups(arrivals[-1]["t"], rng, HARSH_HICCUP)
        calib = dict(calib, startup_idle_s=calib["startup_busy_s"])      # always slow start-ups
    else:
        state["hiccups"] = ss.make_hiccups(arrivals[-1]["t"], rng)
    env = {"state": state, "arrivals": arrivals, "i": 0, "calib": calib, "forecasts": forecasts,
           "experiment": experiment, "rng": rng, "policy": dispatch or POLICIES["best_fit"],
           "memory": {"rng": random.Random(rng.randrange(10 ** 9))}, "scaler_memory": {},
           "drops": 0, "weights": make_weights(w_cpu), "next_decision": DECISION_S, "rows": []}
    run_until_decision(env)
    obs = ss.scaler_obs(state, experiment, forecasts)
    env["obs"] = obs
    return env, scaling.scaler_features(obs, env["scaler_memory"])


def run_until_decision(env):
    # dispatch every request that arrives before the next decision, then move the clock to it
    st, arr = env["state"], env["arrivals"]
    while env["i"] < len(arr) and arr[env["i"]]["t"] < env["next_decision"]:
        task = arr[env["i"]]
        ss.advance(st, task["t"])
        dropped = ss.dispatch(st, task, env["policy"], env["memory"], env["rng"], env["calib"])
        if dropped:
            env["drops"] += 1
            env["rows"].append(dropped)
        env["i"] += 1
    ss.advance(st, env["next_decision"])


# ---------- BLOCK 2: one decision ----------
def env_step(env, action):
    st = env["state"]
    want = scaling.action_to_want(env["obs"], action)
    busy = max(o["util"] for o in env["obs"]["pools"].values())
    ss.apply_scaling(st, want, env["rng"], env["calib"], busy)

    area0, drops0, cpu0 = st["area"], env["drops"], st["cpu_s"]
    env["next_decision"] += DECISION_S
    run_until_decision(env)
    done = env["i"] >= len(env["arrivals"])
    if done:
        st["metering"] = False
        ss.advance(st, st["now"] + 3600)          # let every task finish: its latency counts too

    d_area, d_drops, d_cpu = st["area"] - area0, env["drops"] - drops0, st["cpu_s"] - cpu0
    w = env["weights"]
    reward = -(w["latency"] * d_area + w["drops"] * d_drops + w["cpu"] * d_cpu) / REWARD_SCALE
    info = {"latency_area": d_area, "drops": d_drops, "cpu_s": d_cpu}
    if done:
        n = len(env["arrivals"])
        lat = sorted(j["finished"] - j["arrived"] for j in st["finished"])
        info["episode_cost"] = (sum(lat) + DROP_COST * env["drops"]) / n
        info["episode_cpu_per_task"] = st["cpu_s"] / n
        info["episode_drop_pct"] = 100 * env["drops"] / n
        info["episode_p95"] = lat[int(0.95 * (len(lat) - 1))] if lat else 0.0
        obs_vec = np.zeros(scaling.FEATURES, dtype=np.float32)
    else:
        env["obs"] = ss.scaler_obs(st, env["experiment"], env["forecasts"])
        obs_vec = scaling.scaler_features(env["obs"], env["scaler_memory"])
    return obs_vec, reward, done, info


# ---------- BLOCK 3: thin wrapper for Stable-Baselines3 ----------
class ScalerEnv(gym.Env):
    # gym.Env is a library class; only reset and step are filled in, and both call the functions above

    def __init__(self, seed=0, w_cpu=0.5, dispatch=None):
        self.windows = workload.load_windows()
        with open(ss.CALIB_PATH) as f:
            self.calib = json.load(f)
        ss.use_fitted_hiccups(self.calib)
        self.forecasts = scaling.load_forecasts()
        self.rng = random.Random(seed)
        self.w_cpu = w_cpu                        # a number (old form) or the ADRS weights dict;
                                                  # the trainer changes it between episodes
        self.observation_space = gym.spaces.Box(-1.0, 2.0, shape=(scaling.FEATURES,), dtype=np.float32)
        self.action_space = gym.spaces.MultiDiscrete([3, 3, 3, 3])
        self.env = None
        self.dispatch = dispatch                  # None = best_fit

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng.seed(seed)
        self.env, obs = env_reset(self.windows, self.calib, self.forecasts, self.rng, self.w_cpu,
                                  dispatch=self.dispatch)
        return obs, {}

    def step(self, action):
        obs, reward, done, info = env_step(self.env, action)
        return obs, reward, done, False, info
